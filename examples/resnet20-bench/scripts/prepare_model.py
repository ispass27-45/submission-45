#!/usr/bin/env python3
import argparse
import os
import struct
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

PRETRAINED = "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt"
MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2023, 0.1994, 0.2010]
STAGES = [("layer1", 16, 1), ("layer2", 32, 2), ("layer3", 64, 2)]
BLOCKS = 3

def load_batches(cifar, names):
    raw = b"".join(open(os.path.join(cifar, n), "rb").read() for n in names)
    rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3073)
    images = torch.tensor(rows[:, 1:].reshape(-1, 3, 32, 32), dtype=torch.float64) / 255.0
    return images, torch.tensor(rows[:, 0], dtype=torch.long)

def normalize(images):
    mean = torch.tensor(MEAN, dtype=torch.float64).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=torch.float64).view(1, 3, 1, 1)
    return (images - mean) / std

def fold(state, conv, bn):
    w = state[f"{conv}.weight"].double()
    gamma, beta = state[f"{bn}.weight"].double(), state[f"{bn}.bias"].double()
    mean, var = state[f"{bn}.running_mean"].double(), state[f"{bn}.running_var"].double()
    a = gamma / torch.sqrt(var + 1e-5)
    return w * a.view(-1, 1, 1, 1), beta - a * mean

def fold_model(state):
    convs = {"conv1": fold(state, "conv1", "bn1")}
    for stage, _, stride in STAGES:
        for b in range(BLOCKS):
            p = f"{stage}.{b}"
            convs[f"{p}.conv1"] = fold(state, f"{p}.conv1", f"{p}.bn1")
            convs[f"{p}.conv2"] = fold(state, f"{p}.conv2", f"{p}.bn2")
            if b == 0 and stride == 2:
                convs[f"{p}.downsample"] = fold(state, f"{p}.downsample.0", f"{p}.downsample.1")
    return convs, (state["fc.weight"].double(), state["fc.bias"].double())

class Network:

    def __init__(self, convs, fc):
        self.convs, self.fc = convs, fc

    def conv(self, name, x, stride=1):
        w, b = self.convs[name]
        return F.conv2d(x, w, b, stride=stride, padding=w.shape[-1] // 2)

    def forward(self, x, relu):
        x = relu("conv1", self.conv("conv1", x))
        for stage, _, stride in STAGES:
            for b in range(BLOCKS):
                p, s = f"{stage}.{b}", stride if b == 0 else 1
                h = relu(f"{p}.conv1", self.conv(f"{p}.conv1", x, s))
                shortcut = self.conv(f"{p}.downsample", x, s) if f"{p}.downsample" in self.convs else x
                x = relu(f"{p}.conv2", self.conv(f"{p}.conv2", h) + shortcut)
        return x.mean(dim=(2, 3)) @ self.fc[0].T + self.fc[1]

    def run(self, images, relu, batch=1000):
        with torch.no_grad():
            return torch.cat([self.forward(images[i:i + batch], relu) for i in range(0, len(images), batch)])

def calibrate(net, images):
    peaks = {}

    def record(name, y):
        peaks[name] = max(peaks.get(name, 0.0), y.abs().max().item())
        return torch.relu(y)

    net.run(images, record)
    return peaks

def relu_scales(convs, peaks, margin):
    scales = {n: 1.0 / (margin * p) for n, p in peaks.items()}

    for name in convs:
        if name.endswith("downsample"):
            scales[name] = scales[name.replace("downsample", "conv2")]
    return scales

def chebyshev_relu(degree):
    return np.polynomial.chebyshev.Chebyshev.interpolate(lambda x: np.maximum(x, 0.0), degree).coef

def clenshaw(coeffs, x):
    b1, b2 = torch.zeros_like(x), torch.zeros_like(x)
    for c in coeffs[:0:-1]:
        b1, b2 = 2 * x * b1 - b2 + c, b1
    return x * b1 - b2 + coeffs[0]

def simulate(net, images, scales, degree):
    coeffs = chebyshev_relu(degree)
    return net.run(images, lambda name, y: clenshaw(coeffs, y * scales[name]) / scales[name])

def accuracy(logits, labels):
    return 100.0 * (logits.argmax(dim=1) == labels).double().mean().item()

def write_tensors(path, tensors):
    with open(path, "wb") as f:
        f.write(b"FHEW" + struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            data = np.ascontiguousarray(np.asarray(t, dtype=np.float64))
            f.write(struct.pack("<I", len(name)) + name.encode())
            f.write(struct.pack("<I", data.ndim) + struct.pack(f"<{data.ndim}Q", *data.shape))
            f.write(data.tobytes())

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cifar")
    ap.add_argument("out")
    ap.add_argument("--checkpoint", help="a state dict of the same architecture (default: the pretrained one)")
    ap.add_argument("--degree", type=int, default=59)
    ap.add_argument("--margin", type=float, default=1.25, help="headroom over the calibrated peak of each ReLU input")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    checkpoint = a.checkpoint or os.path.join(a.out, os.path.basename(PRETRAINED))
    if not a.checkpoint and not os.path.exists(checkpoint):
        urllib.request.urlretrieve(PRETRAINED, checkpoint)
    state = torch.load(checkpoint, map_location="cpu")
    convs, fc = fold_model(state.get("state_dict", state))
    net = Network(convs, fc)

    train, _ = load_batches(a.cifar, ["data_batch_1.bin"])
    test, labels = load_batches(a.cifar, ["test_batch.bin"])
    train, test = normalize(train), normalize(test)
    peaks = calibrate(net, train)

    if a.sweep:

        for degree in (13, 27, 59, 119):
            for margin in (1.0, 1.25, 1.5):
                scales = relu_scales(convs, peaks, margin)
                print(f"degree {degree:3} margin {margin:4}: {accuracy(simulate(net, test, scales, degree), labels):6.2f}%")
        return

    scales = relu_scales(convs, peaks, a.margin)

    exact = net.run(test, lambda _, y: torch.relu(y))
    approx = simulate(net, test, scales, a.degree)
    print(f"float model: {accuracy(exact, labels):.2f}%, Chebyshev ReLU of degree {a.degree}: {accuracy(approx, labels):.2f}%")

    model = {"input.mean": MEAN, "input.std": STD, "relu.degree": [a.degree], "fc.weight": fc[0], "fc.bias": fc[1]}
    for name, (w, b) in convs.items():
        model[f"{name}.weight"], model[f"{name}.bias"], model[f"{name}.scale"] = w, b, [scales[name]]
    write_tensors(os.path.join(a.out, "model.bin"), model)
    write_tensors(os.path.join(a.out, "reference.bin"), {"float.logits": exact, "chebyshev.logits": approx})

if __name__ == "__main__":
    main()
