import os
import sys

import torch
from datasets import load_dataset
from transformers import BertForSequenceClassification, BertTokenizer, logging

logging.set_verbosity_error()
manifest, out = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
tok = BertTokenizer.from_pretrained("prajjwal1/bert-tiny", use_fast=False)
model = BertForSequenceClassification.from_pretrained("prajjwal1/bert-tiny")
model.load_state_dict(torch.load(os.path.join(here, "SST-2-BERT-tiny.bin"), map_location="cpu"), strict=False)
model.eval()
text = {str(s["idx"]): s["sentence"] for s in load_dataset("nyu-mll/glue", "sst2", split="validation")}
right = n = 0
with open(manifest) as f, open(out, "w") as o:
    o.write("idx\tlabel\tpred\tlogit0\tlogit1\n")
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        idx, label = line.split(",")[:2]
        with torch.no_grad():
            z = model(**tok(text[idx], return_tensors="pt", truncation=True)).logits[0]
        pred = int(z.argmax())
        right += pred == int(label)
        n += 1
        o.write(f"{idx}\t{label}\t{pred}\t{z[0]:.6f}\t{z[1]:.6f}\n")
print(f"plaintext accuracy {right}/{n}")
