#include "common/tensors.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace resnet20 {

namespace {

constexpr char Magic[4] = { 'F', 'H', 'E', 'W' };

template <typename T> T Read(std::ifstream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return value;
}

template <typename T> void Write(std::ofstream& out, T value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

}

std::map<std::string, Tensor> ReadTensors(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    in.read(magic, 4);
    if (!in || std::string(magic, 4) != std::string(Magic, 4))
        throw std::runtime_error("cannot read " + path.string());

    std::map<std::string, Tensor> tensors;
    const auto count = Read<uint32_t>(in);
    for (uint32_t t = 0; t < count; ++t) {
        std::string name(Read<uint32_t>(in), '\0');
        in.read(name.data(), static_cast<std::streamsize>(name.size()));
        Tensor tensor;
        tensor.shape.resize(Read<uint32_t>(in));
        size_t size = 1;
        for (auto& d : tensor.shape)
            size *= d = Read<uint64_t>(in);
        tensor.data.resize(size);
        in.read(reinterpret_cast<char*>(tensor.data.data()), static_cast<std::streamsize>(size * sizeof(double)));
        tensors.emplace(std::move(name), std::move(tensor));
    }
    if (!in)
        throw std::runtime_error(path.string() + " is truncated");
    return tensors;
}

void WriteTensors(const std::filesystem::path& path, const std::map<std::string, Tensor>& tensors) {
    std::ofstream out(path, std::ios::binary);
    out.write(Magic, 4);
    Write<uint32_t>(out, static_cast<uint32_t>(tensors.size()));
    for (const auto& [name, tensor] : tensors) {
        Write<uint32_t>(out, static_cast<uint32_t>(name.size()));
        out.write(name.data(), static_cast<std::streamsize>(name.size()));
        Write<uint32_t>(out, static_cast<uint32_t>(tensor.shape.size()));
        for (auto d : tensor.shape)
            Write<uint64_t>(out, d);
        out.write(reinterpret_cast<const char*>(tensor.data.data()), static_cast<std::streamsize>(tensor.data.size() * sizeof(double)));
    }
    if (!out)
        throw std::runtime_error("cannot write " + path.string());
}

}
