#include "common/cifar.hpp"

#include <fstream>
#include <stdexcept>

#include "common/config.hpp"

namespace resnet20 {

namespace {

constexpr size_t Pixels = 3 * 32 * 32;
constexpr size_t RecordSize = 1 + Pixels;

}

size_t CountCifarImages(const std::filesystem::path& path) {
    return std::filesystem::file_size(path) / RecordSize;
}

std::vector<CifarImage> LoadCifarImages(const std::filesystem::path& path, const std::vector<size_t>& indices) {
    std::ifstream in(path, std::ios::binary);
    std::vector<CifarImage> images;
    std::vector<unsigned char> record(RecordSize);
    for (size_t index : indices) {
        in.seekg(static_cast<std::streamoff>(index * RecordSize));
        if (!in.read(reinterpret_cast<char*>(record.data()), static_cast<std::streamsize>(record.size())))
            throw std::runtime_error(path.string() + " has no image " + std::to_string(index));
        CifarImage image{ std::vector<double>(Pixels), record[0] };
        for (size_t p = 0; p < Pixels; ++p)
            image.pixels[p] = record[1 + p] / 255.0;
        images.push_back(std::move(image));
    }
    return images;
}

std::vector<double> ToSlots(const CifarImage& image, const Model& model) {
    std::vector<double> slots(Parameters::Slots, 0.0);
    for (size_t p = 0; p < Pixels; ++p) {
        const size_t c = p / 1024;
        slots[p] = (image.pixels[p] - model.GetInputMean()[c]) / model.GetInputStd()[c];
    }
    return slots;
}

}
