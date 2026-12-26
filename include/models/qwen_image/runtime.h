// FastNomas uses only the image I/O and resizing subset of FastLLM's Qwen Image backend.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fastllm::qwen_image {
struct Image {
    int width = 0, height = 0;
    std::vector<uint8_t> rgba;
};

std::vector<uint8_t> encodePNG(const Image &);
Image decodePNG(const std::string &);
Image decodePNG(const std::string &, size_t maxPixels);
enum class ImageResizeFilter { Lanczos, Bicubic, TorchBicubic };
Image resizeImage(const Image &, int width, int height, ImageResizeFilter filter = ImageResizeFilter::Lanczos,
                  int maximum = 4096);

} // namespace fastllm::qwen_image
