#pragma once
#include "checkpoint.hpp"
#include <memory>
#include <vector>

namespace strata::nano {

// FP16 normalized RGB planes after the checkpoint's ImageEncoder preprocessing.
constexpr int Img=10, ImgBreak=12, ImgEnd=13, ImageLimit=1540, ImageCell=28, MaxImages=8;
struct Image {
    int height, width;
    std::vector<uint16_t> pixels;
    int tokens() const { return (height/ImageCell)*(width/ImageCell); }
};

class VisionEncoder {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    VisionEncoder(Checkpoint& checkpoint, int device,bool stream_weights=false);
    ~VisionEncoder();
    int device() const;
    size_t bytes() const;
    // Return one row of model-width features per [IMG] token in row-major order.
    // The staging copy works on host-staged configurations as well as P2P.
    std::vector<float> encode(const Image& image);
};

void load_visual_token(const float* features, float* residual, Stream stream);
Image parse_pixels(int height, int width, const std::string& payload);
void validate_placeholders(const std::vector<int>& tokens, const std::vector<Image>& images);
} // namespace strata::nano
