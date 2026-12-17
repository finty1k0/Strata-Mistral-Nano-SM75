#include "vision.hpp"
#include <array>

namespace strata::nano {
namespace {
constexpr std::array<int,256> b64table() {
    std::array<int,256> lut{};
    for(int& v:lut) v=-1;
    const char alphabet[]="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for(int i=0;i<64;++i) lut[unsigned(alphabet[i])]=i;
    return lut;
}
} // namespace

Image parse_pixels(int height, int width, const std::string& payload) {
    for(int dim:{height,width}) require(dim>=ImageCell && dim<=ImageLimit && dim%ImageCell==0,
                                         "image dimensions must be multiples of 28 in [28,1540]");
    // CHW with 3 FP16 channels is always divisible by three bytes. No padding.
    const auto count=size_t(height)*width*3;
    require(payload.size()==count*2/3*4,"incorrect image byte count");
    Image image{height,width,std::vector<uint16_t>(count)};
    auto* dst=reinterpret_cast<unsigned char*>(image.pixels.data());
    static constexpr auto table=b64table();
    for(size_t i=0;i<payload.size();i+=4) {
        unsigned code=0;
        for(int j=0;j<4;++j) {
            int digit=table[static_cast<unsigned char>(payload[i+j])];
            if(digit<0) throw std::runtime_error("invalid base64 image data");
            code=(code<<6)|unsigned(digit);
        }
        *dst++=static_cast<unsigned char>(code>>16);
        *dst++=static_cast<unsigned char>(code>>8);
        *dst++=static_cast<unsigned char>(code);
    }
    // Mistral normalized RGB (including cubic resampling overshoot) is well within +/-8.
    for(auto word:image.pixels)
        if((word & 0x7fff)>0x4800) throw std::runtime_error("out-of-range or nonfinite image data");
    return image;
}

void validate_placeholders(const std::vector<int>& tokens, const std::vector<Image>& images) {
    size_t which=0, i=0;
    auto expect=[&](int id) {
        if(i>=tokens.size() || tokens[i++]!=id)
            throw std::runtime_error("expected a complete image grid matching the pixel dimensions");
    };
    while(i<tokens.size()) {
        if(tokens[i]==Img) {
            require(which<images.size(),"missing image data");
            auto& frame=images[which++];
            int rows=frame.height/ImageCell,cols=frame.width/ImageCell;
            for(int row=0;row<rows;++row) {
                for(int col=0;col<cols;++col) expect(Img);
                expect(row+1==rows ? ImgEnd : ImgBreak);
            }
        } else {
            if(tokens[i]==ImgBreak || tokens[i]==ImgEnd)
                throw std::runtime_error("misplaced image delimiter");
            ++i;
        }
    }
    require(which==images.size(),"extra images without placeholders");
}
} // namespace strata::nano
