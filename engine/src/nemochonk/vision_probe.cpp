// Compare the CUDA tower to an independent reference with identical pixels.
// stdin is one or more CHW FP16 images with little-endian int32 [height,width]
// headers. stdout is a stream of FP32 image features, no embedded metadata.
#include "vision.hpp"
#include <chrono>
#include <iostream>

int main(int argc,char** argv) {
    using namespace strata::nano;
    if(argc!=2) { std::cerr<<"usage: nano_vision_probe MODEL_DIR\n"; return 1; }
    try {
        Checkpoint cp(argv[1]);
        VisionEncoder encoder(cp,0);
        Image frame{};
        while(std::cin.peek()!=EOF) {
            std::cin.read(reinterpret_cast<char*>(&frame.height),4);
            std::cin.read(reinterpret_cast<char*>(&frame.width),4);
            for(int dim:{frame.height,frame.width})
                require(std::cin.good() && dim>0 && dim<=ImageLimit && dim%ImageCell==0,"bad input size");
            frame.pixels.resize(3*frame.width*frame.height);
            std::cin.read(reinterpret_cast<char*>(frame.pixels.data()),frame.pixels.size()*2);
            require(std::cin.good(),"short pixel input");
            auto start=std::chrono::steady_clock::now();
            auto y=encoder.encode(frame);
            double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::cerr<<"Pixtral "<<frame.width<<"x"<<frame.height<<" -> "<<y.size()/D<<" rows, "<<sec<<" s\n";
            std::cout.write(reinterpret_cast<const char*>(y.data()),y.size()*sizeof(float));
            std::cout.flush();
        }
    } catch(const std::exception& ex) { std::cerr<<ex.what()<<"\n";return 1; }
    return 0;
}
