// Nano's Pixtral tower. Keep BF16 weights packed and expand just one GEMM at a time.
// Attention processes short query tiles against all keys, one image at a time.
#include "vision.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace strata::nano {
namespace {
constexpr int Width=2048, FFV=6144, HeadsV=16, Head=128, Patch=14, LayersV=30;
constexpr int PatchSize=3*Patch*Patch, Tile=128;
static_assert(Width==HeadsV*Head && ImageCell==Patch*2);

void check_blas(cublasStatus_t rc) {
    if(rc!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Pixtral cuBLAS status "+std::to_string(int(rc)));
}
struct Blas {
    cublasHandle_t h=nullptr;
    Blas() { check_blas(cublasCreate(&h)); }
    ~Blas() { if(h) cublasDestroy(h); }
    Blas(const Blas&)=delete;
};

__device__ __forceinline__ float value(BF b) { return __uint_as_float(unsigned(b)<<16); }
__global__ void expand_weight(const BF* words,float* out,size_t size) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<size) out[i]=value(words[i]);
}

__global__ void unfold(const half* pixels, float* patches, int height, int width) {
    int token=blockIdx.x, cols=width/Patch;
    for(int j=threadIdx.x;j<PatchSize;j+=blockDim.x) {
        int channel=j/(Patch*Patch);
        int y=token/cols*Patch+(j/Patch)%Patch;
        int x=token%cols*Patch+j%Patch;
        patches[token*PatchSize+j]=__half2float(pixels[(channel*height+y)*width+x]);
    }
}

__device__ __forceinline__ float warp_sum(float x) {
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
    for(int d=16;d;d>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,d));
    return x;
}
template<bool Max=false>
__device__ __forceinline__ float reduce(float x) {
    __shared__ float buf[8];
    int lane=threadIdx.x%32;
    x=Max ? warp_max(x) : warp_sum(x);
    if(!lane) buf[threadIdx.x/32]=x;
    __syncthreads();
    x=lane<8 ? buf[lane] : (Max ? -CUDART_INF_F : 0.f);
    __syncthreads();
    return Max ? warp_max(x) : warp_sum(x);
}

__global__ void rms(const float* src,const BF* weights,float* dst) {
    int first=blockIdx.x*Width+threadIdx.x;
    float ss=0;
    for(int j=0;j<Width;j+=256) {
        float x=src[first+j];
        ss=fmaf(x,x,ss);
    }
    float d=rsqrtf(reduce(ss)/Width+1.e-5f);
    for(int j=0;j<Width;j+=256)
        dst[first+j]=src[first+j]*d*value(weights[j+threadIdx.x]);
}

// The first 32 complex pairs rotate by image row with the even frequencies.
// The remaining 32 use image column with the odd frequencies.
__global__ void phases(float2* cache,int cols) {
    int i=threadIdx.x, p=blockIdx.x;
    int axis=i/(Head/4), index=2*(i%(Head/4))+axis;
    float coord=axis ? p%cols : p/cols;
    float angle=coord*powf(10000.f,-2.f*index/Head);
    float2 r;
    sincosf(angle,&r.y,&r.x);
    cache[p*(Head/2)+i]=r;
}

template<bool Rotary>
__global__ void pack_heads(const float2* src,float2* dst,const float2* rotation,int n) {
    int t=blockIdx.x;
    for(int col=threadIdx.x;col<Width/2;col+=blockDim.x) {
        int h=col/(Head/2), j=col%(Head/2);
        float2 a=src[t*(Width/2)+col];
        if constexpr (Rotary) {
            float2 z=a;
            float2 r=rotation[t*(Head/2)+j];
            a=make_float2(z.x*r.x-z.y*r.y,z.x*r.y+z.y*r.x);
        }
        dst[(h*n+t)*(Head/2)+j]=a;
    }
}
__global__ void unpack_heads(const float2* src,float2* dst,int n) {
    int t=blockIdx.x;
    for(int col=threadIdx.x;col<Width/2;col+=blockDim.x) {
        int h=col/(Head/2), j=col%(Head/2);
        dst[t*(Width/2)+col]=src[(h*n+t)*(Head/2)+j];
    }
}

__global__ void attention_softmax(const float* scores,float* probs,int n) {
    int start=blockIdx.x*n;
    float m=-CUDART_INF_F;
    for(int j=threadIdx.x;j<n;j+=256) m=fmaxf(m,scores[start+j]);
    m=reduce<true>(m);
    float sum=0;
    for(int j=threadIdx.x;j<n;j+=256) sum+=expf(scores[start+j]-m);
    float inv=1.f/reduce(sum);
    for(int j=threadIdx.x;j<n;j+=256) probs[start+j]=expf(scores[start+j]-m)*inv;
}
__global__ void swiglu(float* gate,const float* up) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=gate[i];
    gate[i]=v/(1.f+expf(-v))*up[i];
}
__global__ void gelu(float* x) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=x[i];
    x[i]=.5f*v*(1.f+tanhf(.7978845608028654f*(v+.044715f*v*v*v)));
}
__global__ void merge_patches(const float* x,float* out,int cols) {
    // Equivalent to unfold(kernel=2, stride=2) on CHW. Keep the four entries
    // of each channel adjacent. Flattening four complete patches would differ.
    int t=blockIdx.x;
    int first=2*(t/(cols/2))*cols+2*(t%(cols/2));
    for(int c=threadIdx.x;c<Width;c+=blockDim.x) {
        int off=(t*Width+c)*4;
        out[off]=x[first*Width+c];
        out[off+1]=x[(first+1)*Width+c];
        out[off+2]=x[(first+cols)*Width+c];
        out[off+3]=x[(first+cols+1)*Width+c];
    }
}
__global__ void broadcast_feature(const float* in,float* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    out[i]=out[D+i]=out[D*2+i]=in[i];
}

struct Block {
    const BF *attention_norm, *ffn_norm;
    const BF *q, *k, *v, *o, *gate, *up, *down;
};

void projection(cublasHandle_t handle,float* workspace,const BF* w,const float* x,float* out,
            int n,int k,int rows,bool add=false) {
    float one=1.f,beta=add ? 1.f : 0.f;
    expand_weight<<<(k*rows+255)/256,256>>>(w,workspace,k*rows);
    check_blas(cublasSgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,n,k,
                           &one,workspace,k,x,k,&beta,out,rows));
}

void attend(cublasHandle_t handle,const float* q,const float* k,const float* v,float* y,
            float* scores,float* probs,int n) {
    float one=1.f,zero=0.f,scale=1.f/std::sqrt(float(Head));
    int stride=Head*n;
    for(int start=0;start<n;start+=Tile) {
        int m=std::min(n-start,Tile);
        check_blas(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,m,Head,
            &scale,k,CUDA_R_32F,Head,stride,q+start*Head,CUDA_R_32F,Head,stride,
            &zero,scores,CUDA_R_32F,n,m*n,HeadsV,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        attention_softmax<<<HeadsV*m,256>>>(scores,probs,n);
        check_blas(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,Head,m,n,
            &one,v,CUDA_R_32F,Head,stride,probs,CUDA_R_32F,n,m*n,
            &zero,y+start*Head,CUDA_R_32F,Head,stride,HeadsV,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
}
} // namespace

struct VisionEncoder::Impl {
    DeviceArena weights;
    Blas blas;
    const BF *patch, *initial_norm, *final_norm, *merger, *adapter_in, *adapter_out;
    Block layers[LayersV];

    // Leave room for the routed experts. Only projections use the staging
    // buffer, and their expansion and GEMM are ordered on the same stream.
    std::vector<std::unique_ptr<BF[]>> host;
    Impl(Checkpoint& cp,int device,bool stream_weights) : weights(device) {
        auto get=[&](const std::string& k,std::vector<int64_t> shape) {
            if(stream_weights && shape.size()>1) {
                size_t size=1;
                for(auto d:shape) size*=d;
                require(size<=4*Width*Width,"oversize vision projection");
                BF* dst=host.emplace_back(new BF[size]).get();
                cp.host_bf16(k+".weight",shape,dst);
                return dst;
            }
            return cp.tensor_bf16(weights,k+".weight",shape);
        };
        patch=get("vision_encoder.patch_conv",{Width,3,Patch,Patch});
        initial_norm=get("vision_encoder.ln_pre",{Width});
        for(int i=0;i<LayersV;++i) {
            auto p="vision_encoder.transformer.layers."+std::to_string(i)+".";
            auto& l=layers[i];
            l.attention_norm=get(p+"attention_norm",{Width});
            l.ffn_norm=get(p+"ffn_norm",{Width});
            l.q=get(p+"attention.wq",{Width,Width});
            l.k=get(p+"attention.wk",{Width,Width});
            l.v=get(p+"attention.wv",{Width,Width});
            l.o=get(p+"attention.wo",{Width,Width});
            l.gate=get(p+"feed_forward.w1",{FFV,Width});
            l.up=get(p+"feed_forward.w3",{FFV,Width});
            l.down=get(p+"feed_forward.w2",{Width,FFV});
        }
        final_norm=get("pre_mm_projector_norm",{Width});
        merger=get("patch_merger.merging_layer",{Width,Width*4});
        adapter_in=get("vision_language_adapter.w_in",{D,Width});
        adapter_out=get("vision_language_adapter.w_out",{D,D});
        NANO_CU(cudaDeviceSynchronize());
    }

    std::vector<float> encode(const Image& img) {
        require(img.height>=ImageCell && img.height<=ImageLimit && img.height%ImageCell==0 &&
                img.width>=ImageCell && img.width<=ImageLimit && img.width%ImageCell==0 &&
                img.pixels.size()==size_t(3*img.height*img.width),"invalid image shape");
        DeviceArena temp(weights.device);
        int cols=img.width/Patch,n=cols*(img.height/Patch),merged=n/4;
        auto* workspace=temp.reserve<float>(4*Width*Width);
        BF* staging=host.empty()? nullptr : temp.reserve<BF>(4*Width*Width);
        auto linear=[&](cublasHandle_t h,float* work,const BF* w,const float* src,float* dst,
                        int count,int cols,int rows,bool add=false) {
            if(staging) {
                NANO_CU(cudaMemcpy(staging,w,size_t(cols)*rows*sizeof(BF),cudaMemcpyHostToDevice));
                w=staging;
            }
            projection(h,work,w,src,dst,count,cols,rows,add);
        };
        auto* pixels=temp.reserve<half>(img.pixels.size());
        auto* x=temp.reserve<float>(n*Width);
        auto* norm=temp.reserve<float>(n*Width);
        auto* q=temp.reserve<float>(n*Width);
        auto* k=temp.reserve<float>(n*Width);
        auto* v=temp.reserve<float>(n*Width);
        auto* a=temp.reserve<float>(n*FFV);
        auto* b=temp.reserve<float>(n*FFV);
        auto* rotation=temp.reserve<float2>(n*Head/2);
        size_t tile=size_t(HeadsV)*std::min(n,Tile)*n;
        auto* scores=temp.reserve<float>(tile);
        auto* probs=temp.reserve<float>(tile);
        NANO_CU(cudaMemcpy(pixels,img.pixels.data(),img.pixels.size()*sizeof(half),cudaMemcpyHostToDevice));
        unfold<<<n,256>>>(pixels,a,img.height,img.width);
        linear(blas.h,workspace,patch,a,x,n,PatchSize,Width);
        rms<<<n,256>>>(x,initial_norm,x);
        phases<<<n,Head/2>>>(rotation,cols);
        for(const auto& l:layers) {
            rms<<<n,256>>>(x,l.attention_norm,norm);
            auto project=[&](const BF* w,float* dst,bool rotate) {
                linear(blas.h,workspace,w,norm,a,n,Width,Width);
                auto* src2=reinterpret_cast<float2*>(a);
                auto* dst2=reinterpret_cast<float2*>(dst);
                if(rotate) pack_heads<true><<<n,256>>>(src2,dst2,rotation,n);
                else pack_heads<false><<<n,256>>>(src2,dst2,rotation,n);
            };
            project(l.q,q,true); project(l.k,k,true); project(l.v,v,false);
            attend(blas.h,q,k,v,a,scores,probs,n);
            unpack_heads<<<n,256>>>(reinterpret_cast<float2*>(a),reinterpret_cast<float2*>(norm),n);
            linear(blas.h,workspace,l.o,norm,x,n,Width,Width,true);
            rms<<<n,256>>>(x,l.ffn_norm,norm);
            linear(blas.h,workspace,l.gate,norm,a,n,Width,FFV);
            linear(blas.h,workspace,l.up,norm,b,n,Width,FFV);
            swiglu<<<n*FFV/256,256>>>(a,b);
            linear(blas.h,workspace,l.down,a,x,n,FFV,Width,true);
            NANO_CU(cudaGetLastError());
        }
        rms<<<n,256>>>(x,final_norm,norm);
        merge_patches<<<merged,256>>>(norm,a,cols);
        linear(blas.h,workspace,merger,a,b,merged,Width*4,Width);
        linear(blas.h,workspace,adapter_in,b,a,merged,Width,D);
        gelu<<<merged*D/256,256>>>(a);
        linear(blas.h,workspace,adapter_out,a,x,merged,D,D);
        NANO_CU(cudaGetLastError());
        std::vector<float> result(merged*D);
        NANO_CU(cudaMemcpy(result.data(),x,result.size()*sizeof(float),cudaMemcpyDeviceToHost));
        for(float val:result) if(!std::isfinite(val)) throw std::runtime_error("nonfinite image features");
        return result;
    }
};

VisionEncoder::VisionEncoder(Checkpoint& cp,int device,bool stream_weights) : impl(std::make_unique<Impl>(cp,device,stream_weights)) {}
VisionEncoder::~VisionEncoder() { if(impl) cudaSetDevice(impl->weights.device); }
int VisionEncoder::device() const {return impl->weights.device;}
size_t VisionEncoder::bytes() const {return impl->weights.used;}
std::vector<float> VisionEncoder::encode(const Image& image) {return impl->encode(image);}
void load_visual_token(const float* features,float* residual,Stream s) {
    broadcast_feature<<<D/256,256,0,s>>>(features,residual);
}
} // namespace strata::nano
