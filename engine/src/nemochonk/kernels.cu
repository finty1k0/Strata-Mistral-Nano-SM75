// CUDA decode kernels for SM75+. BF16 storage is unpacked in registers to FP32.
// MXFP4 uses integer E2M1 values times two and one E8M0 scale per 32 elements.
#include "common.hpp"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>

namespace strata::nano::gpu {
namespace {

__device__ __forceinline__ float bf(BF x) { return __uint_as_float(unsigned(x)<<16); }
__device__ __forceinline__ BF round_bf(float x) {
    unsigned bits=__float_as_uint(x);
    return BF((bits+0x7fffu+((bits>>16)&1u))>>16);
}
__device__ __forceinline__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x*sigmoid(x); }
__device__ __forceinline__ float relu2(float x) {
    float h=16.f*tanhf(fmaxf(x,0.f)/16.f);
    return h*h;
}
__device__ __forceinline__ float warp_sum(float x) {
    for (int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffffu,x,d);
    return x;
}
__device__ __forceinline__ float warp_max(float x) {
    for (int d=16;d;d>>=1) x=fmaxf(x,__shfl_xor_sync(0xffffffffu,x,d));
    return x;
}
// All lanes receive the same reduction. The next call may reuse buf.
template<bool Max=false>
__device__ __forceinline__ float reduce(float v) {
    __shared__ float buf[32];
    int lane=threadIdx.x%32;
    v=Max ? warp_max(v) : warp_sum(v);
    if (!lane) buf[threadIdx.x/32]=v;
    __syncthreads();
    float t=lane<blockDim.x/32 ? buf[lane] : (Max ? -CUDART_INF_F : 0.f);
    __syncthreads();
    return Max ? warp_max(t) : warp_sum(t);
}

__global__ void embed_kernel(const BF* w, float* r) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=bf(w[i]);
    r[i]=r[D+i]=r[2*D+i]=v;
}

__global__ void wide_read(Wide w, const float* __restrict__ r, float* __restrict__ x) {
    constexpr int T=256;
    float local[D/T];
    float ss=0;
    #pragma unroll
    for (int j=0;j<D/T;++j) {
        int i=j*T+threadIdx.x;
        float v=w.read[0]*r[i]+w.read[1]*r[D+i]+w.read[2]*r[2*D+i];
        local[j]=v;
        ss=fmaf(v,v,ss);
    }
    float inv=rsqrtf(reduce(ss)/D+1e-5f);
    #pragma unroll
    for (int j=0;j<D/T;++j) {
        int i=j*T+threadIdx.x;
        x[i]=local[j]*inv*bf(w.norm[i]);
    }
}

__global__ void wide_write(Wide w, float* r, const float* a, const float* b) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float delta=a[i]+(b?b[i]:0.f);
    #pragma unroll
    for (int j=0;j<3;++j) r[j*D+i]=fmaf(w.write[j],delta,w.retain[j]*r[j*D+i]);
}

// K dimensions are multiples of 128. Packed 16-bit values, no SM80 instructions.
template<int Batch>
__global__ void matvec(const BF* __restrict__ w, int k, const float* __restrict__ x,
                       float* __restrict__ y) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    const uint2* a=reinterpret_cast<const uint2*>(w+size_t(row)*k);
    const float4* b=reinterpret_cast<const float4*>(x);
    static_assert(sizeof(Scratch)%sizeof(float4)==0);
    float sum[Batch]={};
    for (int i=lane;i<k/4;i+=32) {
        uint2 v=a[i];
        #pragma unroll
        for(int m=0;m<Batch;++m) {
            float4 z=b[i+m*(sizeof(Scratch)/sizeof(float4))];
            sum[m]=fmaf(bf(BF(v.x)),z.x,sum[m]);
            sum[m]=fmaf(bf(BF(v.x>>16)),z.y,sum[m]);
            sum[m]=fmaf(bf(BF(v.y)),z.z,sum[m]);
            sum[m]=fmaf(bf(BF(v.y>>16)),z.w,sum[m]);
        }
    }
    #pragma unroll
    for(int m=0;m<Batch;++m) {
        sum[m]=warp_sum(sum[m]);
        if (!lane) y[row+m*(sizeof(Scratch)/sizeof(float))]=sum[m];
    }
}
__global__ void activation(float* x) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    x[i]=relu2(x[i]);
}

// Causal convolution is applied once per token, before expanding the three updates.
__global__ void conv(GDP g, float* qkv) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const BF* w=i<QDim ? g.cq+i*4 :
                i<QDim+KDim ? g.ck+(i-QDim)*4 : g.cv+(i-QDim-KDim)*4;
    float* p=g.history+i;
    float a=p[0],b=p[ConvDim],c=p[2*ConvDim],d=qkv[i];
    p[0]=b; p[ConvDim]=c; p[2*ConvDim]=d;
    qkv[i]=silu(a*bf(w[0])+b*bf(w[1])+c*bf(w[2])+d*bf(w[3]));
}
__global__ void unit_qk(float* x) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    float4* ptr=reinterpret_cast<float4*>(x+i*K)+threadIdx.x%32;
    float4 v=*ptr;
    float inv=rsqrtf(warp_sum(v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w)+1e-6f);
    if (i<Heads) inv*=0.08838834764831845f; // 1/sqrt(128)
    *ptr=make_float4(v.x*inv,v.y*inv,v.z*inv,v.w*inv);
}
__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
}
__global__ void recurrence(GDP g, Scratch* t) {
    // One warp owns one state row [head, value_channel, 128].
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int h=row/V, v=row%V;
    float l=t->decay[h]+bf(g.dt[h]);
    float softplus=fmaxf(l,0.f)+log1pf(expf(-fabsf(l)));
    float d=expf(-expf(bf(g.a_log[h]))*softplus);
    float4* state=reinterpret_cast<float4*>(g.state+row*K)+lane;
    float4 z=*state;
    z.x*=d; z.y*=d; z.z*=d; z.w*=d;
    #pragma unroll
    for (int j=0;j<Steps;++j) {
        int b=h*Steps+j;
        float4 k=reinterpret_cast<const float4*>(t->qkv+QDim+b*K)[lane];
        float value=t->qkv[QDim+KDim+b*V+v];
        float a=sigmoid(t->beta[b])*(value-warp_sum(dot4(z,k)));
        z.x=fmaf(a,k.x,z.x); z.y=fmaf(a,k.y,z.y);
        z.z=fmaf(a,k.z,z.z); z.w=fmaf(a,k.w,z.w);
    }
    *state=z;
    float4 q=reinterpret_cast<const float4*>(t->qkv+h*K)[lane];
    float out=warp_sum(dot4(z,q));
    if (!lane) t->mixer[row]=out*silu(t->gate[row]);
}
__global__ void gdp_norm(float* y, const BF* w) {
    int h=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int i=h*V+threadIdx.x%32;
    float a=y[i],b=y[i+32];
    float inv=rsqrtf(warp_sum(a*a+b*b)/V+1e-5f);
    y[i]=a*inv*bf(w[i]); y[i+32]=b*inv*bf(w[i+32]);
}

__global__ void ln(float* dst, const float* src, const BF* w, const BF* bias, int n) {
    float sum=0;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) sum+=src[i];
    float mean=reduce(sum)/n;
    float ss=0;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) {
        float z=src[i]-mean;
        ss=fmaf(z,z,ss);
    }
    float inv=rsqrtf(reduce(ss)/n+1e-6f);
    for (int i=threadIdx.x;i<n;i+=blockDim.x)
        dst[i]=(src[i]-mean)*inv*bf(w[i])+bf(bias[i]);
}

constexpr int CacheWidth=MQDim*2+IndexDim;
__global__ void save_cache(const Scratch* t, BF* row) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    row[i]=round_bf(i<MQDim*2 ? t->qkv[MQHeads*MQDim+i] : t->index_key[i-MQDim*2]);
}
__global__ void index_score(const Scratch* t, const BF* cache, float* scores, int* ids, int n) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row>=n) return;
    const BF* k=cache+size_t(row)*CacheWidth+MQDim*2;
    float score=0;
    #pragma unroll
    for (int h=0;h<IndexHeads;++h) {
        float v=0;
        #pragma unroll
        for (int i=lane;i<IndexDim;i+=32) v=fmaf(bf(k[i]),t->index_query[h*IndexDim+i],v);
        score+=t->index_weights[h]*fmaxf(warp_sum(v),0.f);
    }
    // The omitted positive scalar is common to all keys and cannot alter their order.
    if (!lane) { scores[row]=score; ids[row]=row; }
}
__global__ void mqa_score(const BF* cache, const int* ids, const float* q, float* p, int count) {
    int j=(blockIdx.x*blockDim.x+threadIdx.x)/32, h=blockIdx.y, lane=threadIdx.x%32;
    if (j>=count) return;
    const BF* k=cache+size_t(ids?ids[j]:j)*CacheWidth;
    float sum=0;
    #pragma unroll
    for (int i=lane;i<MQDim;i+=32) sum=fmaf(q[h*MQDim+i],bf(k[i]),sum);
    sum=warp_sum(sum);
    if (!lane) p[h*SparseK+j]=sum*(1.f/16.f);
}
__global__ void softmax(float* p, int count) {
    p+=blockIdx.x*SparseK;
    float maxval=-CUDART_INF_F;
    for (int i=threadIdx.x;i<count;i+=blockDim.x) maxval=fmaxf(maxval,p[i]);
    maxval=reduce<true>(maxval);
    float sum=0;
    for (int i=threadIdx.x;i<count;i+=blockDim.x) {
        float v=expf(p[i]-maxval); p[i]=v; sum+=v;
    }
    float inv=1.f/reduce(sum);
    for (int i=threadIdx.x;i<count;i+=blockDim.x) p[i]*=inv;
}
__global__ void mqa_value(const BF* cache, const int* ids, const float* p, float* y, int count) {
    // Split keys over eight warps and reduce their partial weighted sums.
    __shared__ float sums[8][32];
    int h=blockIdx.y, lane=threadIdx.x%32, warp=threadIdx.x/32;
    int i=blockIdx.x*32+lane;
    float sum=0;
    for (int j=warp;j<count;j+=8) {
        const BF* v=cache+size_t(ids?ids[j]:j)*CacheWidth+MQDim;
        sum=fmaf(p[h*SparseK+j],bf(v[i]),sum);
    }
    sums[warp][lane]=sum;
    __syncthreads();
    if (warp==0) {
        #pragma unroll
        for (int j=1;j<8;++j) sum+=sums[j][lane];
        y[h*MQDim+i]=sum;
    }
}

// E2M1 magnitude lookup in a pair of 32-bit registers. Bias prevents byte borrows
// even for the negative-zero code. This preserves every 32-element exponent.
__device__ __forceinline__ int expand4(unsigned v) {
    unsigned mag=__byte_perm(0x03020100u,0x0c080604u,v&0x7777u);
    unsigned neg=__byte_perm(0,0x01010101u,(v&0x8888u)>>1);
    return int(((mag|0x80808080u)-neg)^(neg*255u)^0x80808080u);
}
template<bool Activate>
__global__ void quantize(const float* x, signed char* q, uint16_t* scales) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float v=x[i];
    if constexpr (Activate) v=relu2(v);
    float m=warp_max(fabsf(v));
    auto bits=__half_as_ushort(__float2half_rn(m/127.f));
    if (!(i%32)) scales[i/32]=bits;
    // Subnormal expert rows can have 127/m outside FP32. A zero Q8_0
    // scale contributes exactly zero regardless of the quantized codes.
    q[i]=bits ? __float2int_rn(v*(127.f/m)) : 0;
}
template<int N,int Width,bool First>
__global__ void mx_gemv(Hot plan, const int* x, const uint16_t* scales, float* y) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int job=row/N;
    const Byte* matrix=plan.base+size_t(plan.selected.slot[job])*ExpertBytes+(First?0:MatrixBytes);
    const uint4* w=reinterpret_cast<const uint4*>(matrix);
    const Byte* exp=matrix+Groups*16;
    int off=First ? 0 : job*(Width/32);
    float sum=0;
    for (int b=lane;b<Width/32;b+=32) {
        int i=(row%N)*(Width/32)+b;
        uint4 v=w[i];
        unsigned word[4]={v.x,v.y,v.z,v.w};
        int s=0;
        #pragma unroll
        for (int j=0;j<4;++j) {
            s=__dp4a(expand4(word[j]),x[(off+b)*8+j*2],s);
            s=__dp4a(expand4(word[j]>>16),x[(off+b)*8+j*2+1],s);
        }
        unsigned e=exp[i];
        float d=__uint_as_float(e<2 ? (0x00200000u<<e) : ((e-1)<<23));
        sum=fmaf(float(s),d*__half2float(__ushort_as_half(scales[off+b])),sum);
    }
    sum=warp_sum(sum);
    if (!lane) y[row]=sum;
}
__global__ void merge_norm(Slice a, Scratch* t, const BF* norm) {
    float z[3],ss=0;
    #pragma unroll
    for (int k=0;k<3;++k) {
        int i=k*256+threadIdx.x;
        float sum=t->cold[i];
        for (int j=0;j<a.n;++j) sum=fmaf(a.weight[j],t->work.result[j*Latent+i],sum);
        z[k]=sum;
        ss=fmaf(sum,sum,ss);
    }
    float inv=rsqrtf(reduce(ss)/Latent+1e-5f);
    #pragma unroll
    for (int k=0;k<3;++k) {
        int i=k*256+threadIdx.x;
        t->latent[i]=z[k]*inv*bf(norm[i]);
    }
}

} // anonymous namespace

void embed(const BF* embedding, int id, float* r, Stream s) {
    embed_kernel<<<D/256,256,0,s>>>(embedding+size_t(id)*D,r);
}
void read(Wide w, const float* r, float* x, Stream s) { wide_read<<<1,256,0,s>>>(w,r,x); }
void write(Wide w, float* r, const float* a, const float* b, Stream s) {
    wide_write<<<D/256,256,0,s>>>(w,r,a,b);
}
void gemv(const BF* w, int rows, int cols, const float* x, float* y, Stream s, int batch) {
    switch(batch) {
        case 1: matvec<1><<<rows/4,128,0,s>>>(w,cols,x,y); break;
        case 2: matvec<2><<<rows/4,128,0,s>>>(w,cols,x,y); break;
        case 4: matvec<4><<<rows/4,128,0,s>>>(w,cols,x,y); break;
        case 8: matvec<8><<<rows/4,128,0,s>>>(w,cols,x,y); break;
        default: throw std::runtime_error("unsupported prefill chunk");
    }
}
void activate(float* x, int size, Stream s) { activation<<<size/256,256,0,s>>>(x); }
void gdp(GDP g, Scratch* t, Stream s) {
    conv<<<ConvDim/256,256,0,s>>>(g,t->qkv);
    unit_qk<<<(QDim+KDim)/K/4,128,0,s>>>(t->qkv);
    recurrence<<<GDPOut/4,128,0,s>>>(g,t);
    gdp_norm<<<Heads/4,128,0,s>>>(t->mixer,g.norm);
}
void layer_norm(float* dst, const float* src, const BF* w, const BF* bias, int n, Stream s) {
    ln<<<1,256,0,s>>>(dst,src,w,bias,n);
}
size_t sort_bytes(int n) {
    size_t bytes=0;
    float *a=nullptr,*b=nullptr;
    int *i=nullptr,*j=nullptr;
    NANO_CU(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,a,b,i,j,n));
    return bytes;
}
void attention(Scratch* t, AttentionWork w, uint16_t* cache, int pos, Stream s) {
    int count=pos+1;
    save_cache<<<CacheWidth/128,128,0,s>>>(t,cache+size_t(pos)*CacheWidth);
    const int* ids=nullptr;
    if (count>SparseK) {
        index_score<<<(count+3)/4,128,0,s>>>(t,cache,w.scores,w.indices,count);
        NANO_CU(cub::DeviceRadixSort::SortPairsDescending(w.temp,w.temp_bytes,w.scores,
            w.sorted_scores,w.indices,w.selected,count,0,32,s));
        ids=w.selected;
        count=SparseK;
    }
    mqa_score<<<dim3((count+3)/4,MQHeads),128,0,s>>>(cache,ids,t->qkv,w.probs,count);
    softmax<<<MQHeads,256,0,s>>>(w.probs,count);
    mqa_value<<<dim3(MQDim/32,MQHeads),256,0,s>>>(cache,ids,w.probs,t->mixer,count);
}
void experts(Hot p, Scratch* t, Stream s) {
    int n=p.selected.n;
    if (!n) return;
    QuantWork* w=&t->work;
    quantize<false><<<Latent/128,128,0,s>>>(t->route.input,w->q,w->scales);
    mx_gemv<FF,Latent,true><<<n*FF/4,128,0,s>>>(p,reinterpret_cast<int*>(w->q),w->scales,w->hidden);
    quantize<true><<<n*FF/128,128,0,s>>>(w->hidden,w->q,w->scales);
    mx_gemv<Latent,FF,false><<<n*Latent/4,128,0,s>>>(p,reinterpret_cast<int*>(w->q),w->scales,w->result);
}
void combine(Hot p, Scratch* t, const BF* norm, Stream s) {
    merge_norm<<<1,256,0,s>>>(p.selected,t,norm);
}

} // namespace strata::nano::gpu
