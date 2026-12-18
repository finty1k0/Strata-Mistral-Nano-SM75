// CUDA decode kernels for SM75+. BF16 storage is unpacked in registers to FP32.
// MXFP4 uses integer E2M1 values times two and one E8M0 scale per 32 elements.
#include "common.hpp"
#include <cstdlib>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>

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
    r+=blockIdx.y*(sizeof(Scratch)/sizeof(float));
    x+=blockIdx.y*(sizeof(Scratch)/sizeof(float));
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
    size_t offset=blockIdx.y*(sizeof(Scratch)/sizeof(float));
    r+=offset; a+=offset;
    if(b) b+=offset;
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
    x+=blockIdx.y*(sizeof(Scratch)/sizeof(float));
    x[i]=relu2(x[i]);
}

// Causal convolution is applied once per token, before expanding the three updates.
__global__ void conv(GDP g, float* qkv,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    const BF* w=i<QDim ? g.cq+i*4 :
                i<QDim+KDim ? g.ck+(i-QDim)*4 : g.cv+(i-QDim-KDim)*4;
    float* p=g.history+i;
    float a=p[0],b=p[ConvDim],c=p[2*ConvDim];
    for(int j=0;j<n;++j) {
        float& cell=qkv[i+j*(sizeof(Scratch)/sizeof(float))];
        float d=cell;
        cell=silu(a*bf(w[0])+b*bf(w[1])+c*bf(w[2])+d*bf(w[3]));
        a=b; b=c; c=d;
    }
    p[0]=a; p[ConvDim]=b; p[2*ConvDim]=c;
}
__global__ void unit_qk(float* x) {
    x+=blockIdx.y*(sizeof(Scratch)/sizeof(float));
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
__global__ void recurrence(GDP g, Scratch* rows,int n) {
    // One warp owns one state row [head, value_channel, 128].
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int h=row/V, v=row%V;
    float4* state=reinterpret_cast<float4*>(g.state+row*K)+lane;
    float4 z=*state;
    for(int m=0;m<n;++m) {
        Scratch* t=rows+m;
        float l=t->decay[h]+bf(g.dt[h]);
        float softplus=fmaxf(l,0.f)+log1pf(expf(-fabsf(l)));
        float d=expf(-expf(bf(g.a_log[h]))*softplus);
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
        float4 q=reinterpret_cast<const float4*>(t->qkv+h*K)[lane];
        float out=warp_sum(dot4(z,q));
        if (!lane) t->mixer[row]=out*silu(t->qkv[ConvDim+row]);
    }
    *state=z;
}
__global__ void gdp_norm(float* y, const BF* w) {
    y+=blockIdx.y*(sizeof(Scratch)/sizeof(float));
    int h=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int i=h*V+threadIdx.x%32;
    float a=y[i],b=y[i+32];
    float inv=rsqrtf(warp_sum(a*a+b*b)/V+1e-5f);
    y[i]=a*inv*bf(w[i]); y[i+32]=b*inv*bf(w[i+32]);
}

__global__ void ln(float* dst, const float* src, const BF* w, const BF* bias, int n) {
    dst+=blockIdx.x*(sizeof(Scratch)/4);
    src+=blockIdx.x*(sizeof(Scratch)/4);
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
    row+=blockIdx.y*CacheWidth;
    t+=blockIdx.y;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    row[i]=round_bf(i<MQDim*2 ? t->qkv[MQHeads*MQDim+i] : t->index_key[i-MQDim*2]);
}
__global__ void index_score(const Scratch* t, const BF* cache, float* scores, int* ids, int n) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row>=n) return;
    int m=blockIdx.y;
    scores+=m*n; ids+=m*n; t+=m;
    if(row>=n-int(gridDim.y)+m+1) {
        if(!lane) { scores[row]=-CUDART_INF_F; ids[row]=-1; }
        return;
    }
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
    int m=blockIdx.z;
    if(ids) {ids+=m*count;count=SparseK;}
    else count-=int(gridDim.z)-1-m;
    p+=m*MQHeads*SparseK;
    q+=m*(sizeof(Scratch)/sizeof(float));
    if (j>=count) return;
    const BF* k=cache+size_t(ids?ids[j]:j)*CacheWidth;
    float sum=0;
    #pragma unroll
    for (int i=lane;i<MQDim;i+=32) sum=fmaf(q[h*MQDim+i],bf(k[i]),sum);
    sum=warp_sum(sum);
    if (!lane) p[h*SparseK+j]=sum*(1.f/16.f);
}
__global__ void softmax(float* p, int count) {
    p+=(blockIdx.x+blockIdx.y*MQHeads)*SparseK;
    if(count>SparseK) count=SparseK;
    else count-=int(gridDim.y)-1-int(blockIdx.y);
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
    int m=blockIdx.z;
    if(ids) {ids+=m*count;count=SparseK;}
    else count-=int(gridDim.z)-1-m;
    y+=m*(sizeof(Scratch)/sizeof(float));
    p+=m*MQHeads*SparseK;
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

// A token's 16 MQA heads share the same sparse indices and KV rows.
// Keep the per-head FMA and reduction orders of the scalar kernels.
template<int H>
__global__ void score_heads(const BF* cache,const int* ids,const float* q,float* p,int count) {
    int j=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int m=blockIdx.z;
    if(ids) { ids+=m*count; count=SparseK; }
    else count-=int(gridDim.z)-1-m;
    if(j>=count) return;
    const BF* k=cache+size_t(ids?ids[j]:j)*CacheWidth;
    p+=m*MQHeads*SparseK+blockIdx.y*H*SparseK;
    q+=m*(sizeof(Scratch)/sizeof(float))+blockIdx.y*H*MQDim;
    float dot[H]={};
    #pragma unroll
    for(int i=lane;i<MQDim;i+=32) {
        float v=bf(k[i]);
        #pragma unroll
        for(int h=0;h<H;++h) dot[h]=fmaf(q[h*MQDim+i],v,dot[h]);
    }
    #pragma unroll
    for(int h=0;h<H;++h) {
        float s=warp_sum(dot[h]);
        if(!lane) p[h*SparseK+j]=s*(1.f/16.f);
    }
}
template<int H>
__global__ void value_heads(const BF* cache,const int* ids,const float* p,float* y,int count) {
    int m=blockIdx.z;
    if(ids) { ids+=m*count; count=SparseK; }
    else count-=int(gridDim.z)-1-m;
    y+=m*(sizeof(Scratch)/sizeof(float))+blockIdx.y*H*MQDim;
    p+=m*MQHeads*SparseK+blockIdx.y*H*SparseK;
    __shared__ float sums[H][8][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, i=blockIdx.x*32+lane;
    float acc[H]={};
    #pragma unroll 4
    for(int j=warp;j<count;j+=8) {
        float v=bf(cache[size_t(ids?ids[j]:j)*CacheWidth+MQDim+i]);
        #pragma unroll
        for(int h=0;h<H;++h) acc[h]=fmaf(p[h*SparseK+j],v,acc[h]);
    }
    #pragma unroll
    for(int h=0;h<H;++h) sums[h][warp][lane]=acc[h];
    __syncthreads();
    if(warp<H) {
        float v=sums[warp][0][lane];
        #pragma unroll
        for(int j=1;j<8;++j) v+=sums[warp][j][lane];
        y[warp*MQDim+i]=v;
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
// Keep the indexed slot/weight arrays in parameter memory. A private copy
// otherwise costs 96 bytes per thread for every expert matrix-vector product.
#if __CUDACC_VER_MAJOR__ >= 12
#define NANO_GRID_PARAM __grid_constant__
#else
#define NANO_GRID_PARAM
#endif
__global__ void copy_rows(float4* dst,const float4* src,int width) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) {
        size_t pos=i+blockIdx.y*(sizeof(Scratch)/sizeof(float4));
        dst[pos]=src[pos];
    }
}

template<bool Activate>
__global__ void pack_chunk(const NANO_GRID_PARAM HotBatch batch,Scratch* rows) {
    int m=blockIdx.y;
    auto& t=rows[m];
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(Activate && i>=batch.jobs[m].selected.n*FF) return;
    float v=Activate ? relu2(t.work.hidden[i]) : t.route.input[i];
    float a=warp_max(fabsf(v));
    auto bits=__half_as_ushort(__float2half_rn(a/127.f));
    if(!(i%32)) t.work.scales[i/32]=bits;
    t.work.q[i]=bits ? __float2int_rn(v*(127.f/a)) : 0;
}

// A single token has no independent batch columns. Form an 8x8 matrix
// of dot products between eight K32 blocks using two K16 IMMA steps.
// Only the diagonal pairs share a scale. Extract these into the original
// DP4A lanes so both the FMA order and the warp reduction stay identical.
template<int N,int Width,bool First,class Plan>
__global__ void mx_imma(const NANO_GRID_PARAM Plan arg,Scratch* scratch) {
#if __CUDA_ARCH__ >= 750
    int m=blockIdx.z,job=blockIdx.y,lane=threadIdx.x%32;
    const Hot* p;
    if constexpr(sizeof(Plan)==sizeof(Hot)) p=&arg;
    else p=&arg.jobs[m];
    if(job>=p->selected.n) return;
    constexpr int blocks=Width/32;
    static_assert(blocks%8==0);
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const Byte* matrix=p->base+size_t(p->selected.slot[job])*ExpertBytes+(First?0:MatrixBytes);
    const unsigned* w=reinterpret_cast<const unsigned*>(matrix)+row*blocks*4;
    const Byte* exp=matrix+Groups*16+row*blocks;
    QuantWork& work=scratch[m].work;
    int off=First?0:job*blocks;
    const int2* x=reinterpret_cast<const int2*>(work.q)+off*4;
    float sum=0;
    #pragma unroll
    for(int start=0;start<blocks;start+=32) {
        int dot=0;
        #pragma unroll
        for(int g=0;g<32 && start+g<blocks;g+=8) {
            unsigned v=w[(start+g)*4+lane];
            int2 q=x[(start+g)*4+lane];
            int lo=0,hi=0;
            #pragma unroll
            for(int part=0;part<2;++part) {
                int a=expand4(v>>(part*16)),b=part?q.y:q.x;
                asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                    : "+r"(lo),"+r"(hi) : "r"(a),"r"(b));
            }
            int r=lane%8;
            int d=__shfl_sync(0xffffffffu,(lane&4)?hi:lo,4*r+r/2);
            if((lane&24)==g) dot=d;
        }
        if(start+lane<blocks) {
            unsigned e=exp[start+lane];
            float d=__uint_as_float(e<2 ? (0x00200000u<<e) : ((e-1)<<23));
            sum=fmaf(float(dot),d*__half2float(__ushort_as_half(work.scales[off+start+lane])),sum);
        }
    }
    sum=warp_sum(sum);
    if(!lane) (First?work.hidden:work.result)[job*N+row]=sum;
#else
    asm("trap;");
#endif
}

template<int N,int Width,bool First,class Plan>
__global__ void mx_gemv(const NANO_GRID_PARAM Plan arg, Scratch* scratch) {
    int m=blockIdx.z,job=blockIdx.y;
    const Hot* ptr;
    if constexpr(sizeof(Plan)==sizeof(Hot)) ptr=&arg;
    else ptr=&arg.jobs[m];
    const Hot& plan=*ptr;
    if(job>=plan.selected.n) return;
    QuantWork& work=scratch[m].work;
    const int* x=reinterpret_cast<const int*>(work.q);
    const uint16_t* scales=work.scales;
    float* y=First ? work.hidden : work.result;
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    const Byte* matrix=plan.base+size_t(plan.selected.slot[job])*ExpertBytes+(First?0:MatrixBytes);
    const uint4* w=reinterpret_cast<const uint4*>(matrix);
    const Byte* exp=matrix+Groups*16;
    int off=First ? 0 : job*(Width/32);
    float sum=0;
    for (int b=lane;b<Width/32;b+=32) {
        int i=row*(Width/32)+b;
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
    if (!lane) y[job*N+row]=sum;
}
__device__ __forceinline__ void merge_row(const Slice& a,Scratch* t,const BF* norm) {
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

__global__ void merge_norm(const NANO_GRID_PARAM Slice a,Scratch* t,const BF* norm) {
    merge_row(a,t,norm);
}
__global__ void merge_many(const NANO_GRID_PARAM HotBatch batch,Scratch* t,const BF* norm) {
    merge_row(batch.jobs[blockIdx.x].selected,t+blockIdx.x,norm);
}

// Match std::max_element's first-index tie break and reject nonfinite logits.
// A bad score wins the reduction and is reported as -1 to the host.
template<bool Final>
__global__ void select_best(const float* logits,int* work) {
    int id=Final ? work[threadIdx.x] : blockIdx.x*1024+threadIdx.x;
    float top=id<0 ? CUDART_INF_F : logits[id];
    if(!isfinite(top)) top=CUDART_INF_F;
    if constexpr(!Final) {
        for(int k=1;k<4;++k) {
            int i=blockIdx.x*1024+threadIdx.x+k*256;
            float v=logits[i];
            if(!isfinite(v)) v=CUDART_INF_F;
            if(v>top) {top=v;id=i;}
        }
    }
    float best=reduce<true>(top);
    int candidate=top==best ? id : Vocab;
    int first=__float2int_rn(-reduce<true>(-float(candidate)));
    if(!threadIdx.x) work[blockIdx.x]=isfinite(best) ? first : -1;
}
} // anonymous namespace

void greedy(const float* logits,int* work,Stream s) {
    static_assert(Vocab==256*1024);
    select_best<false><<<256,256,0,s>>>(logits,work);
    select_best<true><<<1,256,0,s>>>(logits,work);
}

void embed(const BF* embedding, int id, float* r, Stream s) {
    embed_kernel<<<D/256,256,0,s>>>(embedding+size_t(id)*D,r);
}
void read(Wide w, const float* r, float* x, Stream s,int n) { wide_read<<<dim3(1,n),256,0,s>>>(w,r,x); }
void write(Wide w, float* r, const float* a, const float* b, Stream s,int n) {
    wide_write<<<dim3(D/256,n),256,0,s>>>(w,r,a,b);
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
void activate(float* x, int size, Stream s,int n) { activation<<<dim3(size/256,n),256,0,s>>>(x); }
void gdp(GDP g, Scratch* t, Stream s,int n) {
    conv<<<ConvDim/256,256,0,s>>>(g,t->qkv,n);
    unit_qk<<<dim3((QDim+KDim)/K/4,n),128,0,s>>>(t->qkv);
    recurrence<<<GDPOut/4,128,0,s>>>(g,t,n);
    gdp_norm<<<dim3(Heads/4,n),128,0,s>>>(t->mixer,g.norm);
}
void layer_norm(float* dst, const float* src, const BF* w, const BF* bias, int n, Stream s,int batch) {
    ln<<<batch,256,0,s>>>(dst,src,w,bias,n);
}
size_t sort_bytes(int n) {
    size_t bytes=0;
    float *a=nullptr,*b=nullptr;
    int *i=nullptr,*j=nullptr;
    NANO_CU(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,a,b,i,j,n));
    return bytes;
}
size_t segmented_bytes(int count,int batch) {
    size_t n=0;
    float *a=nullptr,*b=nullptr;
    int *i=nullptr,*j=nullptr,*off=nullptr;
    NANO_CU(cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr,n,a,b,i,j,
        count*batch,batch,off,off));
    return n;
}
__global__ void segments(int* off,int count,int batch) {
    if(threadIdx.x<=batch) off[threadIdx.x]=threadIdx.x*count;
}
void attention(Scratch* t, AttentionWork w, uint16_t* cache, int pos, Stream s,int batch) {
    int count=pos+batch;
    // Limit score storage without shrinking the dense or MoE batch. Each
    // tile writes only its own KV rows and masks later keys in that tile.
    if(batch>1 && w.sort_items && count>w.sort_items/batch) {
        const int tile=std::max(1,w.sort_items/count);
        for(int j=0;j<batch;j+=tile)
            attention(t+j,w,cache,pos+j,s,std::min(tile,batch-j));
        return;
    }
    // Each query sees only its own causal prefix even when the whole block
    // has been written. Blocks straddling the dense boundary use scalar calls.
    if(batch>1 && pos<SparseK && count>SparseK) {
        for(int j=0;j<batch;++j) attention(t+j,w,cache,pos+j,s,1);
        return;
    }
    save_cache<<<dim3(CacheWidth/128,batch),128,0,s>>>(t,cache+size_t(pos)*CacheWidth);
    const int* ids=nullptr;
    if (count>SparseK) {
        index_score<<<dim3((count+3)/4,batch),128,0,s>>>(t,cache,w.scores,w.indices,count);
        if(batch==1) {
            NANO_CU(cub::DeviceRadixSort::SortPairsDescending(w.temp,w.temp_bytes,w.scores,
                w.sorted_scores,w.indices,w.selected,count,0,32,s));
        } else {
            segments<<<1,512,0,s>>>(w.offsets,count,batch);
            NANO_CU(cub::DeviceSegmentedRadixSort::SortPairsDescending(w.temp,w.temp_bytes,
                    w.scores,w.sorted_scores,w.indices,w.selected,count*batch,batch,
                    w.offsets,w.offsets+1,0,32,s));
        }
        ids=w.selected;
    }
    int keys=ids ? SparseK : count;
    if(batch>1) {
        score_heads<4><<<dim3((keys+3)/4,MQHeads/4,batch),128,0,s>>>(cache,ids,t->qkv,w.probs,count);
        softmax<<<dim3(MQHeads,batch),256,0,s>>>(w.probs,count);
        value_heads<4><<<dim3(MQDim/32,MQHeads/4,batch),256,0,s>>>(cache,ids,w.probs,t->mixer,count);
        return;
    }
    mqa_score<<<dim3((keys+3)/4,MQHeads,batch),128,0,s>>>(cache,ids,t->qkv,w.probs,count);
    softmax<<<dim3(MQHeads,batch),256,0,s>>>(w.probs,count);
    mqa_value<<<dim3(MQDim/32,MQHeads,batch),256,0,s>>>(cache,ids,w.probs,t->mixer,count);
}
bool tensor_decode() {
    static const bool enabled=[] {
        const char* v=std::getenv("NANO_TENSOR_DECODE");
        return v && std::string(v)=="1";
    }();
    return enabled;
}
void experts(Hot p, Scratch* t, Stream s,bool tensor) {
    int n=p.selected.n;
    if (!n) return;
    QuantWork* w=&t->work;
    quantize<false><<<Latent/128,128,0,s>>>(t->route.input,w->q,w->scales);
    if(tensor) mx_imma<FF,Latent,true><<<dim3(FF/4,n),128,0,s>>>(p,t);
    else mx_gemv<FF,Latent,true><<<dim3(FF/4,n),128,0,s>>>(p,t);
    quantize<true><<<n*FF/128,128,0,s>>>(w->hidden,w->q,w->scales);
    if(tensor) mx_imma<Latent,FF,false><<<dim3(Latent/4,n),128,0,s>>>(p,t);
    else mx_gemv<Latent,FF,false><<<dim3(Latent/4,n),128,0,s>>>(p,t);
}
void copy_batch(float* dst,const float* src,int width,int count,Stream s) {
    copy_rows<<<dim3((width+511)/512,count),128,0,s>>>(reinterpret_cast<float4*>(dst),
        reinterpret_cast<const float4*>(src),width/4);
}
void experts_batch(HotBatch plan,Scratch* t,Stream s) {
    pack_chunk<false><<<dim3(Latent/128,MaxChunk),128,0,s>>>(plan,t);
    if(tensor_decode()) mx_imma<FF,Latent,true><<<dim3(FF/4,Top,MaxChunk),128,0,s>>>(plan,t);
    else mx_gemv<FF,Latent,true><<<dim3(FF/4,Top,MaxChunk),128,0,s>>>(plan,t);
    pack_chunk<true><<<dim3(FF*Top/128,MaxChunk),128,0,s>>>(plan,t);
    if(tensor_decode()) mx_imma<Latent,FF,false><<<dim3(Latent/4,Top,MaxChunk),128,0,s>>>(plan,t);
    else mx_gemv<Latent,FF,false><<<dim3(Latent/4,Top,MaxChunk),128,0,s>>>(plan,t);
}
void combine_batch(HotBatch plan,Scratch* t,const BF* norm,Stream s) {
    merge_many<<<MaxChunk,256,0,s>>>(plan,t,norm);
}
void combine(Hot p, Scratch* t, const BF* norm, Stream s) {
    merge_norm<<<1,256,0,s>>>(p.selected,t,norm);
}

} // namespace strata::nano::gpu
