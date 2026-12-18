#include "wide.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>

namespace strata::nano {
namespace {
void blas(cublasStatus_t rc) {
    if(rc!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("prefill cuBLAS error "+std::to_string(int(rc)));
}
__global__ void pack_w(const BF* src,half* dst,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) dst[i]=__float2half_rn(__uint_as_float(unsigned(src[i])<<16));
}
__global__ void pack_x(const float* x,half* dst,int k) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<k) dst[blockIdx.y*k+i]=__float2half_rn(x[blockIdx.y*Pitch+i]);
}
__global__ void store_y(const float* y,float* out,int rows) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows) out[blockIdx.y*Pitch+i]=y[blockIdx.y*rows+i];
}
__device__ __forceinline__ float sum(float v) {
    #pragma unroll
    for(int d=16;d;d/=2) v+=__shfl_xor_sync(0xffffffffu,v,d);
    return v;
}

template<bool Second>
__global__ void quant(const Scratch* t,const float* hidden,const WorkList* map,
                      signed char* q,float* scale,int count) {
    constexpr int K0=Second?FF:Latent;
    const int row=blockIdx.y, j=blockIdx.x*128+threadIdx.x;
    if(row>=count) return;
    float v;
    if constexpr(Second) {
        int id=map->order[row];
        v=16.f*tanhf(fmaxf(hidden[id*FF+j],0.f)/16.f);
        v*=v;
    } else v=t[row].route.input[j];
    float m=fabsf(v);
    #pragma unroll
    for(int d=16;d;d/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
    float f=__half2float(__float2half_rn(m/127.f));
    int i=(Second?map->order[row]:row)*K0+j;
    if(!(j%32)) scale[i/32]=f;
    q[i]=f>0 ? __float2int_rn(v*(127.f/m)) : 0;
}

// E2M1 codes decoded to twice their exact value for signed INT8 MMA.
__device__ __forceinline__ int unpack(unsigned v) {
    unsigned mag=__byte_perm(0x03020100u,0x0c080604u,v&0x7777u);
    unsigned neg=__byte_perm(0,0x01010101u,(v&0x8888u)>>1);
    return int(((mag|0x80808080u)-neg)^(neg*255u)^0x80808080u);
}

__device__ __forceinline__ void immas(int& a,int& b,int w,int x) {
#if __CUDA_ARCH__ >= 750
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(a),"+r"(b) : "r"(w),"r"(x));
#else
    asm("trap;");
#endif
}

// A warp computes 8 rows for up to 8 tokens assigned to the same expert.
// Two K16 IMMA operations share one E8M0 weight and one activation scale.
template<bool First>
__global__ void grouped(const WorkList* __restrict__ list,const int2* __restrict__ q,
                        const float* __restrict__ scales,float* __restrict__ out) {
    constexpr int K0=First?Latent:FF,N0=First?FF:Latent;
    int lane=threadIdx.x%32,r=lane/4,c=lane%4;
    const Group& tile=list->groups[blockIdx.y];
    int row=blockIdx.x*32+threadIdx.x/4;
    const Byte* matrix=tile.matrix+(First?0:MatrixBytes);
    const unsigned* w=reinterpret_cast<const unsigned*>(matrix)+row*(K0/8);
    const Byte* exponent=matrix+Groups*16+row*(K0/32);
    int src=max(0,tile.ids[r]);
    int j0=tile.ids[2*c], j1=tile.ids[2*c+1];
    int ix=First?src/Top:src;
    int i0=First?max(j0,0)/Top:max(j0,0),i1=First?max(j1,0)/Top:max(j1,0);
    float a=0,b=0;
    #pragma unroll 4
    for(int k=0;k<K0/32;++k) {
        unsigned v=w[4*k+c];
        int2 x=q[ix*(K0/8)+4*k+c];
        int u=0,t=0;
        immas(u,t,unpack(v),x.x);
        immas(u,t,unpack(v>>16),x.y);
        unsigned e=exponent[k];
        float d=__uint_as_float(e<2 ? (0x00200000u<<e) : ((e-1)<<23));
        a=fmaf(float(u),d*scales[i0*(K0/32)+k],a);
        b=fmaf(float(t),d*scales[i1*(K0/32)+k],b);
    }
    if(j0>=0) out[j0*N0+row]=a;
    if(j1>=0) out[j1*N0+row]=b;
}

__global__ void scatter(const WorkList* map,const float* src,Scratch* dest) {
    int id=map->order[blockIdx.y], col=blockIdx.x*256+threadIdx.x;
    dest[id/Top].work.result[(id%Top)*Latent+col]=src[id*Latent+col];
}

__global__ void merge_rows(Scratch* rows,const BF* norm,const Slice* reduce) {
    __shared__ float buf[8];
    const Slice& sl=reduce[blockIdx.x];
    auto& row=rows[blockIdx.x];
    float z[3],ss=0;
    #pragma unroll
    for(int k=0;k<3;++k) {
        int i=k*256+threadIdx.x;
        float x=row.cold[i];
        for(int j=0;j<sl.n;++j) x=fmaf(sl.weight[j],row.work.result[j*Latent+i],x);
        ss=fmaf(x,x,ss);
        z[k]=x;
    }
    int lane=threadIdx.x%32;
    ss=sum(ss);
    if(!lane) buf[threadIdx.x/32]=ss;
    __syncthreads();
    float inv=rsqrtf(sum(lane<8 ? buf[lane]:0.f)/Latent+1.e-5f);
    #pragma unroll
    for(int k=0;k<3;++k) {
        int i=k*256+threadIdx.x;
        row.latent[i]=z[k]*inv*__uint_as_float(unsigned(norm[i])<<16);
    }
}
} // namespace

struct TensorBlock::Impl {
    int device, max_rows,max_cols;
    half *w,*x;
    float* y;
    cublasHandle_t handle{};
    Impl(DeviceArena& a,int nr,int nc):device(a.device),max_rows(nr),max_cols(nc) {
        w=a.reserve<half>(4608*D);
        x=a.reserve<half>(Large*nc);
        y=a.reserve<float>(Large*nr);
        blas(cublasCreate(&handle));
    }
    ~Impl() { cudaSetDevice(device); cublasDestroy(handle); }
};
TensorBlock::TensorBlock(DeviceArena& a,int nr,int nc):p(std::make_unique<Impl>(a,nr,nc)) {}
TensorBlock::~TensorBlock()=default;
void TensorBlock::pack(BF* weights,size_t elements) {
    pack_w<<<(elements+255)/256,256>>>(weights,reinterpret_cast<half*>(weights),int(elements));
    NANO_CU(cudaDeviceSynchronize());
}
void TensorBlock::run(const BF* w,int rows,int cols,const float* x,float* y,int n,Stream s,bool packed) {
    if((!packed && int64_t(rows)*cols>4608*D) ||
       rows>p->max_rows || cols>p->max_cols || n>Large)
        throw std::runtime_error("prefill GEMM shape");
    blas(cublasSetStream(p->handle,s));
    if(!packed) pack_w<<<(rows*cols+255)/256,256,0,s>>>(w,p->w,rows*cols);
    pack_x<<<dim3((cols+127)/128,n),128,0,s>>>(x,p->x,cols);
    const float one=1,zero=0;
    blas(cublasGemmEx(p->handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,n,cols,&one,
         packed?reinterpret_cast<const half*>(w):p->w,CUDA_R_16F,cols,p->x,CUDA_R_16F,cols,&zero,p->y,CUDA_R_32F,rows,
         CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    store_y<<<dim3((rows+127)/128,n),128,0,s>>>(p->y,y,rows);
}

struct Grouped::Impl {
    WorkList* list;
    WorkList* host;
    float *hidden,*out,*scale;
    signed char* q;
    Impl(DeviceArena& a) {
        list=a.reserve<WorkList>(1);
        NANO_CU(cudaMallocHost(&host,sizeof(WorkList)));
        hidden=a.reserve<float>(Jobs*FF);
        out=a.reserve<float>(Jobs*Latent);
        scale=a.reserve<float>(Jobs*FF/32);
        q=a.reserve<signed char>(Jobs*FF);
        NANO_CU(cudaMemset(scale,0,Jobs*FF/32*sizeof(float)));
        NANO_CU(cudaMemset(q,0,Jobs*FF));
    }
    ~Impl() { cudaFreeHost(host); }
};
Grouped::Grouped(DeviceArena& a):p(std::make_unique<Impl>(a)) {}
Grouped::~Grouped()=default;
WorkList* Grouped::host() {return p->host;}
void Grouped::run(Scratch* t,Plan plan,int n,Stream s) {
    if(!plan.jobs) return;
    NANO_CU(cudaMemcpyAsync(p->list,p->host,sizeof(WorkList),cudaMemcpyHostToDevice,s));
    quant<false><<<dim3(Latent/128,n),128,0,s>>>(t,nullptr,nullptr,p->q,p->scale,n);
    grouped<true><<<dim3(FF/32,plan.groups),128,0,s>>>(p->list,(int2*)p->q,p->scale,p->hidden);
    quant<true><<<dim3(FF/128,plan.jobs),128,0,s>>>(t,p->hidden,p->list,p->q,p->scale,plan.jobs);
    grouped<false><<<dim3(Latent/32,plan.groups),128,0,s>>>(p->list,(int2*)p->q,p->scale,p->out);
    scatter<<<dim3(Latent/256,plan.jobs),256,0,s>>>(p->list,p->out,t);
    NANO_CU(cudaGetLastError());
}
void wide_merge(Scratch* t,const BF* norm,int n,const Slice* reduce,Stream s) {
    merge_rows<<<n,256,0,s>>>(t,norm,reduce);
}
} // namespace strata::nano
