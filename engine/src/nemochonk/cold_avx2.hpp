#pragma once
#include <immintrin.h>
#include <cstring>
#include <cstdint>

// Two K32 weight blocks per AVX register, separate exponents. Each 128-bit
// lane handles the matching half of one of Strata's two FMA accumulators.
namespace strata::nano::cold {
struct alignas(32) Pair {
    __m256i lo,hi,alo,ahi;
    __m256 scale;
};
inline void prepare(Pair* pairs, const uint8_t* q8, int count) {
    for(int i=0;i<count/64;++i) {
        auto* p=q8+i*68;
        auto a=_mm256_loadu_si256((const __m256i*)(p+2));
        auto b=_mm256_loadu_si256((const __m256i*)(p+36));
        auto& q=pairs[i];
        q.lo=_mm256_permute2x128_si256(a,b,0x20);
        q.hi=_mm256_permute2x128_si256(a,b,0x31);
        q.alo=_mm256_abs_epi8(q.lo);
        q.ahi=_mm256_abs_epi8(q.hi);
        uint16_t d1,d2;
        std::memcpy(&d1,p,2); std::memcpy(&d2,p+34,2);
        q.scale=_mm256_set_m128(_mm_set1_ps(_cvtsh_ss(d2)),_mm_set1_ps(_cvtsh_ss(d1)));
    }
}

inline __m256 quad(__m256i w,__m256i x,__m256i mag) {
    __m256i v=_mm256_maddubs_epi16(mag,_mm256_sign_epi8(w,x));
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(v,_mm256_set1_epi16(1)));
}

template<int K>
inline float dot_row(const uint8_t* codes, const uint8_t* scales, const Pair* q) {
    const __m256i lut=_mm256_broadcastsi128_si256(_mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12));
    const __m256i mask=_mm256_set1_epi8(15);
    auto low=_mm256_setzero_ps(), high=low;
    for(int i=0;i<K/64;++i) {
        __m256i v=_mm256_loadu_si256((const __m256i*)(codes+32*i));
        auto lo=_mm256_shuffle_epi8(lut,_mm256_and_si256(v,mask));
        auto hi=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(v,4),mask));
        auto exp=[](unsigned e){return int(e<2 ? (0x00200000u<<e) : ((e-1)<<23));};
        __m256i d=_mm256_set_m128i(_mm_set1_epi32(exp(scales[2*i+1])),_mm_set1_epi32(exp(scales[2*i])));
        auto scale=_mm256_mul_ps(q[i].scale,_mm256_castsi256_ps(d));
        low=_mm256_fmadd_ps(quad(lo,q[i].lo,q[i].alo),scale,low);
        high=_mm256_fmadd_ps(quad(hi,q[i].hi,q[i].ahi),scale,high);
    }
    auto fold=[](__m256 a){return _mm_add_ps(_mm256_castps256_ps128(a),_mm256_extractf128_ps(a,1));};
    auto r=_mm_add_ps(fold(low),fold(high));
    r=_mm_add_ps(r,_mm_movehl_ps(r,r));
    return _mm_cvtss_f32(_mm_add_ss(r,_mm_movehdup_ps(r)));
}
} // namespace strata::nano::cold
