#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define CA_AVX2_DISPATCH
#if !defined(__clang__) && __GNUC__ >= 12
#define CA_VNNI_DISPATCH
#endif
#endif

namespace ca::nnue {
// U8 activations, symmetric per-neuron S8 weights. Even the longest row
// (2048 * 255 * 127) fits in a signed 32-bit sum. Pad only the weights.
struct Dense8 {
    unsigned cols=0,rows=0,pitch=0;
    std::vector<int8_t> weights;
    std::vector<float> scales,bias;

    void pack(const float* src,unsigned n,unsigned m) {
        cols=n; rows=m; pitch=(n+31)&~31u;
        weights.assign(pitch*rows,0);
        scales.resize(rows);
        bias.assign(src+n*m,src+n*m+m);
        for (unsigned j=0;j<m;++j) {
            float peak=0;
            for (unsigned i=0;i<n;++i) peak=std::max(peak,std::abs(src[j*n+i]));
            scales[j]=peak/(127.f*255.f);
            if (peak>0) for (unsigned i=0;i<n;++i)
                weights[j*pitch+i]=int8_t(std::round((src[j*n+i]/peak)*127.f));
        }
    }

    using Kernel=void(*)(const Dense8&,const uint8_t*,float*);
    static void scalar(const Dense8& layer,const uint8_t* x,float* out) {
        for (unsigned j=0;j<layer.rows;++j) {
            int sum=0;
            const auto* w=layer.weights.data()+j*layer.pitch;
            for (unsigned i=0;i<layer.cols;++i) sum+=int(x[i])*w[i];
            out[j]=layer.bias[j]+sum*layer.scales[j];
        }
    }
#ifdef CA_AVX2_DISPATCH
    __attribute__((target("avx2")))
    static int reduce(__m256i x) {
        auto v=_mm_add_epi32(_mm256_castsi256_si128(x),_mm256_extracti128_si256(x,1));
        v=_mm_add_epi32(v,_mm_srli_si128(v,8));
        return _mm_cvtsi128_si32(_mm_add_epi32(v,_mm_srli_si128(v,4)));
    }
    __attribute__((target("avx2")))
    static void avx2(const Dense8& layer,const uint8_t* x,float* out) {
        const auto mask=_mm256_set1_epi8(127),ones=_mm256_set1_epi16(1);
        for (unsigned j=0;j<layer.rows;++j) {
            auto sum=_mm256_setzero_si256();
            auto w=layer.weights.data()+j*layer.pitch;
            for (unsigned i=0;i<layer.pitch;i+=32) {
                auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i));
                auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
                // Split the high bit so neither pairwise multiply-add can saturate.
                auto lo=_mm256_maddubs_epi16(_mm256_and_si256(a,mask),b);
                auto hi=_mm256_maddubs_epi16(_mm256_andnot_si256(mask,a),b);
                sum=_mm256_add_epi32(sum,_mm256_madd_epi16(lo,ones));
                sum=_mm256_add_epi32(sum,_mm256_madd_epi16(hi,ones));
            }
            out[j]=layer.bias[j]+reduce(sum)*layer.scales[j];
        }
    }
#ifdef CA_VNNI_DISPATCH
    __attribute__((target("avx2,avxvnni")))
    static void vnni(const Dense8& layer,const uint8_t* x,float* out) {
        for (unsigned j=0;j<layer.rows;++j) {
            auto sum=_mm256_setzero_si256();
            auto w=layer.weights.data()+j*layer.pitch;
            for (unsigned i=0;i<layer.pitch;i+=32) {
                auto a=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+i));
                auto b=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+i));
                sum=_mm256_dpbusd_avx_epi32(sum,a,b);
            }
            out[j]=layer.bias[j]+reduce(sum)*layer.scales[j];
        }
    }
#endif
#endif
    static Kernel select() {
#ifdef CA_AVX2_DISPATCH
        if (__builtin_cpu_supports("avx2")) {
#ifdef CA_VNNI_DISPATCH
            if (__builtin_cpu_supports("avxvnni")) return vnni;
#endif
            return avx2;
        }
#endif
        return scalar;
    }
    static const char* name() {
#ifdef CA_VNNI_DISPATCH
        if (select()==vnni) return "int8-avx-vnni";
#endif
#ifdef CA_AVX2_DISPATCH
        if (select()==avx2) return "int8-avx2";
#endif
        return "int8-scalar";
    }
};

inline void activate8(const float* src,uint8_t* out,unsigned n) {
    for (unsigned i=0;i<n;++i)
        out[i]=uint8_t(std::clamp(src[i],0.f,1.f)*255.f+0.5f);
}
} // namespace ca::nnue
