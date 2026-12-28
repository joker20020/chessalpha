#pragma once
#include "int8.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ca::nnue {
inline std::filesystem::path utf8_path(const std::string& path) {
    if (path.find('\0')!=std::string::npos) throw std::invalid_argument("invalid path");
    return std::filesystem::path(std::u8string(path.begin(),path.end()));
}
static_assert(sizeof(float)==4 && std::endian::native==std::endian::little);
constexpr unsigned MaxWidth=1024, MaxHidden=256, Encoding=1;
using Indices=std::array<std::array<int32_t,32>,2>;


inline uint32_t crc32(const void* data,size_t size,uint32_t previous=0) {
    static constexpr auto lookup=[] {
        std::array<uint32_t,256> table{};
        for (unsigned i=0;i<table.size();++i) {
            unsigned r=i;
            for (int bit=0;bit<8;++bit) r=(r>>1)^((r&1)?0xedb88320u:0);
            table[i]=r;
        }
        return table;
    }();
    auto bytes=static_cast<const unsigned char*>(data);
    uint32_t sum=~previous;
    for (size_t i=0;i<size;++i) sum=lookup[(sum^bytes[i])&255]^(sum>>8);
    return ~sum;
}

template<class P>
int bucket(int king,bool black) {
    int x=king%P::W, y=king/P::W;
    if (black) y=P::H-1-y;
    if constexpr (P::W==9) return 3*y+x-3;
    return 4*(y/2)+x/2;
}

template<class P>
int feature(int group,bool black,int sq,char pc) {
    constexpr std::string_view pieces=P::W==9 ? "KABNRCP" : "KQRBNP";
    bool dark=pc>='a';
    int kind=int(pieces.find(char(dark?pc-32:pc)));
    if (dark!=black) kind+=int(pieces.size());
    if (black) sq=(P::H-1-sq/P::W)*P::W+sq%P::W;
    return (group*int(pieces.size())*2+kind)*P::S+sq;
}

// Row 0 is always the side to move. The internal accumulator uses absolute sides.
template<class P>
Indices indices(const P& p) {
    Indices rows;
    for (int b=0;b<2;++b) {
        auto& row=rows[b^p.state().black];
        row.fill(-1);
        size_t n=0;
        int group=bucket<P>(p.state().king[b],b);
        for (int sq=0;sq<P::S;++sq) if (auto c=p.piece(sq)) {
            if (n==row.size()) throw std::invalid_argument("NNUE supports up to 32 pieces");
            row[n++]=feature<P>(group,b,sq,c);
        }
    }
    return rows;
}

// Treat even color-flipped transpositions as duplicates when splitting data.
template<class P>
uint64_t input_key(const P& p) {
    auto rows=indices(p);
    uint64_t key=14695981039346656037ULL;
    for (auto& row:rows) {
        std::sort(row.begin(),row.end());
        for (int f:row) key=(key^uint32_t(f))*1099511628211ULL;
    }
    return key;
}

struct ModelError: std::runtime_error { using std::runtime_error::runtime_error; };

class Network {
    std::vector<float> weights;
    unsigned width,hidden,second;
    size_t bias;
    Dense8 first8,second8;
    Dense8::Kernel kernel=Dense8::select();
    std::string identity;

    void add(float* acc,int index,float sign) const {
        const float* w=weights.data()+index*width;
        for (unsigned i=0;i<width;++i) acc[i]+=sign*w[i];
    }
    template<class P>
    void refresh(const P& p,int b,float* acc) const {
        std::copy_n(weights.data()+bias,width,acc);
        int group=bucket<P>(p.state().king[b],b);
        for (int i=0;i<P::S;++i)
            if (char c=p.piece(i)) add(acc,feature<P>(group,b,i,c),1);
    }
public:
    explicit Network(const std::string& path,bool xq) {
        if (path.find('\0')!=std::string::npos) throw ModelError("invalid model path");
        std::ifstream file(utf8_path(path),std::ios::binary);
        char magic[8];
        // v2 appends the optional second hidden width just before the CRC.
        std::array<uint32_t,13> h{};
        if (!file.read(magic,8) || std::memcmp(magic,"CA-NNUE\0",8) ||
            !file.read(reinterpret_cast<char*>(h.data()),12*sizeof(uint32_t)))
            throw ModelError("missing or invalid CA-NNUE header");
        const bool legacy=h[0]==1;
        if (!legacy && (h[0]!=2 || !file.read(reinterpret_cast<char*>(&h[12]),sizeof(uint32_t))))
            throw ModelError("unsupported or truncated CA-NNUE header");
        const unsigned count=xq ? 11340 : 12288;
        width=h[5];
        hidden=h[6];
        second=legacy?0:h[11];
        if (h[1]!=0x01020304 || h[2]!=(xq?2u:1u) || h[3]!=Encoding ||
            h[4]!=count || h[7]!=1 || h[8]!=1 || h[9]!=100 ||
            (legacy && (width!=256 || hidden!=32)) ||
            !width || width>MaxWidth || !hidden || hidden>MaxHidden || second>MaxHidden)
            throw ModelError("model variant, format, dimensions or feature version mismatch");
        bias=count*width;
        const size_t n=bias+width+(2*width+1)*hidden+(hidden+1)*second+(second?second:hidden)+1;
        if (h[10]!=n*sizeof(float)) throw ModelError("CA-NNUE payload length mismatch");
        const unsigned crc=legacy?11:12;
        weights.resize(n);
        if (!file.read(reinterpret_cast<char*>(weights.data()),h[10]) || file.peek()!=EOF ||
            crc32(weights.data(),h[10],crc32(h.data(),crc*sizeof(uint32_t)))!=h[crc])
            throw ModelError("CA-NNUE size or checksum mismatch");
        for (float v:weights) if (!std::isfinite(v) || std::abs(v)>20000)
            throw ModelError("invalid CA-NNUE weight");
        const auto* matrix=weights.data()+bias+width;
        first8.pack(matrix,stride(),hidden);
        if (second) second8.pack(matrix+(stride()+1)*hidden,hidden,second);
        identity=std::string(xq?"xiangqi":"chess")+"-v"+std::to_string(h[0])+"-"+std::to_string(h[crc]);
    }
    unsigned stride() const { return 2*width; }
    std::array<unsigned,3> dimensions() const { return {width,hidden,second}; }
    const std::string& id() const { return identity; }

    template<class P>
    std::vector<float> full(const P& p) const {
        std::vector<float> acc(stride());
        for (int b=0;b<2;++b) refresh(p,b,acc.data()+b*width);
        return acc;
    }

    // Child board already holds the final squares. The undo record supplies
    // removed pieces and the old king buckets, including all special moves.
    template<class P,class Undo>
    void update(std::span<float> acc,const P& p,const Undo& undo) const {
        auto m=undo.move;
        for (int b=0;b<2;++b) {
            int group=bucket<P>(p.state().king[b],b);
            if (group!=bucket<P>(undo.before.king[b],b)) {
                refresh(p,b,acc.data()+b*width);
                continue;
            }
            auto apply=[&](int i,char c,float sign){add(acc.data()+b*width,feature<P>(group,b,i,c),sign);};
            apply(m.from,undo.piece,-1);
            if (undo.captured)
                apply(m.en_passant ? m.from/P::W*P::W+m.to%P::W : m.to,undo.captured,-1);
            if (m.castle) {
                int to=(m.from+m.to)/2;
                apply(m.to>m.from ? m.from+3 : m.from-4,p.piece(to),-1);
                apply(to,p.piece(to),1);
            }
            apply(m.to,p.piece(m.to),1);
        }
    }

    // Keep incremental sums and the small output projection in FP32. Quantize
    // only the expensive dense layers; the original on-disk weights stay intact.
    float fast_score(std::span<const float> acc,bool black) const {
        std::array<uint8_t,MaxWidth*2> input;
        for (unsigned side=0;side<2;++side)
            activate8(acc.data()+(side^black)*width,input.data()+side*width,width);
        std::fill(input.data()+stride(),input.data()+first8.pitch,0);
        std::array<float,MaxHidden> h;
        kernel(first8,input.data(),h.data());
        if (second) {
            activate8(h.data(),input.data(),hidden);
            std::fill(input.data()+hidden,input.data()+second8.pitch,0);
            kernel(second8,input.data(),h.data());
        }
        const unsigned n=second?second:hidden;
        const auto* output=weights.data()+weights.size()-n-1;
        float result=output[n];
        for (unsigned j=0;j<n;++j) result+=output[j]*std::clamp(h[j],0.f,1.f);
        return result;
    }

    float score(std::span<const float> acc,bool black) const {
        std::array<float,MaxWidth*2> input;
        for (int side=0;side<2;++side)
            for (unsigned i=0;i<width;++i)
                input[side*width+i]=std::clamp(acc[(side^black)*width+i],0.f,1.f);
        const float* matrix=weights.data()+bias+width;
        auto layer=[&](const float* in,unsigned cols,float* out,unsigned rows) {
            const float* offsets=matrix+cols*rows;
            for (unsigned j=0;j<rows;++j) {
                float value=offsets[j];
                for (unsigned i=0;i<cols;++i) value+=in[i]*matrix[j*cols+i];
                out[j]=std::clamp(value,0.f,1.f);
            }
            matrix=offsets+rows;
        };
        std::array<float,MaxHidden> first;
        layer(input.data(),stride(),first.data(),hidden);
        // The concatenated input is no longer needed after the first layer.
        if (second) layer(first.data(),hidden,input.data(),second);
        const float* last=second?input.data():first.data();
        unsigned size=second?second:hidden;
        float result=matrix[size];
        for (unsigned j=0;j<size;++j) result+=matrix[j]*last[j];
        return result;
    }
};
using Model=std::shared_ptr<const Network>;
} // namespace ca::nnue
