#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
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
constexpr unsigned Width=256, Hidden=32, Encoding=1;
using Indices=std::array<std::array<int32_t,32>,2>;
using Sum=std::array<float,Width>;
using Accumulator=std::array<Sum,2>;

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
    size_t bias;
    std::string identity;

    void add(Sum& acc,int index,float sign) const {
        const float* w=weights.data()+index*Width;
        for (unsigned i=0;i<Width;++i) acc[i]+=sign*w[i];
    }
    template<class P>
    void refresh(const P& p,int b,Sum& acc) const {
        std::copy_n(weights.data()+bias,Width,acc.begin());
        int group=bucket<P>(p.state().king[b],b);
        for (int i=0;i<P::S;++i)
            if (char c=p.piece(i)) add(acc,feature<P>(group,b,i,c),1);
    }
public:
    explicit Network(const std::string& path,bool xq) {
        if (path.find('\0')!=std::string::npos) throw ModelError("invalid model path");
        std::ifstream file(utf8_path(path),std::ios::binary);
        char magic[8];
        std::array<uint32_t,12> h{};
        if (!file.read(magic,8) || std::memcmp(magic,"CA-NNUE\0",8) ||
            !file.read(reinterpret_cast<char*>(h.data()),sizeof h))
            throw ModelError("missing or invalid CA-NNUE header");
        const unsigned count=xq ? 11340 : 12288;
        bias=count*Width;
        const size_t n=bias+Width+2*Width*Hidden+Hidden+Hidden+1;
        if (h[0]!=1 || h[1]!=0x01020304 || h[2]!=(xq?2u:1u) || h[3]!=Encoding ||
            h[4]!=count || h[5]!=Width || h[6]!=Hidden || h[7]!=1 || h[8]!=1 ||
            h[9]!=100 || h[10]!=n*sizeof(float))
            throw ModelError("model variant, format, dimensions or feature version mismatch");
        weights.resize(n);
        if (!file.read(reinterpret_cast<char*>(weights.data()),h[10]) || file.peek()!=EOF ||
            crc32(weights.data(),h[10],crc32(h.data(),44))!=h[11])
            throw ModelError("CA-NNUE size or checksum mismatch");
        for (float v:weights) if (!std::isfinite(v) || std::abs(v)>20000)
            throw ModelError("invalid CA-NNUE weight");
        identity=std::string(xq?"xiangqi":"chess")+"-v1-"+std::to_string(h[11]);
    }
    const std::string& id() const { return identity; }

    template<class P>
    Accumulator full(const P& p) const {
        Accumulator acc;
        for (int b=0;b<2;++b) refresh(p,b,acc[b]);
        return acc;
    }

    // Child board already holds the final squares. The undo record supplies
    // removed pieces and the old king buckets, including all special moves.
    template<class P,class Undo>
    void update(Accumulator& acc,const P& p,const Undo& undo) const {
        auto m=undo.move;
        for (int b=0;b<2;++b) {
            int group=bucket<P>(p.state().king[b],b);
            if (group!=bucket<P>(undo.before.king[b],b)) {
                refresh(p,b,acc[b]);
                continue;
            }
            auto apply=[&](int i,char c,float sign){add(acc[b],feature<P>(group,b,i,c),sign);};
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

    float score(const Accumulator& acc,bool black) const {
        std::array<float,Width*2> input;
        for (int side=0;side<2;++side)
            for (unsigned i=0;i<Width;++i)
                input[side*Width+i]=std::clamp(acc[side^black][i],0.f,1.f);
        const float* matrix=weights.data()+bias+Width;
        const float* hidden_bias=matrix+input.size()*Hidden;
        const float* output=hidden_bias+Hidden;
        float result=output[Hidden];
        for (unsigned j=0;j<Hidden;++j) {
            float value=hidden_bias[j];
            for (unsigned i=0;i<input.size();++i) value+=input[i]*matrix[j*input.size()+i];
            result+=output[j]*std::clamp(value,0.f,1.f);
        }
        return result;
    }
};
using Model=std::shared_ptr<const Network>;
} // namespace ca::nnue
