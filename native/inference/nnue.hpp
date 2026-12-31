#pragma once
#include "int8.hpp"
#include "pika_features.hpp"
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
constexpr unsigned Encoding=1;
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
    float scale;
    bool modern=false;
    unsigned heads=1,flags=0,psqt=0;
    size_t matrices=0,head_size=0;
    struct Stack { Dense8 first,second; };
    std::vector<Stack> stacks;
    unsigned inputs() const { return flags&pika::Pairwise ? width : width*2; }
    unsigned expanded(unsigned size) const { return flags&pika::Dual ? 2*size : size; }
    unsigned outputs() const { return expanded(modern ? hidden+second : (second?second:hidden)); }
    unsigned view_size() const { return width+psqt+(modern?pika::slots(flags):0); }

    // Retain sorted IDs after each view's sums, exactly representable in FP32.
    // Recompute relations on the child, touching weights only for changed IDs.
    template<class P>
    void transform(const P& p,std::span<float> acc,bool reset) const {
        auto rows=pika::encode(p,flags,heads);
        for (int b=0;b<2;++b) {
            auto& row=rows[b^p.state().black];
            float* sum=acc.data()+b*view_size();
            float* old=sum+width+psqt;
            if (reset) {
                std::copy_n(weights.data()+bias,width,sum);
                std::fill_n(sum+width,psqt,0.f);
                std::fill_n(old,pika::slots(flags),-1.f);
            }
            auto change=[&](int id,float sign) {
                add(sum,id,sign);
                const auto* w=weights.data()+bias+width+size_t(id)*psqt;
                for (unsigned h=0;h<psqt;++h) sum[width+h]+=sign*w[h];
            };
            unsigned end=pika::slots(flags)-1;
            for (unsigned start : {0u,32u}) {
                unsigned i=start,j=start,limit=start?end:32;
                while (true) {
                    int a=i<limit ? int(old[i]) : -1;
                    int c=j<limit ? row[j] : -1;
                    if (a<0 && c<0) break;
                    if (a==c) { ++i; ++j; }
                    else if (c<0 || (a>=0 && a<c)) { change(a,-1); ++i; }
                    else { change(c,1); ++j; }
                }
            }
            std::copy_n(row.begin(),end+1,old);
        }
    }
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
        scale=xq?600.f:400.f;
        char magic[8];
        // v2 appends the optional second hidden width just before the CRC.
        std::array<uint32_t,15> h{};
        if (!file.read(magic,8) || std::memcmp(magic,"CA-NNUE\0",8) ||
            !file.read(reinterpret_cast<char*>(h.data()),12*sizeof(uint32_t)))
            throw ModelError("missing or invalid CA-NNUE header");
        const bool legacy=h[0]==1;
        modern=h[0]==3;
        const unsigned crc=legacy?11:modern?14:12;
        if ((!legacy && !modern && h[0]!=2) ||
            !file.read(reinterpret_cast<char*>(&h[12]),(crc-11)*sizeof(uint32_t)))
            throw ModelError("unsupported or truncated CA-NNUE header");
        width=h[5];
        hidden=h[6];
        second=legacy?0:h[11];
        if (modern) {
            heads=h[12];
            flags=h[13];
            if (!heads || heads>16 || flags>pika::All ||
                ((flags&pika::Pairwise) && width%2) || ((flags&pika::Skip) && hidden<2))
                throw ModelError("invalid CA-NNUE v3 options");
            psqt=flags&pika::Psqt ? heads : 0;
        }
        const unsigned count=modern ? pika::features(xq,flags) : (xq ? 11340 : 12288);
        if (h[1]!=0x01020304 || h[2]!=(xq?2u:1u) || h[3]!=(modern?2:Encoding) ||
            h[4]!=count || h[7]!=1 || h[8]!=1 || h[9]!=100 ||
            (legacy && (width!=256 || hidden!=32)) ||
            !width || !hidden)
            throw ModelError("model variant, format, dimensions or feature version mismatch");
        // Validate dimensions against the 32-bit byte count before allocating.
        // Bound each factor before multiplying so a malformed header cannot wrap.
        const size_t n=h[10]/sizeof(float);
        if (h[10]%sizeof(float) || width>n/count || hidden>n || second>n)
            throw ModelError("invalid CA-NNUE dimensions");
        bias=size_t(count)*width;
        matrices=bias+width+count*psqt;
        head_size=(size_t(inputs())+1)*hidden+(size_t(expanded(hidden))+1)*second+outputs()+1;
        if (matrices>n || head_size>(n-matrices)/heads || matrices+heads*head_size!=n ||
            std::filesystem::file_size(utf8_path(path))!=size_t(file.tellg())+h[10])
            throw ModelError("CA-NNUE payload length mismatch");
        weights.resize(n);
        if (!file.read(reinterpret_cast<char*>(weights.data()),h[10]) || file.peek()!=EOF ||
            crc32(weights.data(),h[10],crc32(h.data(),crc*sizeof(uint32_t)))!=h[crc])
            throw ModelError("CA-NNUE size or checksum mismatch");
        for (float v:weights) if (!std::isfinite(v) || std::abs(v)>20000)
            throw ModelError("invalid CA-NNUE weight");
        stacks.resize(heads);
        for (unsigned i=0;i<heads;++i) {
            const auto* matrix=weights.data()+matrices+i*head_size;
            stacks[i].first.pack(matrix,inputs(),hidden);
            if (second) stacks[i].second.pack(matrix+(inputs()+1)*hidden,expanded(hidden),second);
        }
        identity=std::string(xq?"xiangqi":"chess")+"-v"+std::to_string(h[0])+"-"+std::to_string(h[crc]);
    }
    unsigned stride() const { return 2*view_size(); }
    bool is_pika() const { return modern; }
    unsigned options() const { return flags; }
    unsigned head_count() const { return heads; }
    std::array<unsigned,3> dimensions() const { return {width,hidden,second}; }
    const std::string& id() const { return identity; }

    template<class P>
    std::vector<float> full(const P& p) const {
        std::vector<float> acc(stride());
        if (modern) transform(p,acc,true);
        else for (int b=0;b<2;++b) refresh(p,b,acc.data()+b*width);
        return acc;
    }

    // Child board already holds the final squares. The undo record supplies
    // removed pieces and the old king buckets, including all special moves.
    template<class P,class Undo>
    void update(std::span<float> acc,const P& p,const Undo& undo) const {
        if (modern) return transform(p,acc,false);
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

    // INT8 affects the hidden projections only. Both paths use identical
    // routing, clipped products, skip connection and final projection.
    template<bool Fast>
    float evaluate(std::span<const float> acc,bool black,std::array<float,3>* parts=nullptr) const {
        // Reuse scratch storage on each search thread, sized to this network.
        thread_local std::vector<float> input,hidden_out;
        input.resize(inputs());
        hidden_out.resize(expanded(hidden)+expanded(second));
        unsigned half=inputs()/2;
        for (unsigned side=0;side<2;++side) {
            auto sum=acc.data()+(side^black)*view_size();
            for (unsigned i=0;i<half;++i) {
                float x=std::clamp(sum[i],0.f,1.f);
                if (flags&pika::Pairwise) x*=std::clamp(sum[i+half],0.f,1.f);
                input[side*half+i]=x;
            }
        }
        unsigned head=modern ? unsigned(acc[(black+1)*view_size()-1]) : 0;
        const float* matrix=weights.data()+matrices+head*head_size;
        auto layer=[&](const float* in,float* out,const Dense8& dense,bool skip) {
            unsigned cols=dense.cols,rows=dense.rows;
            const float* offsets=matrix+cols*rows;
            if constexpr (Fast) {
                thread_local std::vector<uint8_t> bytes;
                bytes.resize(dense.pitch);
                activate8(in,bytes.data(),cols);
                std::fill(bytes.data()+cols,bytes.data()+dense.pitch,0);
                // SIMD reductions use signed 32-bit lanes. Very wide layers need 64 bits.
                if (cols>INT32_MAX/(255*127)) Dense8::scalar(dense,bytes.data(),out);
                else kernel(dense,bytes.data(),out);
            } else {
                for (unsigned j=0;j<rows;++j) {
                    float value=offsets[j];
                    for (unsigned i=0;i<cols;++i) value+=in[i]*matrix[j*cols+i];
                    out[j]=value;
                }
            }
            matrix=offsets+rows;
            float difference=skip ? out[rows-2]-out[rows-1] : 0;
            for (unsigned j=0;j<rows;++j) {
                out[j]=std::clamp(out[j],0.f,1.f);
                if (flags&pika::Dual) out[rows+j]=out[j]*out[j];
            }
            return difference;
        };
        auto* first=hidden_out.data();
        float shortcut=layer(input.data(),first,stacks[head].first,flags&pika::Skip);
        auto* next=first+expanded(hidden);
        if (second) layer(first,next,stacks[head].second,false);
        const auto* last=modern || !second ? first : next;
        float result=matrix[outputs()];
        for (unsigned j=0;j<outputs();++j) result+=matrix[j]*last[j];
        float positional=psqt ? 0.5f*(acc[black*view_size()+width+head]-
                                       acc[(!black)*view_size()+width+head]) : 0.f;
        if (parts) *parts={result,shortcut*scale,positional*scale};
        return result+(shortcut+positional)*scale;
    }
    float fast_score(std::span<const float> acc,bool black) const { return evaluate<true>(acc,black); }
    float score(std::span<const float> acc,bool black) const { return evaluate<false>(acc,black); }
};
using Model=std::shared_ptr<const Network>;
} // namespace ca::nnue
