#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ca::nnue::pika {
// CA-NNUE v3. The last slot of each view selects the output stack, and
// never enters the feature transformer. Each piece attacks at most 8 occupants.
enum Flag : unsigned {
    Material=1, Threats=2, Pairwise=4, Dual=8, Skip=16, Psqt=32, Qat=64, All=127
};
constexpr unsigned slots(unsigned flags) { return (flags&Threats ? 288 : 32)+1; }
constexpr unsigned pieces(bool xq,unsigned flags) {
    return (xq ? 846*6 : 736*8)*(flags&Material ? 4 : 1);
}
constexpr unsigned features(bool xq,unsigned flags) {
    return pieces(xq,flags)+(flags&Threats ? (xq ? 66562 : 86808) : 0);
}
using Row=std::array<int32_t,289>;
using Rows=std::array<Row,2>;

struct Mask {
    uint64_t bits[2]{};
    void set(int sq) { bits[sq/64]|=uint64_t(1)<<(sq%64); }
    int count(const Mask& other) const {
        return std::popcount(bits[0]&other.bits[0])+std::popcount(bits[1]&other.bits[1]);
    }
};

// Assign contiguous IDs only to geometrically possible piece-square and
// (attacker, source, target, occupant) tuples. Include friendly defenders.
template<class P>
struct Tables {
    static constexpr int W=P::W,H=P::H,S=P::S;
    static constexpr bool X=W==9;
    static constexpr std::string_view names=X ? "KABNRCPkabnrcp" : "KQRBNPkqrbnp";
    static constexpr int N=names.size()/2;
    struct Edge { int to; Mask blockers; };
    struct Square {
        int piece=-1,ordinal=-1;
        std::array<int,S> base{};
        std::vector<Edge> edges;
    };
    std::array<std::array<Square,S>,2*N> squares;
    std::array<int,128> code{};
    static bool possible(char kind,int y,int x) {
        if (!X) return kind!='P' || (y>0 && y<7);
        if (kind=='A' || kind=='K') return y<3 && x>=3 && x<=5;
        return kind!='B' || y<5;
    }
    Tables() {
        std::array<int,S> types{};
        int n=0;
        for (int k=0;k<2*N;++k) {
            code[names[k]]=k;
            for (int s=0;s<S;++s) {
                if (!possible(names[k%N],k<N?s/W:H-1-s/W,s%W)) continue;
                squares[k][s].piece=n++;
                squares[k][s].ordinal=types[s]++;
            }
        }
        if (n!=(X?846:736)) throw std::logic_error("invalid piece table");
        n=0;
        for (int k=0;k<2*N;++k) for (int s=0;s<S;++s) {
            auto& source=squares[k][s];
            if (source.piece<0) continue;
            char kind=names[k%N];
            int x=s%W,y=s/W,forward=k<N?1:-1;
            for (int t=0;t<S;++t) {
                if (s==t) continue;
                int dx=t%W-x,dy=t/W-y,a=std::abs(dx),b=std::abs(dy);
                Edge edge{t,{}};
                if (kind=='N') {
                    if (a*b!=2) continue;
                    if (X) edge.blockers.set(s+dx/2+W*(dy/2));
                } else if (kind=='P') {
                    bool across=k<N ? y>=5 : y<=4;
                    if (X ? !((a==0 && dy==forward) || (across && a==1 && !dy))
                          : !(a==1 && dy==forward)) continue;
                } else if (kind=='K' || kind=='A') {
                    if (X ? squares[k][t].piece<0 || (kind=='K' ? a+b!=1 : a*b!=1)
                          : std::max(a,b)!=1) continue;
                } else if (X && kind=='B') {
                    if (a!=2 || b!=2 || squares[k][t].piece<0) continue;
                    edge.blockers.set((s+t)/2);
                } else {
                    bool line=!a || !b;
                    if (kind=='Q' ? !line && a!=b : kind=='B' ? a!=b : !line) continue;
                    if (kind=='C' && a+b<2) continue;
                    int step=(dx>0)-(dx<0)+W*((dy>0)-(dy<0));
                    for (int u=s+step;u!=t;u+=step) edge.blockers.set(u);
                }
                source.edges.push_back(edge);
                source.base[t]=n;
                n+=types[t];
            }
        }
        if (n!=(X?66562:86808)) throw std::logic_error("invalid threat table");
    }
};

struct MaterialCount {
    int major=0,minor=0;
    int group() const { return 2*(major>0)+(minor>0); }
    int phase() const { return std::min(3,major+minor/2); }
};

// Ordered by total remaining force, then by the side to move's share.
// Smaller stack counts merge adjacent classes, preserving the endgame split.
constexpr int stacks[4][4]={{0,1,3,6},{2,4,7,10},{5,8,11,13},{9,12,14,15}};

template<class P>
Rows encode(const P& p,unsigned flags,unsigned heads) {
    using T=Tables<P>;
    static const T table;
    constexpr int W=T::W,H=T::H,N=T::N;
    Rows rows{};
    std::array<int,32> occupied;
    std::array<int,P::S> codes{};
    MaterialCount force[2];
    Mask mask;
    int count=0;
    for (int s=0;s<P::S;++s) if (char pc=p.piece(s)) {
        if (count==32) throw std::invalid_argument("NNUE supports up to 32 pieces");
        occupied[count++]=s;
        mask.set(s);
        int k=codes[s]=table.code[pc];
        char kind=T::names[k%N];
        auto& m=force[k>=N];
        m.major+=kind=='R' || kind=='Q';
        m.minor+=kind=='N' || kind==(T::X?'C':'B');
    }
    const int end=int(slots(flags))-1;
    for (int b=0;b<2;++b) {
        auto& row=rows[b^p.state().black];
        int x=p.state().king[b]%W;
        // A centred king uses the opposing king to break a file tie.
        bool mirror=x>=(W+1)/2 || (T::X && x==4 && p.state().king[!b]%W>4);
        if (T::X && x==4 && p.state().king[!b]%W==4) {
            // With both generals on the centre file, orient the first
            // asymmetric pair from the perspective's home rank.
            for (int i=0;i<H*(W/2);++i) {
                int y=i/(W/2),file=i%(W/2),rank=b?H-1-y:y;
                auto relative=[&](int sq) {
                    return p.piece(sq) ? 1+(codes[sq]+b*N)%(2*N) : 0;
                };
                int left=relative(rank*W+file),right=relative(rank*W+W-1-file);
                if (left!=right) { mirror=left<right; break; }
            }
        }
        auto orient=[=](int s) {
            return W*(b?H-1-s/W:s/W)+(mirror?W-1-s%W:s%W);
        };
        int king=orient(p.state().king[b]);
        int group=T::X ? 2*(king/W)+king%W-3 : 2*(king/W/2)+king%W/2;
        if (flags&Material) group=group*4+force[b].group();
        int used=0;
        for (int i=0;i<count;++i) {
            int s=occupied[i],k=codes[s];
            const auto& source=table.squares[b?(k+N)%(2*N):k][orient(s)];
            row[used++]=group*(T::X?846:736)+source.piece;
        }
        std::fill(row.begin()+used,row.begin()+32,-1);
        std::sort(row.begin(),row.begin()+used);
        used=32;
        if (flags&Threats) {
            for (int i=0;i<count;++i) {
                int s=occupied[i],k=codes[s];
                const auto& source=table.squares[b?(k+N)%(2*N):k][orient(s)];
                for (const auto& edge:table.squares[k][s].edges) {
                    int t=edge.to;
                    if (!p.piece(t) || edge.blockers.count(mask)!=(T::names[k%N]=='C')) continue;
                    int target=codes[t],sq=orient(t);
                    int ordinal=table.squares[b?(target+N)%(2*N):target][sq].ordinal;
                    row[used++]=pieces(T::X,flags)+source.base[sq]+ordinal;
                }
            }
            std::sort(row.begin()+32,row.begin()+used);
            std::fill(row.begin()+used,row.begin()+end,-1);
        }
        row[end]=stacks[force[b].phase()][force[!b].phase()]*heads/16;
    }
    return rows;
}
} // namespace ca::nnue::pika
