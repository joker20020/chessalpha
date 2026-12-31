#pragma once
#include "../core/position.hpp"
#include <cmath>

namespace ca::pv {
using Input=std::vector<float>;
struct Prediction {
    std::vector<float> logits;
    float value=0,draw=-1; // Legacy scalar networks have no draw prediction.
    float moves_left=-1; // In plies, from the input position.
    // RCAS v1. Twenty factors per square plus one readiness scalar.
    // Kept separate from policy logits so old models retain their ABI.
    std::vector<float> rcas{};
    // Optional action-major triples, from the current mover's perspective.
    std::vector<float> action_wdl{};
    float regret=-1,rank=0;
    bool ranked=false;
    static std::array<double,3> probabilities(double value,double draw) {
        double d=std::clamp(draw,0.,1.),v=std::clamp(value,d-1,1-d);
        return {(1-d+v)/2,d,(1-d-v)/2};
    }
    std::array<double,3> wdl() const { return probabilities(value,draw); }
};

template<class P>
int orient(int square,bool black) {
    return black ? (P::H-1-square/P::W)*P::W+square%P::W : square;
}
template<class P>
int action(Move m,bool black) {
    int from=orient<P>(m.from,black), to=orient<P>(m.to,black);
    if constexpr(P::W==8) if (m.promotion) {
        int a=from%8,b=to%8;
        int pair=3*a-1+(b-std::max(0,a-1));
        if (!a) pair=b;
        return 4096+4*pair+int(std::string_view("QRBN").find(type(m.promotion)));
    }
    return from*P::S+to;
}
template<class P>
Move decode(int id,bool black,const std::vector<Move>& legal) {
    // Recover move flags (castle / ep) from the legal list, never from the client.
    for (Move m:legal) if (action<P>(m,black)==id) return m;
    throw std::invalid_argument("illegal action");
}
template<class P>
Input planes(const P& p) {
    constexpr bool xq=P::W==9;
    constexpr std::string_view kinds=xq?"KABNRCP":"KQRBNP";
    constexpr int stride=2*kinds.size()+1,S=P::S;
    Input input((xq?66:60)*S);
    auto fill=[&](int i,float x){ std::fill_n(input.begin()+i*S,S,x); };
    const auto& s=p.state();
    auto& history=p.past();
    std::array<char,S> pieces;
    for (int i=0;i<S;++i) pieces[i]=p.piece(i);
    for (int frame=0;frame<4;++frame) {
        int offset=frame*stride;
        for (int i=0;i<S;++i) if (char pc=pieces[i]) {
            int c=int(kinds.find(type(pc)))+(dark(pc)!=s.black?kinds.size():0);
            input[(offset+c)*S+orient<P>(i,s.black)]=1;
        }
        fill(offset+stride-1,1);
        if (frame==3 || size_t(frame)>=history.size()) break;
        const auto& u=history[history.size()-1-frame];
        auto m=u.move;
        pieces[m.from]=u.piece;
        pieces[m.to]=0;
        pieces[m.en_passant?m.from/P::W*P::W+m.to%P::W:m.to]=u.captured;
        if (m.castle) {
            int mid=(m.from+m.to)/2;
            pieces[m.to>m.from?m.from+3:m.from-4]=pieces[mid];
            pieces[mid]=0;
        }
    }
    int count=1;
    // A streak requires two successive checks by the same player.
    bool checking[2]{true,true}, check=s.check;
    int seen[2]{};
    for (auto it=history.rbegin();it!=history.rend();++it) {
        if (it->before.key==s.key) ++count;
        int b=it->before.black;
        if (seen[b]<2) { checking[b]&=check; ++seen[b]; }
        check=it->before.check;
    }
    int base=stride*4;
    if constexpr(!xq) {
        for (int j=0;j<4;++j) fill(base++,bool(s.rights&(1<<(j^(s.black?2:0)))));
        if (s.ep>=0) input[base*S+orient<P>(s.ep,s.black)]=1;
        ++base;
    }
    fill(base++,std::min(1.f,float(s.half)/(xq?120:100)));
    fill(base++,std::min(1.f,count/3.f));
    fill(base++,s.black);
    if constexpr(xq) {
        fill(base++,s.check);
        fill(base++,seen[s.black]==2 && checking[s.black]);
        fill(base++,seen[!s.black]==2 && checking[!s.black]);
    }
    return input;
}
inline std::vector<double> softmax(const std::vector<float>& logits,const std::vector<int>& ids) {
    if (ids.empty()) throw std::invalid_argument("empty policy mask");
    double high=-INFINITY;
    for (int id:ids) high=std::max(high,double(logits.at(id)));
    double sum=0;
    std::vector<double> prob;
    for (int id:ids) { prob.push_back(std::exp(logits[id]-high)); sum+=prob.back(); }
    for (auto& v:prob) v/=sum;
    return prob;
}
} // namespace ca::pv
