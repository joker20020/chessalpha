#include "core/position.hpp"
#include "stones/board.hpp"
#include "search/alpha_beta.hpp"
#include <iostream>
#include <random>

#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + ": " #expr); } while (0)

template<class Pos>
void perft(const std::array<std::uint64_t,5>& counts) {
    Pos p, start;
    for (int d=0; d<=4; ++d) {
        auto nodes=p.perft(d);
        std::cout << Pos::variant << " depth " << d << " = " << nodes << std::endl;
        REQUIRE(nodes==counts[d]);
        REQUIRE(p==start);
    }
}

template<class Pos>
void roundtrip() {
    std::mt19937 rng(9173);
    int count=0;
    for (int trial=0; trial<32; ++trial) {
        Pos p;
        std::vector<Pos> snapshots;
        for (int i=0; i<128; ++i) {
            auto moves=p.legal();
            if (p.adjudicate(moves).over()) break;
            snapshots.push_back(p);
            p.make(moves[rng()%moves.size()]);
            REQUIRE(p.state().key==p.recompute());
            Pos parsed(p.fen());
            REQUIRE(parsed.state()==p.state());
            REQUIRE(parsed.legal()==p.legal());
            ++count;
        }
        while (!snapshots.empty()) {
            p.unmake();
            auto& prev=snapshots.back();
            REQUIRE(prev==p);
            REQUIRE(p.state().key==p.recompute());
            REQUIRE(prev.legal()==p.legal());
            REQUIRE(prev.adjudicate(prev.legal()).reason==p.adjudicate(p.legal()).reason);
            snapshots.pop_back();
        }
        REQUIRE(p==Pos{});
    }
    std::cout << Pos::variant << " verified " << count << " random moves + undos\n";
}

// Independent exhaustive reference: no windows, sorting, cache or leaf extensions.
template<class Pos>
int exhaustive(Pos& p,int depth,int ply) {
    auto moves=p.legal();
    auto result=p.adjudicate(moves);
    if (result.over()) return ca::terminal_score(result,p.state().black,ply);
    if (!depth) return ca::evaluate(p);
    int best=-ca::INF;
    for (auto m:moves) {
        p.make(m);
        best=std::max(best,-exhaustive(p,depth-1,ply+1));
        p.unmake();
    }
    return best;
}

template<class Pos>
void compare_search(Pos p) {
    ca::Budget budget;
    budget.opt.quiescence=false;
    budget.opt.lmr=false;
    ca::Searcher engine(budget);
    ca::Line pv;
    const auto before=p;
    int exact=exhaustive(p,3,0);
    REQUIRE(engine.negamax(p,3,0,exact-2,exact-1,pv)>=exact-1);
    REQUIRE(engine.negamax(p,3,0,exact+1,exact+2,pv)<=exact+1);
    REQUIRE(engine.negamax(p,3,0,-ca::INF,ca::INF,pv)==exact);
    REQUIRE(p==before);
    REQUIRE(!pv.empty());
    for (auto m:pv) p.play(Pos::text(m));
}

void quantized_layers() {
    using ca::nnue::Dense8;
    std::mt19937 rng(53);
    for (unsigned width:{1u,31u,32u,73u,512u,2048u}) {
        constexpr unsigned rows=9;
        std::vector<float> w((width+1)*rows);
        for (auto& v:w) v=float(int(rng()%255)-127);
        std::fill_n(w.begin(),width,127.f);
        std::fill_n(w.begin()+width,width,-127.f);
        std::fill_n(w.begin()+2*width,width,0.f);
        Dense8 layer;
        layer.pack(w.data(),width,rows);
        std::vector<uint8_t> input(layer.pitch,255);
        std::array<float,rows> expected,actual;
        for (int i=0;i<8;++i) {
            Dense8::scalar(layer,input.data(),expected.data());
            Dense8::select()(layer,input.data(),actual.data());
            REQUIRE(actual==expected);
#ifdef CA_AVX2_DISPATCH
            if (__builtin_cpu_supports("avx2")) {
                Dense8::avx2(layer,input.data(),actual.data());
                REQUIRE(actual==expected);
            }
#endif
            for (auto& v:input) v=uint8_t(rng());
        }
    }
}

void stone_roundtrip(bool go) {
    using ca::stones::Board;
    std::mt19937 rng(7812);
    int n=go?361:225;
    Board b(go,std::string(n,'.'),0,0);
    // Check incremental chain membership and liberties against a fresh
    // flood fill. Compare liberties via contents, never via chain indices.
    auto verify=[&] {
        std::string layout(n,'.');
        for (int i=0;i<n;++i) if (b.at(i)>=0) layout[i]=b.at(i)?'x':'X';
        Board rebuilt(go,layout,b.pos().turn,b.pos().passes);
        REQUIRE(rebuilt.outcome==b.outcome);
        if (!go) return;
        REQUIRE(rebuilt.pos().key==b.pos().key);
        for (int i=0;i<n;++i) if (b.at(i)>=0) {
            auto& expected=rebuilt.chains[rebuilt.group[i]];
            auto& actual=b.chains[b.group[i]];
            REQUIRE(expected.stones==actual.stones && expected.libs==actual.libs);
            REQUIRE(expected.key==actual.key);
        }
    };
    for (int trial=0;trial<4;++trial) {
        std::vector<std::vector<int>> legal;
        for (int ply=0;ply<410 && !b.outcome;++ply) {
            legal.push_back(b.actions());
            auto& moves=legal.back();
            REQUIRE(!moves.empty());
            b.play(moves[rng()%moves.size()]);
            verify();
        }
        while (!legal.empty()) {
            b.undo();
            REQUIRE(b.actions()==legal.back());
            verify();
            legal.pop_back();
        }
        REQUIRE(b.changes.empty());
        REQUIRE(b.seen.size()==size_t(go));
    }
    if (go) {
        // Simulate a Zobrist collision. A different board is still legal.
        b.seen.emplace(b.geo.keys[0],0);
        ca::stones::Board::Placement m;
        REQUIRE(b.legal(0,m));
    }
}

int main() try {
    stone_roundtrip(true);
    stone_roundtrip(false);
    quantized_layers();
    perft<ca::Chess>({1,20,400,8902,197281});
    perft<ca::Xiangqi>({1,44,1920,79666,3290240});
    roundtrip<ca::Chess>();
    roundtrip<ca::Xiangqi>();
    // En passant is part of repetition identity only when legally playable.
    ca::Chess pinned("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 2");
    ca::Chess plain("k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 2");
    REQUIRE(pinned.state().key==plain.state().key);
    ca::Chess ep("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 2");
    ca::Chess no_ep("k7/8/8/3pP3/8/8/8/4K3 w - - 0 2");
    REQUIRE(ep.state().key!=no_ep.state().key);
    ca::Chess tactical("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
    REQUIRE(tactical.perft(4)==43238);
    compare_search(ca::Chess{});
    compare_search(ca::Xiangqi{});
    compare_search(tactical);
    REQUIRE(ca::mate_offset(ca::mate_offset(31995,3),-1)==31997);
    REQUIRE(ca::mate_offset(ca::mate_offset(-31995,3),-1)==-31997);
    std::cout << "Native rules OK\n";
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
