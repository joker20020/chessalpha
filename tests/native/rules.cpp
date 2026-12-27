#include "core/position.hpp"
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

int main() try {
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
    std::cout << "Native rules OK\n";
} catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
}
