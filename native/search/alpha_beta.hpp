#pragma once
#include "../core/position.hpp"
#include <atomic>
#include <chrono>

namespace ca {
using Clock = std::chrono::steady_clock;
constexpr int INF=33000, MATE=32000, MAX_PLY=256;

struct Options {
    int depth=4, threads=1, time_ms=0;
    uint64_t max_nodes=0;
    int tt_entries=65536, q_depth=8, lmr_depth=3, lmr_after=3, lmr_reduction=1;
    bool nnue_int8=false;
    bool tt=true, ordering=true, pvs=true, lmr=true, quiescence=true;
};

struct Interrupted {};
struct Budget {
    Options opt;
    Clock::time_point start=Clock::now();
    std::atomic<bool> cancelled{false}, stopped{false};
    std::atomic<uint64_t> nodes{0}, quiet_nodes{0}, hits{0}, reductions{0};

    // Tactical probes have a per-call budget and share one hard phase cap.
    Budget* parent=nullptr;
    uint64_t phase_limit=0;
    Clock::time_point deadline=Clock::time_point::max();
    const std::atomic<bool>* abort=nullptr;

    int elapsed() const {
        return int(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now()-start).count());
    }
    void visit(bool quiet) {
        if (cancelled || stopped || (opt.time_ms && elapsed()>=opt.time_ms)) throw Interrupted{};
        if (parent) {
            if (parent->cancelled || (abort && *abort) || Clock::now()>=deadline ||
                (opt.max_nodes && nodes>=opt.max_nodes)) throw Interrupted{};
            auto used=parent->nodes.load();
            do {
                if (used>=phase_limit) throw Interrupted{};
            } while (!parent->nodes.compare_exchange_weak(used,used+1));
            if (quiet) ++parent->quiet_nodes;
        }
        if (opt.max_nodes) {
            auto n=nodes.load();
            do {
                if (n>=opt.max_nodes) throw Interrupted{};
            } while (!nodes.compare_exchange_weak(n,n+1));
        } else ++nodes;
        if (quiet) ++quiet_nodes;
    }
};

inline int material(char pc, bool xq) {
    switch (type(pc)) {
        case 'P': return 100;
        case 'N': return xq ? 425 : 320;
        case 'B': return xq ? 210 : 330;
        case 'R': return xq ? 900 : 500;
        case 'C': return 450;
        case 'A': return 210;
        case 'Q': return 900;
        default: return 0;
    }
}

template<bool X>
int evaluate(const Position<X>& p,bool fast=false) {
    if (p.has_network()) return int(std::round(std::clamp(fast?p.quantized_score():p.neural_score(),-20000.f,20000.f)));
    using Pos=Position<X>;
    int value=0;
    for (int i=0; i<Pos::S; ++i) {
        char pc=p.piece(i);
        if (!pc) continue;
        int y=dark(pc) ? Pos::H-1-i/Pos::W : i/Pos::W;
        int center=Pos::W-1-std::abs(2*(i%Pos::W)-Pos::W+1);
        int v=material(pc,X);
        switch (type(pc)) {
            case 'P': v+=y*7+center*2+(X && y>=5 ? 65 : 0); break;
            case 'N': v+=center*4-std::abs(2*y-Pos::H+1)*3; break;
            case 'B': if (!X) v+=center*2; break;
            case 'C': v+=center; break;
            case 'K': if (!X && (i%8==6 || i%8==2) && !y) v+=25; break;
        }
        value+=dark(pc)==p.state().black ? v : -v;
    }
    return std::clamp(value,-20000,20000);
}

inline int terminal_score(const Result& r,bool black,int ply) {
    if (r.score=="1/2-1/2") return 0;
    return (r.score=="0-1")==black ? MATE-ply : ply-MATE;
}
inline int mate_offset(int score,int ply) {
    return score>MATE-MAX_PLY ? score+ply : score<-MATE+MAX_PLY ? score-ply : score;
}
enum Bound { EXACT, LOWER, UPPER };
struct Entry {
    Key key=0, context=0;
    Move move{};
    int depth=0, score=0;
    Bound bound=EXACT;
};
using Line=std::vector<Move>;
struct Searcher {
    Budget& budget;
    std::vector<Entry> table;
    Move reply_hint{}; // Optional ordering hint for the first reply only.
    Move killers[MAX_PLY][2]{};
    int history[2][90][90]{};

    explicit Searcher(Budget& b): budget(b), table(b.opt.tt ? b.opt.tt_entries : 0) {}

    template<class Pos>
    int negamax(Pos& p,int depth,int ply,int alpha,int beta,Line& pv) {
        pv.clear();
        const auto& o=budget.opt;
        bool q=depth<=0;
        budget.visit(q && o.quiescence);
        if (ply>=MAX_PLY) throw Interrupted{};
        auto moves=p.legal();
        auto outcome=p.adjudicate(moves);
        const auto& s=p.state();
        if (outcome.over()) return terminal_score(outcome,s.black,ply);
        int best=-INF, original=alpha;
        if (q && !o.quiescence) return evaluate(p,o.nnue_int8);
        if (q && !s.check) {
            best=evaluate(p,o.nnue_int8);
            if (best>=beta || depth<=-o.q_depth) return best;
            alpha=std::max(alpha,best);
            std::erase_if(moves,[&](Move m){return !m.promotion && !m.en_passant && !p.piece(m.to);});
        }
        Entry* slot=nullptr;
        Move tt_move{}, best_move{};
        Key context=0;
        if (!q && o.tt) {
            slot=&table[s.key%table.size()];
            context=p.context_key();
            if (slot->depth && slot->key==s.key) {
                tt_move=slot->move;
                ++budget.hits;
                if (slot->context==context && slot->depth==depth && beta-alpha==1) {
                    int score=mate_offset(slot->score,-ply);
                    if (slot->bound==EXACT || (slot->bound==LOWER && score>=beta)
                        || (slot->bound==UPPER && score<=alpha)) return score;
                }
            }
        }
        auto& k=killers[ply];
        auto rank=[&](Move m) {
            if (ply==1 && m==reply_hint) return 1100000;
            if (m==tt_move) return 1000000;
            if (m.promotion || m.en_passant || p.piece(m.to))
                return 100000+16*(material(p.piece(m.to),Pos::W==9)+material(m.promotion,false)
                        +100*m.en_passant)-material(p.piece(m.from),Pos::W==9);
            return m==k[0] ? 90000 : m==k[1] ? 80000 : history[s.black][m.from][m.to];
        };
        if (o.ordering) std::stable_sort(moves.begin(),moves.end(),
            [&](Move a,Move b){return rank(a)>rank(b);});
        int index=0;
        Line child;
        for (auto m:moves) {
            bool quiet=!p.piece(m.to) && !m.en_passant && !m.promotion && !m.castle;
            bool reduce=o.lmr && depth>=o.lmr_depth && beta-alpha==1 && index>=o.lmr_after && quiet &&
                        !s.check && m!=tt_move && m!=k[0] && m!=k[1];
            p.make(m);
            auto descend=[&](int d,int hi){return -negamax(p,d,ply+1,-hi,-alpha,child);};
            int score=alpha+1;
            if (reduce && !s.check) {
                ++budget.reductions;
                score=descend(std::max(0,depth-1-o.lmr_reduction),alpha+1);
            }
            if (score>alpha) {
                if (o.pvs && !q && index && beta-alpha>1) {
                    score=descend(depth-1,alpha+1);
                    if (score>alpha && score<beta) score=descend(depth-1,beta);
                } else score=descend(depth-1,beta);
            }
            p.unmake();
            if (score>best) {
                best=score;
                best_move=m;
                pv.assign(1,m);
                pv.insert(pv.end(),child.begin(),child.end());
            }
            alpha=std::max(alpha,best);
            if (alpha>=beta) {
                if (!q && quiet && o.ordering) {
                    if (k[0]!=m) { k[1]=k[0]; k[0]=m; }
                    int& h=history[s.black][m.from][m.to];
                    h=std::min(70000,h+depth*depth);
                }
                break;
            }
            ++index;
        }
        if (slot && slot->depth<=depth)
            *slot={s.key,context,best_move,depth,mate_offset(best,ply),
                   best<=original ? UPPER : best>=beta ? LOWER : EXACT};
        return best;
    }
};
} // namespace ca
