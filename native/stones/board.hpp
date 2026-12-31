#pragma once
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ca::stones {
constexpr int Max = 19*19;
using Bits = std::bitset<Max>;
using Colors = std::array<Bits,2>;

struct Geometry {
    int size, cells;
    std::array<std::vector<int>,Max> neighbors;
    std::array<uint64_t,Max*2> keys{};
    explicit Geometry(int n):size(n),cells(n*n) {
        uint64_t seed=0x64b1d99a3b281b1fULL;
        for (auto& key:keys) {
            uint64_t z=(seed+=0x9e3779b97f4a7c15ULL);
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
            z=(z^(z>>27))*0x94d049bb133111ebULL;
            key=z^(z>>31);
        }
        for (int i=0;i<cells;++i) {
            auto& adj=neighbors[i];
            if (i%n) adj.push_back(i-1);
            if (i%n<n-1) adj.push_back(i+1);
            if (i>=n) adj.push_back(i-n);
            if (i+n<cells) adj.push_back(i+n);
        }
    }
    static const Geometry& get(bool go) {
        static const Geometry large(19),small(15);
        return go?large:small;
    }
};
struct Chain {
    Bits stones,libs;
    uint64_t key=0;
};
struct Position {
    Colors stones;
    uint64_t key=0;
    int turn=0,passes=0,last=-1;
    size_t checkpoint=0;
    int color(int i) const {return stones[0][i]?0:stones[1][i]?1:-1;}
};
struct Score {
    Bits alive,dead;
    double black=0,white=7.5;
};
struct Board {
    const Geometry& geo;
    const bool go;
    const int cells;
    std::vector<Position> history;
    size_t base=1;
    std::unordered_multimap<uint64_t,size_t> seen;
    std::array<Chain,Max> chains{};
    std::array<int,Max> group{};
    std::vector<std::pair<int,Chain>> changes;
    int outcome=0; // 1 first seat, -1 second seat, 2 draw
    Score final_score;
    const Position& pos() const {return history.back();}
    int at(int i) const {return pos().color(i);}
    std::string text(int i) const {
        if (i==cells) return "pass";
        int n=geo.size;
        return char('a'+i%n)+std::to_string(n-i/n);
    }
    Board(bool large,const std::string& layout,int turn,int passes):
        geo(Geometry::get(large)),go(large),cells(geo.cells) {
        if (int(layout.size())!=cells || (turn!=0 && turn!=1) || passes<0 || passes>(go?2:0))
            throw std::invalid_argument("invalid stone board");
        auto& p=history.emplace_back();
        p.turn=turn;
        p.passes=passes;
        for (int i=0;i<cells;++i) {
            if (layout[i]=='.') continue;
            if (layout[i]!='X' && layout[i]!='x') throw std::invalid_argument("invalid stone");
            int c=layout[i]=='x';
            p.stones[c].set(i);
            p.key^=geo.keys[2*i+c];
        }
        if (!go) {
            for (int i=0;i<cells;++i) if (at(i)>=0 && five(i,at(i))) {
                int win=at(i)?-1:1;
                if (outcome && outcome!=win) throw std::invalid_argument("双方不能同时连五");
                outcome=win;
            }
            if (!outcome && (p.stones[0]|p.stones[1]).count()==size_t(cells)) outcome=2;
            return;
        }
        Bits done;
        for (int i=0;i<cells;++i) if (!done[i] && at(i)>=0) {
            auto& chain=chains[i];
            std::vector<int> todo{i};
            done.set(i);
            while (!todo.empty()) {
                int j=todo.back();
                todo.pop_back();
                group[j]=i;
                chain.stones.set(j);
                chain.key^=geo.keys[2*j+at(j)];
                for (int k:geo.neighbors[j]) {
                    if (at(k)<0) chain.libs.set(k);
                    else if (at(k)==at(i) && !done[k]) {
                        todo.push_back(k);
                        done.set(k);
                    }
                }
            }
            if (chain.libs.none()) throw std::invalid_argument("棋盘上有无气的棋块，请先提掉死子");
        }
        seen.emplace(p.key,0);
        if (passes==2) settle();
    }

    // A search starts at the current position. Prior board hashes and
    // stones are required for superko, but earlier undo records are not.
    struct Snapshot {};
    Board(const Board& b,Snapshot):geo(b.geo),go(b.go),cells(b.cells),history(b.history),seen(b.seen),
        chains(b.chains),group(b.group),outcome(b.outcome),final_score(b.final_score) {
        history.back().checkpoint=0;
        base=history.size();
    }

    bool five(int i,int color) const {
        for (auto [dx,dy]:std::array<std::pair<int,int>,4>{{{1,0},{0,1},{1,1},{1,-1}}}) {
            int run=1;
            for (int d:{-1,1}) {
                int x=i%15,y=i/15;
                for (int k=1;k<=4;++k) {
                    x+=dx*d; y+=dy*d;
                    if (x<0 || x>=15 || y<0 || y>=15 || at(y*15+x)!=color) break;
                    ++run;
                }
            }
            if (run>=5) return true;
        }
        return false;
    }
    double pattern(int i) const {
        constexpr int weight[]={0,1,7,64,10000};
        double score=14-std::abs(i%15-7)-std::abs(i/15-7);
        for (auto [dx,dy]:std::array<std::pair<int,int>,4>{{{1,0},{0,1},{1,1},{1,-1}}}) {
            for (int k=-4;k<=0;++k) {
                int x=i%15+dx*k,y=i/15+dy*k;
                if (x<0 || x+4*dx>=15 || y<0 || y>=15 || y+4*dy<0 || y+4*dy>=15) continue;
                int mine=0,other=0;
                for (int j=0;j<5;++j) {
                    int c=at((y+j*dy)*15+x+j*dx);
                    mine+=c==pos().turn;
                    other+=c==1-pos().turn;
                }
                if (mine==4) return 30000;
                if (other==4) score=std::max(score,15000.);
                else if (!other) score+=weight[mine];
                else if (!mine) score+=weight[other]*.85;
            }
        }
        return std::min(score,20000.);
    }

    struct Placement {
        Bits captured,libs;
        uint64_t key=0;
    };
    // Only adjacent chains can lose their last liberty. A Zobrist hit
    // always gets an exact positional comparison, including after passes.
    bool legal(int i,Placement& m,double* score=nullptr) const {
        if (i==cells && go) {
            if (score) *score=0;
            return true;
        }
        if (i<0 || i>=cells || at(i)>=0) return false;
        if (!go) {
            if (score) *score=pattern(i);
            return true;
        }
        const auto& p=pos();
        m.key=p.key^geo.keys[2*i+p.turn];
        int saved=0,mine=1,enemies=0;
        bool eye=true;
        Bits touched;
        for (int j:geo.neighbors[i]) {
            int color=at(j);
            eye&=color==p.turn;
            if (color<0) {m.libs.set(j); continue;}
            enemies+=color!=p.turn;
            int id=group[j];
            if (touched[id]) continue;
            touched.set(id);
            auto& g=chains[id];
            if (color==p.turn) {
                m.libs|=g.libs;
                if (score) {
                    mine+=int(g.stones.count());
                    if (g.libs.count()==1) saved+=int(g.stones.count());
                }
            } else if (g.libs.count()==1) {
                m.captured|=g.stones;
                m.key^=g.key;
            }
        }
        m.libs.reset(i);
        if (m.libs.none() && m.captured.none()) return false;
        auto range=seen.equal_range(m.key);
        for (auto it=range.first;it!=range.second;++it) {
            auto& old=history[it->second];
            if (old.stones[1-p.turn]!=(p.stones[1-p.turn]&~m.captured)) continue;
            auto own=p.stones[p.turn];
            own.set(i);
            if (old.stones[p.turn]==own) return false;
        }
        if (score) {
            int edge=std::min({i%19,i/19,18-i%19,18-i/19,3});
            *score=85*int(m.captured.count())+45*saved+4*edge+std::min(6,int(m.libs.count()))+6*enemies;
            if (!m.captured.any() && m.libs.count()<2) *score-=55*mine;
            if (eye) *score-=150;
        }
        return true;
    }
    std::vector<int> actions(std::vector<double>* scores=nullptr) const {
        std::vector<int> result;
        if (outcome) return result;
        result.reserve(cells+go);
        for (int i=0;i<cells+go;++i) {
            Placement m;
            double score=0;
            if (legal(i,m,scores?&score:nullptr)) {
                result.push_back(i);
                if (scores) scores->push_back(score);
            }
        }
        return result;
    }

    void play(int i) {
        Placement m;
        if (outcome || !legal(i,m)) throw std::invalid_argument("非法落子、自杀或重复局面");
        auto next=pos();
        int c=next.turn;
        next.turn=1-c;
        next.last=i;
        next.checkpoint=changes.size();
        next.passes=i==cells?next.passes+1:0;
        if (i==cells) {
            history.push_back(next);
            if (next.passes==2) settle();
            return;
        }
        next.stones[c].set(i);
        if (!go) {
            history.push_back(next);
            if (five(i,c)) outcome=c?-1:1;
            else if ((next.stones[0]|next.stones[1]).count()==size_t(cells)) outcome=2;
            return;
        }
        next.key=m.key;
        next.stones[1-c]&=~m.captured;
        // Journal the first write to each changed chain for exact rollback.
        Bits touched;
        auto save=[&](int id) {
            if (!touched[id]) changes.emplace_back(id,chains[id]);
            touched.set(id);
        };
        Chain merged;
        merged.libs=m.libs;
        merged.stones.set(i);
        merged.key=geo.keys[2*i+c];
        for (int j:geo.neighbors[i]) if (at(j)>=0) {
            int id=group[j];
            if (touched[id]) continue;
            save(id);
            auto& g=chains[id];
            if (at(j)==c) {
                merged.stones|=g.stones;
                merged.key^=g.key;
                g={};
            } else if (m.captured[j]) g={};
            else g.libs.reset(i);
        }
        save(i);
        chains[i]=merged;
        for (int j=0;j<cells;++j) if (merged.stones[j]) group[j]=i;
        if (m.captured.any()) {
            for (int j=0;j<cells;++j) if (m.captured[j]) {
                for (int adj:geo.neighbors[j]) if (next.stones[c][adj]) {
                    int id=group[adj];
                    save(id);
                    chains[id].libs.set(j);
                }
            }
        }
        history.push_back(next);
        seen.emplace(next.key,history.size()-1);
    }
    void undo() {
        if (history.size()==base) throw std::invalid_argument("已是初始局面");
        if (go && pos().last!=cells) {
            auto range=seen.equal_range(pos().key);
            for (auto it=range.first;it!=range.second;++it)
                if (it->second==history.size()-1) {seen.erase(it);break;}
            while (changes.size()>pos().checkpoint) {
                auto& [id,g]=changes.back();
                chains[id]=g;
                for (int j=0;j<cells;++j) if (g.stones[j]) group[j]=id;
                changes.pop_back();
            }
        }
        history.pop_back();
        outcome=0;
    }
    void encode(float* out,const std::vector<int>& actions) const {
        auto& p=pos();
        for (int i=0;i<cells;++i) {
            out[i]=p.stones[p.turn][i];
            out[cells+i]=p.stones[1-p.turn][i];
            out[2*cells+i]=0;
            out[3*cells+i]=p.last==i;
            out[4*cells+i]=!p.turn;
            out[5*cells+i]=bool(p.passes);
        }
        for (int i:actions) if (i<cells) out[2*cells+i]=1;
    }
    Score score() const;
    void settle() {
        final_score=score();
        outcome=final_score.black>final_score.white?1:-1;
    }
    std::vector<int> forced(bool threats=true) const {
        std::vector<int> wins,blocks;
        if (go) {
            if (pos().passes && !outcome) {
                auto s=score();
                if ((s.black>s.white)==!pos().turn) wins.push_back(cells);
            }
        } else {
            for (int i=0;i<cells;++i) if (at(i)<0) {
                if (five(i,pos().turn)) wins.push_back(i);
                else if (threats && five(i,1-pos().turn)) blocks.push_back(i);
            }
        }
        return wins.empty()?blocks:wins;
    }
};
} // namespace ca::stones
#include "life.hpp"
