#pragma once
#include "board.hpp"
#include <bit>
#include <unordered_set>

namespace ca::stones {
struct Region {
    Bits inside,border;
};

// Components traversable without crossing a wall of the given colour.
// wall=-1 uses both colours as boundaries for area scoring.
inline std::vector<Region> regions(const Board& b,int wall,const Bits& dead={}) {
    std::vector<Region> result;
    Bits walls=wall<0?(b.pos().stones[0]|b.pos().stones[1])&~dead:b.pos().stones[wall];
    Bits done=walls;
    for (int i=0;i<b.cells;++i) if (!done[i]) {
        auto& r=result.emplace_back();
        std::vector<int> todo{i};
        done.set(i);
        while (!todo.empty()) {
            int j=todo.back();
            todo.pop_back();
            r.inside.set(j);
            for (int k:b.geo.neighbors[j]) {
                if (walls[k]) r.border.set(k);
                else if (!done[k]) {done.set(k);todo.push_back(k);}
            }
        }
    }
    return result;
}

inline Bits benson(const Board& b,const std::vector<Region>& areas,int wall) {
    struct Vital {Bits border,owners;};
    std::vector<Vital> vital;
    Bits blocks;
    for (int i=0;i<Max;++i) if (b.at(i)==wall) blocks.set(b.group[i]);
    for (auto& r:areas) {
        auto empty=r.inside&~b.pos().stones[1-wall];
        if (empty.none() || r.border.none()) continue;
        Vital v;
        for (int i=0;i<Max;++i) if (r.border[i]) {
            int id=b.group[i];
            v.border.set(id);
            if ((empty&~b.chains[id].libs).none()) v.owners.set(id);
        }
        if (v.owners.any()) vital.push_back(v);
    }
    while (blocks.any()) {
        Bits weak;
        for (int i=0;i<Max;++i) if (blocks[i]) {
            int eyes=0;
            for (auto& v:vital) if (v.owners[i] && (v.border&~blocks).none()) ++eyes;
            if (eyes<2) weak.set(i);
        }
        if (weak.none()) break;
        blocks&=~weak;
    }
    Bits alive;
    for (int i=0;i<Max;++i) if (blocks[i]) alive|=b.chains[i].stones;
    return alive;
}

// Defender moves first. No proof on escape, ko, repetition or budget exhaustion.
struct Capture {
    int count=0,full=0,rim=0,original=0,misses=0;
    std::array<int,12> adjacent{};
    std::unordered_set<int> forbidden;
    std::unordered_map<unsigned,bool> memo;

    Capture(const Board& b,const Bits& cells,int wall) {
        std::vector<int> points;
        for (int i=0;i<Max;++i) if (cells[i]) points.push_back(i);
        count=int(points.size());
        full=(1<<count)-1;
        auto local=[&](const Bits& mask) {
            int result=0;
            for (int i=0;i<count;++i) if (mask[points[i]]) result|=1<<i;
            return result;
        };
        original=local(b.pos().stones[1-wall]);
        for (int i=0;i<count;++i) for (int j:b.geo.neighbors[points[i]]) {
            if (!cells[j]) rim|=1<<i;
            else adjacent[i]|=1<<int(std::lower_bound(points.begin(),points.end(),j)-points.begin());
        }
        for (auto& p:b.history) {
            if (p.stones==b.pos().stones) continue;
            if ((((p.stones[0]^b.pos().stones[0])|(p.stones[1]^b.pos().stones[1]))&~cells).none())
                forbidden.insert(local(p.stones[1-wall])|(local(p.stones[wall])<<12));
        }
    }
    int surviving(int stones,int libs,int safe) const {
        int connected=stones&safe;
        for (int i=0;i<count;++i) if (adjacent[i]&libs) connected|=stones&(1<<i);
        for (;;) {
            int before=connected;
            for (int i=0;i<count;++i) if (adjacent[i]&connected) connected|=stones&(1<<i);
            if (before==connected) return connected;
        }
    }
    std::pair<int,int> play(int a,int b,int bit,bool defend) const {
        int mine=(defend?a:b)|bit,enemy=defend?b:a;
        int left=surviving(enemy,full^(mine|enemy),defend?rim:0);
        if (surviving(mine,full^(mine|left),defend?0:rim)!=mine) return {-1,-1};
        return defend?std::pair{mine,left}:std::pair{left,mine};
    }
    bool solve(int a,int b,bool defend,int depth) {
        unsigned key=a|(b<<12)|(int(defend)<<24)|(depth<<25);
        if (auto it=memo.find(key);it!=memo.end()) return it->second;
        ++misses;
        bool win=probe(a,b,defend,depth);
        memo.emplace(key,win);
        return win;
    }
    bool probe(int a,int b,bool defend,int depth) {
        if (!a) return true;
        if (!depth || misses>512) return false;
        if (defend && !solve(a,b,false,depth-1)) return false;
        for (int empty=full^(a|b);empty;empty&=empty-1) {
            auto [x,y]=play(a,b,empty&-empty,defend);
            if (x<0) continue;
            if (forbidden.contains(x|(y<<12)) || (defend && y!=b)) {
                if (defend) return false;
                continue;
            }
            int lost=a^x;
            if (!defend && std::has_single_bit(unsigned(lost)) && play(x,y,lost,true)==std::pair{a,b}) continue;
            if (solve(x,y,!defend,depth-1)!=defend) return !defend;
        }
        return defend;
    }
};

inline Score Board::score() const {
    Score s;
    std::array areas{regions(*this,0),regions(*this,1)};
    for (int c:{0,1}) s.alive|=benson(*this,areas[c],c);
    for (int c:{0,1}) for (auto& r:areas[c]) {
        if (r.inside.count()>12 || r.border.none() || (r.inside&s.alive).any()) continue;
        auto enemy=r.inside&pos().stones[1-c];
        if (enemy.none() || (r.inside&~enemy).count()>7) continue;
        bool safe=true;
        for (int i=0;i<cells;++i) if (r.border[i] && !s.alive[i] &&
            (chains[group[i]].libs&~r.inside).count()<2) {safe=false;break;}
        if (safe) {
            Capture proof(*this,r.inside,c);
            if (proof.solve(proof.original,0,true,2*proof.count+2)) s.dead|=enemy;
        }
    }
    s.black+=(pos().stones[0]&~s.dead).count();
    s.white+=(pos().stones[1]&~s.dead).count();
    for (auto& r:regions(*this,-1,s.dead)) {
        bool black=(r.border&pos().stones[0]).any(),white=(r.border&pos().stones[1]).any();
        if (black!=white) (black?s.black:s.white)+=r.inside.count();
    }
    return s;
}
} // namespace ca::stones
