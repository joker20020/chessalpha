#pragma once
#include "../search/fusion.hpp"
#include <map>

namespace ca::replay::rgsc {
using mcts::Json;
using mcts::require;

// Eq. 2. The selected edge Q and z are both relative to the mover at i.
// Derive labels before shuffling or slicing the replay window.
inline std::vector<double> targets(const Json& steps,bool finished) {
    std::vector<double> r(steps.size(),-1.);
    double sum=0;
    for (size_t i=steps.size();i--;) {
        double q=steps[i].at("selected_q").get<double>();
        require(std::abs(q)<=1,"RGSC selected Q");
        if (!finished) continue;
        double delta=q-steps[i].at("z").get<double>();
        sum+=delta*delta;
        r[i]=sum/(steps.size()-i);
    }
    return r;
}

template<class P>
void restore(P& p,const Json& path) {
    require(path.is_array() && !path.empty() && path.size()<=4096,"RGSC history");
    for (auto& text:path) {
        auto legal=p.legal();
        auto it=std::find_if(legal.begin(),legal.end(),[&](Move m){return text==P::text(m);});
        require(it!=legal.end() && !p.adjudicate(legal).over(),"RGSC move");
        p.make(*it);
    }
    require(!p.adjudicate(p.legal()).over(),"RGSC terminal restart");
}

inline bool on_line(const Json& steps,const Json& path) {
    if (path.empty() || path.size()>=steps.size()) return false;
    for (size_t i=0;i<path.size();++i) if (path[i]!=steps[i].at("move")) return false;
    return true;
}

// A completed normal game offers at most one state. Cold networks have
// no ranking supervision yet, so use the measured maximum on the line.
template<class P>
Json event(const Json& steps,bool finished,const Json& opening,const mcts::RegretCandidate* best) {
    auto r=targets(steps,finished);
    if (!opening.is_null())
        return {{"source","replay"},{"moves",opening.at("moves")},{"regret",r.front()}};
    if (!finished) return {{"source","none"}};
    Json path=Json::array();
    if (!best->path.empty()) {
        for (auto m:best->path) path.push_back(P::text(m));
        bool actual=on_line(steps,path);
        return {{"source",actual?"trajectory":"tree"},{"moves",path},{"rank",best->rank},
                {"regret",actual?r[path.size()]:best->value}};
    }
    if (steps.size()<2) return {{"source","none"}};
    auto i=size_t(std::max_element(r.begin()+1,r.end())-r.begin());
    for (size_t j=0;j<i;++j) path.push_back(steps[j].at("move"));
    return {{"source","bootstrap"},{"moves",path},{"regret",r[i]}};
}

// One bounded prioritized regret buffer shared by the concurrent games.
// Apply events in game-index order, including when recovering existing shards.
class Buffer {
    Json entries=Json::array();
    double probability=.5,temperature=.1,alpha=.5;
    int capacity=100,next=0;
    std::map<int,Json> pending;
    std::mutex mutex;

    void apply(const Json& item) {
        if (!item.contains("regret") || item.at("regret")<0) return;
        double r=item.at("regret");
        auto same=std::find_if(entries.begin(),entries.end(),[&](auto& old) {
            return old.at("start")==item.at("start") && old.at("moves")==item.at("moves");
        });
        if (same!=entries.end()) {
            // A new tree prediction must not overwrite a measured priority.
            if (item.at("source")!="tree")
                (*same)["regret"]=std::lerp(same->at("regret").get<double>(),r,alpha);
            return;
        }
        if (item.at("source")=="replay" || r==0) return;
        Json entry={{"start",item.at("start")},{"moves",item.at("moves")},{"regret",r}};
        if (int(entries.size())<capacity) entries.push_back(std::move(entry));
        else {
            auto least=std::min_element(entries.begin(),entries.end(),[](auto& a,auto& b){
                return a.at("regret")<b.at("regret");
            });
            if (least->at("regret")<r) *least=std::move(entry);
        }
    }
public:
    Buffer(const Json& options,Json initial):entries(std::move(initial)) {
        probability=options.at("probability");
        temperature=options.at("temperature");
        alpha=options.at("alpha");
        capacity=options.at("capacity");
    }
    Json sample(int seed) {
        std::mt19937 rng(seed);
        if (!std::bernoulli_distribution(probability)(rng)) return nullptr;
        std::lock_guard guard(mutex);
        double peak=0;
        for (auto& e:entries) peak=std::max(peak,e.at("regret").get<double>());
        if (peak==0) return nullptr;
        std::vector<double> weights;
        for (auto& e:entries) weights.push_back(std::pow(e.at("regret").get<double>()/peak,1./temperature));
        return entries.at(std::discrete_distribution<size_t>(weights.begin(),weights.end())(rng));
    }
    void record(const Json& game) {
        Json item=game.at("rgsc");
        item["start"]=game.at("start");
        std::lock_guard guard(mutex);
        pending.emplace(game.at("index").get<int>(),std::move(item));
        while (!pending.empty() && pending.begin()->first==next) {
            apply(pending.begin()->second);
            pending.erase(pending.begin());
            ++next;
        }
    }
    const Json& snapshot() const { return entries; } // after all producers join
};
} // namespace ca::replay::rgsc
