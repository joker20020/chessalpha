#pragma once
#include "fusion.hpp"
#include <numeric>

namespace ca::mcts {
// Completed Q uses the parent prediction and the prior-weighted mean of
// visited actions. Only completed visits are allowed to influence targets.
struct Gumbel {
    template<class Edges>
    static std::vector<double> scores(const Edges& edges,double value,double scale) {
        double mass=0,weighted=0;
        int visits=0,maximum=0;
        for (auto& e:edges) if (e.n) {
            mass+=e.prior;
            weighted+=e.prior*e.w/e.n;
            visits+=e.n;
            maximum=std::max(maximum,e.n);
        }
        double mixed=mass?(value+visits*weighted/mass)/(1+visits):value;
        std::vector<double> scores;
        for (auto& e:edges) {
            double q=e.n?e.w/e.n:mixed;
            scores.push_back(std::log(std::max(e.prior,1e-30))+scale*(50.+maximum)*q);
        }
        return scores;
    }
    template<class Node>
    static auto policy(const Node& node,const Config& c) {
        auto ps=scores(node.edges,node.value,c.gumbel_scale);
        auto max=*std::max_element(ps.begin(),ps.end());
        double sum=0;
        for (auto& p:ps) sum+=p=std::exp(p-max);
        for (auto& p:ps) p/=sum;
        return ps;
    }

    std::vector<size_t> active;
    std::vector<double> noise;
    Json rounds=Json::array();

    template<class Node>
    void rank(const Node& root,const Config& c,size_t keep) {
        auto values=scores(root.edges,root.value,c.gumbel_scale);
        std::stable_sort(active.begin(),active.end(),[&](size_t a,size_t b){
            return values[a]+noise[a]>values[b]+noise[b];
        });
        active.resize(keep);
        rounds.push_back(keep);
    }
    template<class Node>
    void start(const Node& root,const Config& c,std::mt19937& rng,bool explore) {
        active.resize(root.edges.size());
        std::iota(active.begin(),active.end(),0);
        std::extreme_value_distribution<double> gumbel;
        for (size_t i=0;i<active.size();++i) noise.push_back(explore?c.temperature*gumbel(rng):0.);
        rank(root,c,std::min(active.size(),size_t(c.simulations?std::min<int64_t>(c.candidates,c.simulations):c.candidates)));
    }
    template<class Node>
    auto& select(Node& node,const Config& c,bool root) const {
        auto& edges=node.edges;
        if (root) {
            auto count=[&](size_t i){return edges[i].n+edges[i].i;};
            return edges[*std::min_element(active.begin(),active.end(),[&](auto a,auto b){
                return count(a)<count(b);
            })];
        }
        return *pick(node,c,[](const auto&){return true;});
    }
    template<class Node,class Available>
    static auto* pick(Node& node,const Config& c,Available available) {
        auto& edges=node.edges;
        auto ps=policy(node,c);
        int total=1;
        for (auto& e:edges) total+=e.n+e.i;
        decltype(&edges.front()) best=nullptr;
        double high=-INFINITY;
        for (size_t i=0;i<edges.size();++i) if (available(edges[i])) {
            double score=ps[i]-double(edges[i].n+edges[i].i)/total;
            if (!best || score>high) {high=score;best=&edges[i];}
        }
        return best;
    }
};
} // namespace ca::mcts
