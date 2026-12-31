#pragma once
#include "../inference/batcher.hpp"
#include "alpha_beta.hpp"
#include <nlohmann/json.hpp>
#include <limits>
#include <random>

namespace ca::mcts {
using Dispatch=std::function<void(int,std::function<void(int)>)>;
template<class P>
double normalized(int cp) { return std::tanh(cp/(P::W==9?600.:400.)); }

using Json=nlohmann::json;
inline const char* selfplay_decision(std::string_view algorithm) {
    if (algorithm=="rcas") return "refutation_sample";
    if (algorithm=="gumbel") return "sequential_halving";
    if (algorithm=="athenan" || algorithm=="athenan_plus") return "safe_sample";
    return "visit_sample";
}
inline void require(bool ok,const std::string& field) {
    if (!ok) throw std::invalid_argument("invalid or unsupported "+field);
}
inline void keys(const Json& j,std::string path,std::initializer_list<std::string_view> names) {
    require(j.is_object(),path);
    for (auto& [key,_]:j.items())
        require(std::find(names.begin(),names.end(),key)!=names.end(),path+"."+key);
}
template<class T>
T param(const Json& j,const char* key,T fallback,T low,T high=std::numeric_limits<T>::max()) {
    if (!j.contains(key)) return fallback;
    auto& v=j.at(key);
    require((std::is_integral_v<T>?v.is_number_integer():v.is_number()) && v>=low && v<=high,key);
    return v.get<T>();
}
inline Options alpha_beta(const Json& j) {
    Options opt;
    opt.nnue_int8=j.value("nnue_int8",false);
    opt.tt=j.value("tt",true);
    opt.ordering=j.value("ordering",true);
    opt.pvs=j.value("pvs",true);
    opt.lmr=j.value("lmr",true);
    opt.quiescence=j.value("quiescence",true);
    opt.tt_entries=param(j,"tt_entries",65536,1);
    opt.q_depth=param(j,"q_depth",8,1,MAX_PLY-1);
    opt.lmr_depth=param(j,"lmr_depth",3,2,MAX_PLY-1);
    opt.lmr_after=param(j,"lmr_after",3,1);
    opt.lmr_reduction=param(j,"lmr_reduction",1,1);
    return opt;
}
// One observer for all Gumbel searches of an ordinary RGSC game. It never
// changes a prior, backup, simulation budget or sequential-halving decision.
struct RegretCandidate {
    std::mutex mutex;
    float rank=-std::numeric_limits<float>::infinity(),value=0;
    std::vector<Move> path;
    void observe(const std::vector<Undo>& history,const pv::Prediction& pred) {
        if (!pred.ranked || history.empty() || history.size()>4096) return;
        std::lock_guard lock(mutex);
        if (pred.rank<=rank) return;
        rank=pred.rank;
        value=pred.regret;
        path.clear();
        for (auto& step:history) path.push_back(step.move);
    }
};
struct Config {
    std::shared_ptr<RegretCandidate> candidate;
    Options search;
    int temperature_plies=20;
    double disagreement=.35;
    bool on_check=true,on_capture=true,on_threat=true,on_disagreement=true;
    int64_t simulations=256;
    int threads=1,ms=0,ab=100000,leaf_nodes=512,leaf_depth=2,
        depth=4,top=3,seed=42,tree_mb=128;
    double cpuct_factor=0,cpuct_base=19652,fpu_reduction=0;
    double moves_left_bonus=0,draw_bias=0;
    double loss=1,cpuct=1.5,mix=.35,reserve=.25,margin=.25,temperature=1,noise=.25,alpha=.3;
    bool self=false,verify=true,tactical=true,bootstrap=false,virtual_visits=true,recycle_tree=false;
    bool avoid_immediate_loss=false;
    std::string algorithm="puct",dual_mode="parallel";
    int candidates=16,tree_samples=4;
    double gumbel_scale=1.,policy_bonus=.35,proof_bonus=.03,descent_ratio=.35,uncertainty=.15;
    int rcas_depth=2,rcas_gap=100,rcas_margin=60,rcas_nodes=50000;
    double rcas_audit=.05,rcas_guidance=1.;
    bool minimax() const {return algorithm=="athenan" || algorithm=="athenan_plus" || algorithm=="rcas";}
    Json plan;

    static Config parse(const Json& j,int max,bool network) {
        Config c;
        auto limits=j.value("limits",Json::object()),parallel=j.value("parallel",Json::object()),
             f=j.value("fusion",Json::object());
        keys(limits,"limits",{"simulations","ab_nodes","time_ms","tree_mb"});
        keys(parallel,"parallel",{"workers_per_tree","virtual_loss","virtual_visits"});
        keys(f,"fusion",{"prior","tree","leaf","coordinator","final"});
        auto profile=j.value("profile","play");
        require(profile=="play" || profile=="selfplay" || profile=="eval","profile");
        c.self=profile=="selfplay";
        c.tactical=j.at("mode")=="hybrid";
        require(c.tactical || (j.at("mode")=="puct" && (!c.self || (network && !j.value("bootstrap",false)))),"mode");
        require(j.value("exploration",c.self)==c.self,"exploration");
        c.bootstrap=j.value("bootstrap",false);
        require(c.bootstrap || network,"policy weights missing (enable bootstrap explicitly)");
        for (auto field:{"time_ms","ab_nodes","simulations","tree_mb"}) if (j.contains(field)) {
            require(!limits.contains(field),field);
            limits[field]=j.at(field);
        }
        c.search=alpha_beta(j);
        c.temperature_plies=param(j,"temperature_plies",20,0);
        require(c.self || !j.contains("temperature_plies"),"temperature_plies");
        c.ab=param(limits,"ab_nodes",100000,0);
        c.ms=param(limits,"time_ms",0,0);
        c.tree_mb=param(limits,"tree_mb",128,1);
        c.threads=param(parallel,"workers_per_tree",param(j,"threads",max,1,max),1,max);
        require(!j.contains("threads") || !parallel.contains("workers_per_tree"),"parallel.workers_per_tree");
        c.loss=param(parallel,"virtual_loss",param(j,"virtual_loss",1.,0.),0.);
        require(!j.contains("virtual_loss") || !parallel.contains("virtual_loss"),"parallel.virtual_loss");
        c.virtual_visits=parallel.value("virtual_visits",true);
        c.cpuct=param(j,"cpuct",1.5,0.);
        c.seed=param(j,"seed",42,0,2147483647);
        c.temperature=param(j,"temperature",1.,0.);
        c.noise=param(j,"noise",.25,0.,1.);
        c.alpha=param(j,"alpha",.3,std::numeric_limits<double>::denorm_min());
        require(c.self || (!j.contains("temperature") && !j.contains("alpha") && !j.contains("noise")),"exploration");
        // Registration points. Reserved IDs deliberately have no factory yet.
        for (auto [slot,id,reserved]:std::initializer_list<std::array<const char*,3>>{
            {"prior","network","root_prior"},{"tree","puct","implicit_minimax"},
            {"coordinator","shared","parallel_root"},{"leaf",c.tactical?"tactical_leaf":"network","leaf_mix"}}) {
            auto part=f.value(slot,Json::object());
            if (std::string_view(slot)=="leaf" && c.tactical)
                keys(part,"fusion.leaf",{"strategy","nodes","depth","mix","disagreement","on_check","on_capture","on_threat","on_disagreement"});
            else if (std::string_view(slot)=="tree") {
                keys(part,"fusion.tree",{"strategy","cpuct_factor","cpuct_base","fpu_reduction","moves_left_bonus","draw_bias",
                    "gumbel_candidates","gumbel_scale","dual_mode","tree_samples","policy_bonus",
                    "descent_ratio","uncertainty","proof_bonus","rcas_gap","rcas_margin","rcas_depth","rcas_nodes","rcas_audit","rcas_guidance"});
                c.algorithm=part.value("strategy","puct");
                if (c.algorithm!="puct") {
                    require(!c.tactical && (c.minimax() || c.algorithm=="gumbel"),"fusion.tree.strategy");
                    c.noise=0;
                    auto& tree=f[slot];
                    if (c.minimax()) {
                        c.tree_samples=param(part,"tree_samples",4,0);
                        tree["tree_samples"]=c.tree_samples;
                        if (c.algorithm=="rcas") {
                            c.rcas_depth=param(part,"rcas_depth",2,2,MAX_PLY-1);
                            c.rcas_gap=param(part,"rcas_gap",100,0);
                            c.rcas_margin=param(part,"rcas_margin",60,0);
                            c.rcas_nodes=param(part,"rcas_nodes",50000,1);
                            c.rcas_guidance=param(part,"rcas_guidance",1.,0.,1.);
                            if (c.rcas_guidance!=1.) tree["rcas_guidance"]=c.rcas_guidance;
                            c.rcas_audit=param(part,"rcas_audit",.05,0.,1.);
                            tree.update({{"rcas_depth",c.rcas_depth},{"rcas_gap",c.rcas_gap},{"rcas_margin",c.rcas_margin},
                                         {"rcas_nodes",c.rcas_nodes},{"rcas_audit",c.rcas_audit}});
                        } else if (c.algorithm=="athenan_plus") {
                            c.dual_mode=part.value("dual_mode","parallel");
                            require(c.dual_mode=="parallel" || c.dual_mode=="serial" || c.dual_mode=="adaptive" ||
                                    c.dual_mode=="ubfm" || c.dual_mode=="descent","dual_mode");
                            c.proof_bonus=param(part,"proof_bonus",.03,0.);
                            c.policy_bonus=param(part,"policy_bonus",.35,0.);
                            c.descent_ratio=param(part,"descent_ratio",.35,0.,1.);
                            c.uncertainty=param(part,"uncertainty",.15,0.);
                            tree.update({{"dual_mode",c.dual_mode},{"policy_bonus",c.policy_bonus},{"proof_bonus",c.proof_bonus},
                                {"descent_ratio",c.descent_ratio},{"uncertainty",c.uncertainty}});
                        }
                    } else {
                        c.candidates=param(part,"gumbel_candidates",16,2);
                        c.gumbel_scale=param(part,"gumbel_scale",1.,std::numeric_limits<double>::denorm_min());
                        tree.update({{"gumbel_candidates",c.candidates},{"gumbel_scale",c.gumbel_scale}});
                    }
                    continue;
                }
                c.cpuct_factor=param(part,"cpuct_factor",0.,0.);
                c.cpuct_base=param(part,"cpuct_base",19652.,1.);
                c.fpu_reduction=param(part,"fpu_reduction",0.,0.);
                c.moves_left_bonus=param(part,"moves_left_bonus",profile=="play"?.03:0.,0.);
                c.draw_bias=param(part,"draw_bias",0.,-1.,1.);
                if (profile=="play" && !c.bootstrap) f[slot]["moves_left_bonus"]=c.moves_left_bonus;
            } else keys(part,std::string("fusion.")+slot,{"strategy"});
            auto name=part.value("strategy",id);
            require(name!=reserved && name==id,std::string("fusion.")+slot+".strategy: "+name);
            f[slot]["strategy"]=name;
        }
        // A zero count means clock-only. Minimax allocates a finite expansion
        // budget between trees and self-play needs a reproducible visit target.
        c.recycle_tree=c.ms>0 && profile=="eval" && c.bootstrap && !c.tactical && c.algorithm=="puct";
        c.simulations=c.recycle_tree
            ? param<int64_t>(limits,"simulations",256,0,std::numeric_limits<int64_t>::max())
            : param(limits,"simulations",256,c.ms && !c.self && !c.minimax()?0:1,profile=="play" ? 10000000 : std::numeric_limits<int>::max());
        auto& leaf=f["leaf"];
        c.leaf_nodes=param(leaf,"nodes",512,1);
        c.leaf_depth=param(leaf,"depth",2,1,MAX_PLY-1);
        c.mix=param(leaf,"mix",.35,0.,1.);
        if (c.tactical) leaf.update({{"nodes",c.leaf_nodes},{"depth",c.leaf_depth},{"mix",c.mix}});
        c.disagreement=param(leaf,"disagreement",.35,0.,2.);
        c.on_check=leaf.value("on_check",true);
        c.on_capture=leaf.value("on_capture",true);
        c.on_threat=leaf.value("on_threat",true);
        c.on_disagreement=leaf.value("on_disagreement",true);
        auto final=f.value("final",Json::object());
        const auto decision=c.self?selfplay_decision(c.algorithm):
            c.algorithm=="rcas"?"refutation":c.minimax()?"safe":c.algorithm=="gumbel"?"sequential_halving":"visits";
        auto choice=final.value("strategy",profile=="play" && c.tactical?"root_verify":decision);
        c.verify=choice=="root_verify";
        require(choice==decision || (!c.self && c.verify && c.tactical),"fusion.final.strategy");
        if (c.verify) {
            keys(final,"fusion.final",{"strategy","depth","reserve","margin","top_k"});
            c.depth=param(final,"depth",param(j,"depth",4,1,MAX_PLY-1),1,MAX_PLY-1);
            c.reserve=param(final,"reserve",.25,0.,std::nextafter(1.,0.));
            c.margin=param(final,"margin",.25,0.,2.);
            c.top=param(final,"top_k",3,2);
            final.update({{"depth",c.depth},{"reserve",c.reserve},{"margin",c.margin},{"top_k",c.top}});
        } else if (!c.self && !c.tactical && c.algorithm=="puct") {
            keys(final,"fusion.final",{"strategy","avoid_immediate_loss"});
            c.avoid_immediate_loss=final.value("avoid_immediate_loss",false);
        } else keys(final,"fusion.final",{"strategy"});
        final["strategy"]=choice;
        f["final"]=final;
        c.plan={{"fusion",f},{"profile",profile},{"mode",j.at("mode")},{"bootstrap",c.bootstrap},
            {"seed",c.seed},{"cpuct",c.cpuct},{"threads",c.threads},{"virtual_loss",c.loss},
            {"virtual_visits",c.virtual_visits},{"simulations",c.simulations},{"ab_nodes",c.ab},
            {"time_ms",c.ms},{"tree_mb",c.tree_mb},{"exploration",c.self}};
        if (c.self) c.plan.update({{"temperature",c.temperature},{"noise",c.noise},{"alpha",c.alpha}});
        for (auto field:{"tt","pvs","lmr","ordering","quiescence","tt_entries","q_depth",
                         "lmr_depth","lmr_after","lmr_reduction","nnue_int8","temperature_plies"})
            if (j.contains(field)) c.plan[field]=j[field];
        return c;
    }
};

struct RootPrior {
    static void apply(std::vector<double>& ps,const Config& c,std::mt19937& rng) {
        if (!c.self || !c.noise) return;
        std::gamma_distribution<double> gamma(c.alpha,1);
        std::vector<double> noise(ps.size());
        double sum=0;
        for (auto& v:noise) sum+=v=gamma(rng);
        if (sum>0) for (size_t i=0;i<ps.size();++i) ps[i]=(1-c.noise)*ps[i]+c.noise*noise[i]/sum;
    }
};
struct Stats {
    int n=0,i=0;
    double w=0,draw_sum=0,moves_sum=0;
    void release() noexcept { --i; }
    void commit(double value,double draw=-1,double moves=-1) noexcept {
        release(); ++n; w+=value;
        if (draw_sum>=0) draw_sum=draw<0?-1:draw_sum+draw;
        if (moves_sum>=0) moves_sum=moves<0?-1:moves_sum+moves;
    }
};
struct TreePolicy {
    static double q(const Stats& s,double loss,int reserved) {
        return s.n+reserved ? (s.w-loss*reserved)/(s.n+reserved):0.;
    }
    // Selection preferences never enter the value targets or virtual visits.
    static double preference(const Stats& e,const Config& c,double remaining,double draw,size_t depth) {
        if (!e.n) return 0;
        double bonus=0;
        if (c.draw_bias && draw>=0 && e.draw_sum>=0)
            bonus=(depth%2?-1:1)*c.draw_bias*e.draw_sum/e.n;
        if (c.moves_left_bonus && remaining>=0 && e.moves_sum>=0) {
            double q=e.w/e.n;
            double confidence=std::max(0.,(std::abs(q)-.2)/.8);
            double shorter=std::clamp((remaining-e.moves_sum/e.n)/20.,-1.,1.);
            bonus+=c.moves_left_bonus*std::copysign(confidence,q)*shorter;
        }
        return bonus;
    }
    template<class Edges>
    static auto& select(Edges& edges,const Config& c,double parent=0,double remaining=-1,
                        double draw=-1,size_t depth=0) {
        return *pick(edges,c,parent,remaining,draw,depth,0.,[](const auto&){return true;});
    }
    // A batched tree can temporarily exhaust all unclaimed children.
    template<class Edges,class Available>
    static auto* pick(Edges& edges,const Config& c,double parent,double remaining,double draw,
                      size_t depth,double unvisited,Available available) {
        int total=0;
        double visited=0;
        for (const auto& e:edges) {
            total+=e.n+(c.virtual_visits?e.i:0);
            if (e.n) visited+=e.prior;
        }
        auto factor=c.cpuct;
        if (c.cpuct_factor) factor+=c.cpuct_factor*std::log1p((total+1.)/c.cpuct_base);
        auto u=factor*std::sqrt(1.+total);
        double fpu=c.fpu_reduction?parent-c.fpu_reduction*std::sqrt(visited):unvisited;
        typename Edges::value_type* best=nullptr;
        double high=-INFINITY;
        for (auto& e:edges) {
            if (!available(e)) continue;
            int i=c.virtual_visits?e.i:0;
            double score=(e.n+i?q(e,c.loss,i):fpu)+u*e.prior/(1+e.n+i);
            if (e.n && (remaining>=0 || (draw>=0 && c.draw_bias)))
                score+=preference(e,c,remaining,draw,depth)*e.n/(e.n+i);
            if (!best || score>high) {high=score; best=&e;}
        }
        return best;
    }
};
struct Review {
    int cp=0;
    double value=0;
    Line pv;
};
struct RootDecision {
    // Candidates are already in stable order of descending visits.
    static size_t decide(const std::vector<Review>& previous,const std::vector<Review>& latest,double margin) {
        if (latest.size()<2 || previous.size()!=latest.size()) return 0;
        size_t winner=0;
        for (size_t i=1;i<latest.size();++i)
            if (previous[i].value-previous[0].value>=margin &&
                latest[i].value-latest[0].value>=margin && latest[i].value>latest[winner].value) winner=i;
        return winner;
    }
    template<class Edges>
    static size_t sample(const Edges& edges,double temp,std::mt19937& rng,size_t leader) {
        if (temp==0) return leader;
        std::vector<double> weights;
        for (auto& e:edges) weights.push_back(std::pow(double(e.n)/edges[leader].n,1/temp));
        return std::discrete_distribution<size_t>(weights.begin(),weights.end())(rng);
    }
};
} // namespace ca::mcts
