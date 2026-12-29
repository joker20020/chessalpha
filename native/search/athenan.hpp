#pragma once
#include "tree.hpp"
#include <set>
#include <map>
#include <future>

namespace ca::mcts {
// Values and proofs are always from the side to move. Never reuse a
// board-only proof across histories (repetition, perpetual check, 50 moves).
template<class P>
class Athenan {
    static constexpr int unknown=2;
    struct Branch {
        Move move{};
        int proof=unknown,distance=0,visits=1;
        static constexpr int impossible=100000000;
        int win_cost=1,loss_cost=1;
        double prior=0,initial=0,value=0,draw=-1,remaining=-1;
        std::vector<double> priors;
        std::vector<Branch> children;
        bool solved() const {return proof!=unknown;}
        void prove(int score,int plies) {
            proof=score;
            win_cost=score==1?0:impossible;
            loss_cost=score==-1?0:impossible;
            distance=plies;
            value=score;
            draw=score==0;
            remaining=plies;
        }
        void backup() {
            const Branch* best=nullptr;
            bool complete=true;
            win_cost=impossible;
            loss_cost=0;
            for (auto& c:children) {
                // A win needs one losing reply, a loss requires a win for
                // the opponent after every move. These estimates only guide search.
                win_cost=std::min(win_cost,c.loss_cost);
                loss_cost=std::min(impossible,loss_cost+c.win_cost);
                complete &= c.solved();
                if (!best || c.value<best->value ||
                    (c.proof==-1 && (best->proof!=-1 || c.distance<best->distance)) ||
                    (c.proof==1 && best->proof==1 && c.distance>best->distance)) best=&c;
            }
            if (complete || best->proof==-1) prove(-best->proof,best->distance+1);
            else {
                value=-best->value;
                draw=best->draw;
                remaining=best->remaining<0?-1:best->remaining+1;
            }
        }
    };
    P& start;
    Tree& tree;
    Progress& progress;
    const Config& cfg;
    bool enhanced;
    std::mt19937 rng;
    int ubfm=0,descent=0;
    std::atomic<int> max_depth{0},shared{0};
    struct Expansion {std::vector<Branch> children; size_t bytes;};
    std::map<std::vector<int>,std::shared_future<Expansion>> cache;
    bool sharing=false;

    void prediction(Branch& b,const Line& moves,bool black,const pv::Delivery& result) {
        ++progress.requests;
        progress.batch_sum+=result.batch;
        progress.wait_us+=result.wait_us;
        progress.infer_us+=result.inference_us;
        if (result.cross_game) ++progress.cross;
        b.initial=b.value=std::clamp(double(result.result.value),-.999999,.999999);
        b.draw=result.result.draw;
        b.remaining=result.result.moves_left;
        if (enhanced) {
            std::vector<int> ids;
            for (auto m:moves) ids.push_back(pv::action<P>(m,black));
            b.priors=pv::softmax(result.result.logits,ids);
        }
    }
    // Publish only a fully evaluated set of siblings. A timeout halfway
    // through a batch cannot accidentally turn an unknown node into a loss.
    size_t expand(Branch& b,P& p,size_t cache_overhead=0) {
        auto moves=p.legal();
        std::vector<Branch> children(moves.size());
        pv::Batch inputs;
        std::vector<Line> legal;
        size_t bytes=moves.size()*sizeof(Branch);
        for (size_t i=0;i<moves.size();++i) {
            tree.check();
            Branch& c=children[i];
            c.move=moves[i];
            c.prior=b.priors.empty()?1./moves.size():b.priors[i];
            p.make(c.move);
            auto next=p.legal();
            auto end=p.adjudicate(next);
            if (end.over()) c.prove(terminal_score(end,p.state().black,0)/MATE,0);
            else if (progress.service) {
                inputs.push_back(pv::planes(p));
                if (enhanced) bytes+=next.size()*sizeof(double);
                legal.push_back(std::move(next));
            } else c.initial=c.value=std::clamp(normalized<P>(evaluate(p,cfg.search.nnue_int8)),-.999999,.999999);
            p.unmake();
        }
        if (!inputs.empty()) {
            auto results=progress.service->siblings(std::move(inputs),progress.generation,tree.deadline,
                                                    progress.stop.get_token(),!cfg.self);
            size_t i=0;
            for (auto& c:children) if (!c.solved()) {
                prediction(c,legal[i],!p.state().black,results[i]);
                ++i;
            }
        }
        tree.check();
        {
            std::lock_guard lock(tree.arena_mutex);
            tree.charge(cache_overhead?2*bytes+cache_overhead:bytes);
        }
        b.children=std::move(children);
        b.backup();
        return bytes;
    }
    void expand_path(const std::vector<Branch*>& path,P& p) {
        auto& b=*path.back();
        if (!sharing || path.size()>65) {expand(b,p);return;}
        // Only identical full paths share raw evaluations. A future also
        // coalesces simultaneous requests without locking during inference.
        std::vector<int> key;
        bool black=start.state().black;
        for (size_t i=1;i<path.size();++i) {
            key.push_back(pv::action<P>(path[i]->move,black));
            black=!black;
        }
        std::promise<Expansion> publish;
        std::shared_future<Expansion> pending;
        {
            std::unique_lock lock(tree.arena_mutex);
            auto found=cache.find(key);
            if (found!=cache.end()) pending=found->second;
            else if (cache.size()<64) cache.emplace(key,publish.get_future().share());
            else {lock.unlock();expand(b,p);return;}
        }
        if (pending.valid()) {
            auto& saved=pending.get();
            std::lock_guard lock(tree.arena_mutex);
            tree.charge(saved.bytes);
            b.children=saved.children;
            b.backup();
            ++shared;
            return;
        }
        try {
            auto bytes=expand(b,p,key.size()*sizeof(int)+sizeof(Expansion));
            publish.set_value({b.children,bytes});
        } catch (...) {
            publish.set_exception(std::current_exception());
            throw;
        }
    }
    Branch& next(Branch& b) const {
        Branch* best=nullptr;
        double high=-INFINITY;
        for (auto& c:b.children) if (!c.solved()) {
            double score=-c.value;
            if (enhanced) {
                score+=cfg.policy_bonus*c.prior*std::sqrt(double(b.visits))/c.visits;
                score+=cfg.proof_bonus/(1.+c.loss_cost);
                score+=cfg.uncertainty*std::abs(c.value-c.initial)/std::sqrt(double(c.visits));
            }
            if (!best || score>high || (score==high && c.visits<best->visits)) {
                high=score;
                best=&c;
            }
        }
        return *best;
    }
    void grow(Branch& root,int count,bool deep) {
        try {
            auto p=start.fork();
            std::vector<Branch*> path{&root};
            while (count-- && !root.solved()) {
                tree.check();
                while (!path.back()->children.empty()) {
                    auto& c=next(*path.back());
                    p.make(c.move);
                    path.push_back(&c);
                }
                expand_path(path,p);
                int depth=int(path.size()),old=max_depth;
                while (old<depth && !max_depth.compare_exchange_weak(old,depth)) {}
                for (auto it=path.rbegin();it!=path.rend();++it) {
                    ++(*it)->visits;
                    (*it)->backup();
                }
                ++progress.completed;
                ++(deep?descent:ubfm);
                // Descent follows the newly expanded line to a resolution.
                // UBFM reconsiders the root after every expansion.
                if (!deep || path.back()->solved()) {
                    while (path.size()>1) {p.unmake();path.pop_back();}
                }
            }
        } catch (Interrupted&) {if (!tree.stopped()) throw;}
    }
    static bool eligible(const Branch& b,const Branch& c) {
        return b.solved()?c.proof==-b.proof && c.distance+1==b.distance:c.proof!=1;
    }
    static Branch& safe(Branch& b) {
        Branch* best=nullptr;
        for (auto& c:b.children) if (eligible(b,c)) {
            if (!best || c.visits>best->visits || (c.visits==best->visits && c.value<best->value))
                best=&c;
        }
        return *best;
    }
    // Bounded weighted reservoir of expanded internal positions. A path is
    // replayed from the real game, retaining all history planes.
    void samples(Branch& root,Branch& aux,Json& out) {
        struct Sample {double key; Line path; Branch* node;};
        std::vector<Sample> selected;
        std::set<std::vector<int>> seen;
        std::vector<std::pair<Branch*,Line>> stack{{&root,{}},{&aux,{}}};
        while (!stack.empty()) {
            auto [b,path]=std::move(stack.back());
            stack.pop_back();
            // Traverse both trees, but only enter a shared path once.
            if (path.size()<64) for (auto& c:b->children) if (!c.children.empty()) {
                stack.emplace_back(&c,path);
                stack.back().second.push_back(c.move);
            }
            if (!path.empty()) {
                if (sharing) {
                    std::vector<int> key;
                    for (auto m:path) key.push_back(pv::action<P>(m,false));
                    if (!seen.insert(key).second) continue;
                }
                double weight=enhanced?1+std::abs(b->initial-b->value)+2*b->solved():1;
                double key=std::exponential_distribution<double>(weight)(rng);
                auto worst=std::max_element(selected.begin(),selected.end(),[](auto& a,auto& b){return a.key<b.key;});
                if (int(selected.size())<cfg.tree_samples) selected.push_back({key,path,b});
                else if (key<worst->key) *worst={key,path,b};
            }
        }
        for (auto& s:selected) {
            bool black=start.state().black;
            std::vector<int> ids;
            for (auto m:s.path) {ids.push_back(pv::action<P>(m,black));black=!black;}
            out["tree_samples"].push_back({ids,s.node->value,s.node->draw});
        }
    }
    void decide(Branch& root,Branch& aux,Json& out) {
        auto* chosen=&safe(root);
        out["champion"]=P::text(chosen->move);
        auto temp=cfg.self && start.ply()<size_t(cfg.temperature_plies)?cfg.temperature:0.;
        std::vector<double> weights;
        int total=0;
        for (auto& c:root.children) if (eligible(root,c)) total+=c.visits;
        for (auto& c:root.children) {
            double pi=eligible(root,c)?double(c.visits)/total:0;
            weights.push_back(pi && temp?std::pow(double(c.visits)/chosen->visits,1/temp):0);
            out["visits"].push_back({{"move",P::text(c.move)},{"action",pv::action<P>(c.move,start.state().black)},
                {"n",c.visits},{"i",0},{"q",-c.value},{"prior",c.prior},{"pi",pi}});
        }
        if (temp && !root.solved())
            chosen=&root.children[std::discrete_distribution<size_t>(weights.begin(),weights.end())(rng)];
        out["bestmove"]=P::text(chosen->move);
        out["value"]=-chosen->value;
        out["score"]=int(std::round((P::W==9?600:400)*std::atanh(std::clamp(-chosen->value,-.999999,.999999))));
        out["root_q"]=root.value;
        out["root_draw"]=root.draw;
        if (root.draw>=0) out["searched"]["wdl"]=pv::Prediction::probabilities(root.value,root.draw);
        if (root.remaining>=0) out["searched"]["moves_left"]=root.remaining;
        out["solved"]=root.solved()?Json(root.proof):Json(nullptr);
        out["proof_distance"]=root.distance;
        for (int i=0;i<64;++i) {
            out["pv"].push_back(P::text(chosen->move));
            if (chosen->children.empty() || (chosen->solved() &&
                std::none_of(chosen->children.begin(),chosen->children.end(),[&](auto& c){return eligible(*chosen,c);}))) break;
            chosen=&safe(*chosen);
        }
        if (cfg.self && cfg.tree_samples) samples(root,aux,out);
    }
public:
    Athenan(P& p,Tree& t):start(p),tree(t),progress(t.progress),cfg(t.cfg),
        enhanced(cfg.algorithm=="athenan_plus"),rng(cfg.seed){}
    void run(Json& out,const Dispatch& dispatch) {
        Branch root,aux;
        bool parallel=false;
        auto mode=enhanced?cfg.dual_mode:cfg.self?"descent":"ubfm";
        try {
            if (progress.service) {
                auto r=progress.service->get(pv::planes(start),progress.generation,0,tree.deadline,
                                              progress.stop.get_token(),!cfg.self);
                prediction(root,start.legal(),start.state().black,r);
                if (root.draw>=0) out["wdl"]=r.result.wdl();
                if (root.remaining>=0) out["moves_left"]=root.remaining;
            } else root.value=normalized<P>(evaluate(start,cfg.search.nnue_int8));
            out["network_value"]=root.value;
            auto p=start.fork();
            expand(root,p);
            ++progress.completed;
            max_depth=1;
            bool deep=mode=="descent";
            ++(deep?descent:ubfm);
            int left=cfg.simulations-1;
            int extra=mode=="ubfm" || deep || root.solved()?0:int(std::round(left*cfg.descent_ratio));
            if (extra && mode=="adaptive") {
                auto& best=safe(root);
                int close=0;
                for (auto& c:root.children) if (!c.solved() && c.value<=best.value+cfg.uncertainty) ++close;
                if (close<2) extra=0;
            }
            if (extra) {
                tree.charge(tree.bytes);
                aux=root;
                sharing=true;
                parallel=mode=="parallel" && cfg.threads>=2 && left>extra;
            }
            if (parallel) dispatch(2,[&](int i){
                if (i) grow(aux,extra,true);
                else grow(root,left-extra,false);
            });
            else {
                grow(root,left-extra,deep);
                if (extra && !root.solved()) grow(aux,extra,true);
            }
            // The two trees share their root evaluation and exact results,
            // never heuristic visit counts or approximate minimax scores.
            for (size_t i=0;i<aux.children.size();++i) {
                auto& c=aux.children[i];
                auto& main=root.children[i];
                if (c.solved() && !main.solved()) main.prove(c.proof,c.distance);
            }
            root.backup();
        } catch (Interrupted&) {if (!tree.stopped()) throw;}
        out["shared_expansions"]=shared.load();
        out["proof_cost"]=root.win_cost;
        out["parallel_trees"]=parallel;
        out["ubfm_expansions"]=ubfm;
        out["descent_expansions"]=descent;
        out["depth"]=max_depth.load();
        out["tree_bytes"]=tree.bytes;
        out["stop_reason"]=progress.aborted?"cancelled":root.solved()?"completion":tree.full?"memory":
                           progress.completed>=cfg.simulations?"simulations":"time";
        if (!progress.aborted && !root.children.empty()) decide(root,aux,out);
    }
};
} // namespace ca::mcts
