#pragma once
#include "board.hpp"
#include "../search/gumbel.hpp"

namespace ca::stones {
using Json=nlohmann::json;
struct Node;
struct Edge: mcts::Stats {
    int action;
    double prior=0;
    Node* child=nullptr;
    int terminal=0;
    explicit Edge(int a):action(a){}
};
struct Node {
    std::vector<Edge> edges;
    double value=0;
};
struct Leaf {
    std::vector<Edge*> path;
    std::vector<int> actions;
    pv::Input input;
    std::vector<double> heuristic;
    double value=0;
};

// One tree drives both the native ONNX service and externally batched
// training. No board mutation survives selection of a leaf.
class Search {
    Board board;
    mcts::Config cfg;
    mcts::Gumbel halving;
    std::deque<Node> nodes;
    Node root;
    pv::Time start=Clock::now(),deadline,until,launched;
    std::string request_id,policy_id="bootstrap";
    pv::Prediction diagnostic;
    int completed=0,requests=0,depth=0,width=1;
    int64_t end=0,batch_sum=0;
    size_t bytes=0;
    bool gumbel=false,forced=false,initial=true,bootstrap=false,done=false,full=false;
    double draw=0,seconds_per_leaf=0;
    std::vector<std::vector<Edge*>> terminals;
    std::stop_source cancel_source;
    pv::Service service;

    void encode(Leaf& leaf) {
        leaf.actions=board.actions(bootstrap?&leaf.heuristic:nullptr);
        if (!bootstrap) {
            leaf.input.resize(6*board.cells);
            board.encode(leaf.input.data(),leaf.actions);
            return;
        }
        if (board.go) {
            auto& stones=board.pos().stones;
            double margin=double(stones[0].count())-stones[1].count()-7.5;
            leaf.value=std::tanh(margin/40)*(board.pos().turn?-1:1);
        } else {
            double best=*std::max_element(leaf.heuristic.begin(),leaf.heuristic.end());
            leaf.value=best==30000?1:best>=15000?-.6:std::tanh((best-50)/250);
        }
        for (auto& x:leaf.heuristic) x=std::min(x/(board.go?40:80),16.);
    }
    void begin_round() {
        int k=int(halving.active.size());
        int rounds=gumbel?std::max(1,int(std::ceil(std::log2(k)))):1;
        until=deadline;
        end=cfg.simulations?cfg.simulations:std::numeric_limits<int>::max();
        if (!cfg.simulations && rounds>1) {
            auto now=Clock::now();
            until=now+(deadline-now)/rounds;
        } else if (cfg.simulations && gumbel && k>1) {
            int64_t left=cfg.simulations-completed;
            end=completed+std::min(left,k*std::max<int64_t>(1,left/(k*rounds)));
        }
    }
    void init_root() {
        auto winning=board.forced();
        forced=!winning.empty();
        for (size_t i=0;i<root.edges.size();++i) {
            auto& e=root.edges[i];
            bool active=!forced || std::find(winning.begin(),winning.end(),e.action)!=winning.end();
            if (active) halving.active.push_back(i);
            if (forced) e.prior=active?1./winning.size():0;
        }
        if (halving.noise.empty()) halving.noise.resize(root.edges.size());
        mcts::require(halving.noise.size()==root.edges.size(),"root noise");
        if (gumbel) {
            auto n=std::min(halving.active.size(),size_t(cfg.candidates));
            halving.rank(root,cfg,cfg.simulations?std::min(n,size_t(cfg.simulations)):n);
        } else if (!forced && cfg.noise) {
            for (size_t i=0;i<root.edges.size();++i)
                root.edges[i].prior=(1-cfg.noise)*root.edges[i].prior+cfg.noise*halving.noise[i];
        }
        initial=false;
        begin_round();
    }
    Edge* pick(Node& node) {
        auto available=[](const Edge& e){return !e.i || e.child;};
        if (&node==&root && (gumbel || forced)) {
            auto& e=halving.select(node,cfg,true);
            return available(e)?&e:nullptr;
        }
        if (gumbel) return mcts::Gumbel::pick(node,cfg,available);
        return mcts::TreePolicy::pick(node.edges,cfg,node.value,-1,-1,0,node.value,available);
    }
    bool reserve() {
        auto checkpoint=board.history.size();
        Leaf leaf;
        Node* node=&root;
        bool ok=true;
        while (true) {
            auto* e=pick(*node);
            if (!e) {ok=false;break;}
            leaf.path.push_back(e);
            if (e->terminal) break;
            board.play(e->action);
            if (board.outcome) {
                // Edge terminal value is stored from the child's perspective.
                e->terminal=board.outcome==2?2:board.outcome*(board.pos().turn?-1:1);
                break;
            }
            if (!e->child) {encode(leaf);break;}
            node=e->child;
        }
        while (board.history.size()>checkpoint) board.undo();
        if (!ok) return false;
        for (auto* e:leaf.path) ++e->i;
        if (leaf.path.back()->terminal) terminals.push_back(std::move(leaf.path));
        else pending.push_back(std::move(leaf));
        return true;
    }
    void backup(const std::vector<Edge*>& path,double value) {
        for (auto it=path.rbegin();it!=path.rend();++it) {
            value=-value;
            (*it)->commit(value);
        }
        depth=std::max(depth,int(path.size()));
        ++completed;
    }
    // Wait for a complete inference wave before changing the candidate set.
    void prepare() {
        while (!done && !cancelled()) {
            auto now=Clock::now();
            bool stop=completed && (now>=deadline || (cfg.simulations && completed>=cfg.simulations));
            full=bytes>=size_t(cfg.tree_mb)*1024*1024;
            if (stop || full || completed>=end || (completed && now>=until)) {
                if (gumbel && halving.active.size()>1)
                    halving.rank(root,cfg,completed==cfg.simulations?1:(halving.active.size()+1)/2);
                if (stop || full) {done=true;return;}
                begin_round();
            }
            launched=now;
            int n=int(std::min<int64_t>(width,end-completed));
            if (!cfg.simulations && seconds_per_leaf>0) {
                auto left=std::chrono::duration<double>(until-now).count();
                n=int(std::clamp(left/seconds_per_leaf,1.,double(n)));
            }
            for (int i=0;i<n && !cancelled();++i) {
                if (i && Clock::now()>=until) break;
                if (!reserve()) break;
            }
            for (auto& path:terminals) {
                int v=path.back()->terminal;
                backup(path,v==2?0:v);
            }
            terminals.clear();
            if (!pending.empty()) return;
        }
    }
    template<class Weight>
    void expand(Leaf& leaf,double value,int batch,bool logits,Weight weight) {
        mcts::require(std::isfinite(value) && std::abs(value)<=1.00001 && batch>=1,"leaf prediction");
        Node& node=initial?root:nodes.emplace_back();
        node.value=value;
        node.edges.reserve(leaf.actions.size());
        double peak=-INFINITY,sum=0;
        for (size_t i=0;i<leaf.actions.size();++i) {
            auto& e=node.edges.emplace_back(leaf.actions[i]);
            e.prior=weight(i,e.action);
            mcts::require(std::isfinite(e.prior) && (logits || e.prior>=0),"leaf policy");
            peak=std::max(peak,e.prior);
        }
        for (auto& e:node.edges) {
            if (logits) e.prior=std::exp(e.prior-peak);
            sum+=e.prior;
        }
        mcts::require(sum>0 && std::isfinite(sum),"empty leaf policy");
        for (auto& e:node.edges) e.prior/=sum;
        ++requests;
        batch_sum+=batch;
        bytes+=sizeof(Node)+node.edges.capacity()*sizeof(Edge);
        if (!initial) {
            leaf.path.back()->child=&node;
            backup(leaf.path,value);
        }
    }
    void advance() {
        if (!initial && !cfg.simulations) {
            double t=std::chrono::duration<double>(Clock::now()-launched).count()/pending.size();
            seconds_per_leaf=seconds_per_leaf?.5*(seconds_per_leaf+t):t;
        }
        pending.clear();
        if (initial) init_root();
        prepare();
    }

public:
    std::vector<Leaf> pending;
    Search(const Board& b,const Json& j,pv::Service backend):board(b,Board::Snapshot{}),service(std::move(backend)) {
        using mcts::param;
        mcts::require(!board.outcome,"terminal position");
        cfg.self=j.value("selfplay",false);
        cfg.ms=param(j,"time_ms",0,0);
        cfg.simulations=param(j,"simulations",32,cfg.ms && !cfg.self?0:1);
        cfg.tree_mb=param(j,"tree_mb",128,1);
        cfg.algorithm=j.value("algorithm","puct");
        gumbel=cfg.algorithm=="gumbel";
        mcts::require(gumbel || cfg.algorithm=="puct","algorithm");
        cfg.candidates=param(j,"gumbel_candidates",16,1);
        cfg.gumbel_scale=param(j,"gumbel_scale",1.,0.);
        cfg.cpuct=param(j,"cpuct",1.5,0.);
        cfg.temperature=param(j,"temperature",0.,0.);
        cfg.noise=param(j,"noise",0.,0.,1.);
        draw=param(j,"draw",0.,0.,1.);
        width=param(j,"batch",1,1,64);
        bootstrap=j.value("bootstrap",false);
        request_id=j.value("request_id","");
        halving.noise=j.value("perturbation",std::vector<double>{});
        deadline=cfg.ms?start+std::chrono::milliseconds(cfg.ms):pv::Time::max();
        encode(pending.emplace_back());
    }

    void cancel() {cancel_source.request_stop();}
    bool cancelled() const {return cancel_source.stop_requested();}
    int cells() const {return board.cells;}
    int stride() const {return 2+board.cells+int(board.go);}
    void feed(const double* data,size_t length,bool logits) {
        mcts::require(!done && !cancelled() && !bootstrap && !service && data &&
                      !pending.empty() && length==pending.size()*stride(),"prediction shape");
        for (auto& leaf:pending) {
            mcts::require(data[1]>=1 && data[1]<=std::numeric_limits<int>::max(),"prediction batch");
            expand(leaf,data[0],int(data[1]),logits,[&](size_t,int a){return data[2+a];});
            data+=stride();
        }
        advance();
    }
    void run() {
        mcts::require(initial && (bootstrap || bool(service)),"invalid deployment tree");
        try {
            while (!done && !cancelled()) {
                if (bootstrap) {
                    for (auto& leaf:pending)
                        expand(leaf,leaf.value,1,true,[&](size_t i,int){return leaf.heuristic[i];});
                } else {
                    pv::Batch inputs;
                    for (auto& leaf:pending) inputs.push_back(std::move(leaf.input));
                    std::vector<pv::Delivery> rows;
                    if (initial) {
                        policy_id=service->id();
                        rows.push_back(service->get(std::move(inputs.front()),0,0,pv::Time::max(),
                                                    cancel_source.get_token(),true,true));
                    } else rows=service->siblings(std::move(inputs),0,pv::Time::max(),cancel_source.get_token(),true);
                    for (size_t i=0;i<rows.size();++i) {
                        auto& p=rows[i].result;
                        expand(pending[i],p.value,rows[i].batch,true,[&](size_t,int a){return p.logits[a];});
                        if (initial) diagnostic=std::move(p);
                    }
                }
                advance();
            }
        } catch (Interrupted&) {
            if (!cancelled()) throw;
        }
    }
    Json report(bool training=false) const {
        if (cancelled()) return {{"state","cancelled"},{"request_id",request_id}};
        mcts::require(done && completed>0,"unfinished stone search");
        auto best=std::max_element(root.edges.begin(),root.edges.end(),[](const auto& a,const auto& b){
            return a.n==b.n?a.w<b.w:a.n<b.n;
        });
        if (gumbel) {
            auto it=root.edges.begin()+halving.active.front();
            if (it->n) best=it;
        } else if (cfg.temperature>0) {
            double peak=std::log(best->n),sum=0;
            auto weight=[&](int n){return std::exp((std::log(n)-peak)/cfg.temperature);};
            for (auto& e:root.edges) if (e.n) sum+=weight(e.n);
            double ticket=draw*sum;
            for (auto it=root.edges.begin();it!=root.edges.end();++it)
                if (it->n && (ticket-=weight(it->n))<0) {best=it;break;}
        }
        auto pi=gumbel && !forced?mcts::Gumbel::policy(root,cfg):std::vector<double>{};
        if (training) {
            if (pi.empty()) for (auto& e:root.edges) pi.push_back(double(e.n)/completed);
            return {{"bestmove",board.text(best->action)},{"value",best->w/best->n},
                    {"target",pi},{"simulations",completed}};
        }
        Json visits=Json::array(),pv=Json::array();
        double sum=0;
        for (size_t i=0;i<root.edges.size();++i) {
            auto& e=root.edges[i];
            visits.push_back({{"move",board.text(e.action)},{"prior",e.prior},{"n",e.n},{"w",e.w},
                              {"pi",pi.empty()?double(e.n)/completed:pi[i]}});
            sum+=e.w;
        }
        for (auto* e=&*best;e && e->n;) {
            pv.push_back(board.text(e->action));
            if (!e->child) break;
            auto& children=e->child->edges;
            e=&*std::max_element(children.begin(),children.end(),[](auto& a,auto& b){return a.n<b.n;});
        }
        double value=best->w/best->n;
        Json result={{"state","done"},{"mode","puct"},{"algorithm",cfg.algorithm},{"backend","native"},
            {"bestmove",pv.front()},{"pv",std::move(pv)},{"visits",std::move(visits)},
            {"score",int(std::nearbyint(value*100))},{"value",value},{"root_q",sum/completed},{"depth",depth},
            {"simulations",completed},{"requests",requests},{"nodes",requests},{"tree_bytes",bytes},
            {"effective_batch",double(batch_sum)/requests},{"request_id",request_id},
            {"model_id",policy_id},{"policy_id",policy_id},{"plan",{{"exploration",cfg.self},
                {"simulations",cfg.simulations},{"time_ms",cfg.ms}}},
            {"stop_reason",completed==cfg.simulations?"simulations":full?"memory":"time"},
            {"elapsed_ms",std::chrono::duration<double,std::milli>(Clock::now()-start).count()}};
        if (gumbel) result["halving"]=halving.rounds;
        if (diagnostic.draw>=0) result["wdl"]=diagnostic.wdl();
        if (diagnostic.moves_left>=0) result["moves_left"]=diagnostic.moves_left;
        if (diagnostic.ranked) result["rgsc"]={diagnostic.regret,diagnostic.rank};
        if (!diagnostic.action_wdl.empty()) {
            auto i=3*best->action;
            auto& w=diagnostic.action_wdl;
            result["action_wdl"]={w.at(i),w.at(i+1),w.at(i+2)};
        }
        return result;
    }
};
} // namespace ca::stones
