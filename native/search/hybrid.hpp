#pragma once
#include "tree.hpp"
#include "athenan.hpp"

namespace ca::mcts {
template<class P>
struct LeafEvaluator {
    Tree& tree;
    Progress& progress;
    const Config& cfg;
    Budget probe;
    std::unique_ptr<Searcher> engine;
    LeafEvaluator(Tree& t,Budget& budget):tree(t),progress(t.progress),cfg(t.cfg) {
        probe.parent=&budget;
        probe.opt=budget.opt;
        probe.opt.time_ms=0;
        probe.opt.max_nodes=cfg.leaf_nodes;
        probe.deadline=t.deadline;
        probe.abort=&progress.aborted;
        probe.phase_limit=cfg.verify?uint64_t(cfg.ab*(1-cfg.reserve)):cfg.ab;
    }

    int trigger(P& p,const Line& moves,double value) {
        if (cfg.on_check && p.state().check) return 0;
        if (cfg.on_capture && !p.past().empty() && (p.past().back().captured || p.past().back().move.promotion)) return 1;
        if (cfg.on_threat) for (auto m:moves) {
            p.make(m);
            bool check=p.state().check;
            p.unmake();
            if (check) return 2;
        }
        return cfg.on_disagreement && std::abs(value-normalized<P>(evaluate(p,probe.opt.nnue_int8)))>=cfg.disagreement ? 3 : -1;
    }
    double blend(P& p,const Line& moves,double value) {
        ++progress.evaluated;
        if (!cfg.tactical || !cfg.ab) return value;
        int why=trigger(p,moves,value);
        if (why<0) return value;
        ++progress.causes[why];
        ++progress.triggers;
        if (probe.parent->nodes>=probe.phase_limit) { ++progress.skips; return value; }
        progress.mark(Point::Tactical);
        tree.check();
        if (!engine) engine=std::make_unique<Searcher>(probe);
        auto copy=p.fork();
        Line pv;
        int score=0,depth=0;
        probe.nodes=0;
        ++progress.probes;
        try {
            for (int i=1;i<=cfg.leaf_depth;++i) {
                score=engine->negamax(copy,i,0,-INF,INF,pv);
                depth=i;
            }
        } catch (Interrupted&) { /* discard incomplete depth and its board */ }
        progress.b_nodes+=probe.nodes.load();
        if (!depth) {++progress.skips; return value;}
        ++progress.used;
        int old=progress.max_depth;
        while (old<depth && !progress.max_depth.compare_exchange_weak(old,depth)) {}
        return (1-cfg.mix)*value+cfg.mix*normalized<P>(score);
    }
    double expand(P& p,const Line& moves,uint64_t token,std::vector<Edge>& edges,
                  double& draw,double& remaining,std::mt19937* root_rng=nullptr,Json* predictions=nullptr) {
        tree.reserve_edges(moves.size());
        std::vector<double> priors(moves.size(),1./moves.size());
        double v;
        if (progress.service) {
            progress.mark(Point::Inference);
            auto result=progress.service->get(pv::planes(p),progress.generation,token,tree.deadline,
                                              progress.stop.get_token(),!cfg.self);
            tree.check();
            ++progress.requests;
            progress.batch_sum+=result.batch;
            progress.wait_us+=result.wait_us;
            progress.infer_us+=result.inference_us;
            if (result.cross_game) ++progress.cross;
            std::vector<int> ids;
            for (auto m:moves) ids.push_back(pv::action<P>(m,p.state().black));
            priors=pv::softmax(result.result.logits,ids);
            v=result.result.value;
            draw=result.result.draw;
            remaining=result.result.moves_left;
            if (cfg.candidate) cfg.candidate->observe(p.past(),result.result);
            if (predictions) {
                if (result.result.ranked) (*predictions)["rgsc"]={result.result.regret,result.result.rank};
                if (draw>=0) (*predictions)["wdl"]=result.result.wdl();
                if (remaining>=0) (*predictions)["moves_left"]=remaining;
            }
        } else v=normalized<P>(evaluate(p,probe.opt.nnue_int8));
        if (root_rng) RootPrior::apply(priors,cfg,*root_rng);
        else {
            auto mixed=blend(p,moves,v);
            if (mixed!=v) draw=-1; // AB returns a scalar, not a draw probability.
            v=mixed;
        }
        edges.reserve(moves.size());
        for (size_t i=0;i<moves.size();++i) edges.emplace_back(moves[i],priors[i]);
        return v;
    }
};

inline bool valid_sample(const Json& report) {
    if (report.at("phase")!="done" || report.at("profile")!="selfplay" ||
        (report.at("mode")!="hybrid" && report.at("mode")!="puct") || report.at("stop_reason")=="cancelled" ||
        report.at("simulations")<=0 ||
        report.at("in_flight")!=0 || report.at("tokens")!=0 || report.at("committing")!=0 ||
        report.at("d_nodes")!=0 || report.at("plan").at("fusion").at("final").at("strategy")!=
        selfplay_decision(report.at("plan").at("fusion").at("tree").at("strategy").get<std::string>()))
        return false;
    uint64_t count=0;
    for (auto& e:report.at("visits")) {
        if (e.at("i")!=0 || !e.at("n").is_number_integer() || e.at("n")<0) return false;
        count+=e.at("n").get<uint64_t>();
    }
    auto strategy=report.at("plan").at("fusion").at("tree").at("strategy");
    if (strategy=="rcas" && !report.at("rcas").at("deep").get<bool>())
        return count==report.at("visits").size() && report.at("simulations")==1;
    if (strategy=="athenan" || strategy=="athenan_plus" || strategy=="rcas")
        return count>0 && report.at("simulations").get<int>()==
            report.at("ubfm_expansions").get<int>()+report.at("descent_expansions").get<int>();
    return report.at("simulations")==count;
}

template<class P>
class SearchCoordinator {
    P& position;
    Budget& budget;
    Progress& state;
    const Config& cfg;
    const Dispatch& dispatch;
    std::mt19937 rng;
    pv::Time hard;
    Tree tree;
    Json output=Json::object();

    void simulate(LeafEvaluator<P>& evaluator) {
        Path path(tree);
        auto p=position.fork();
        Node* node=&tree.root;
        while (true) {
            tree.check();
            std::unique_lock lock(node->mutex);
            if (node->expanded) {
                if (node->edges.empty()) {
                    auto v=node->value;
                    lock.unlock();
                    path.commit(v,node->draw,0);
                    return;
                }
                auto& edge=path.reserve(*node);
                lock.unlock();
                state.mark(Point::Reserved);
                p.make(edge.move);
                node=edge.child;
                continue;
            }
            if (node->token) {
                auto occupied=node->token;
                lock.unlock();
                path.rollback();
                ++state.collisions;
                state.mark(Point::Collision);
                lock.lock();
                tree.wait(*node,lock,[&]{return node->token!=occupied;});
                return;
            }
            auto token=path.claim(*node);
            lock.unlock();
            auto moves=p.legal();
            auto outcome=p.adjudicate(moves);
            std::vector<Edge> edges;
            double draw=outcome.over()?(outcome.score=="1/2-1/2"?1.:0.):-1.;
            double remaining=outcome.over()?0.:-1.;
            double v=outcome.over()?terminal_score(outcome,p.state().black,0)/double(MATE):
                                    evaluator.expand(p,moves,token,edges,draw,remaining);
            path.publish(std::move(edges),v,draw,remaining);
            path.commit(v,draw,remaining);
            return;
        }
    }
    void explore(pv::Time until=pv::Time::max()) {
        LeafEvaluator<P> evaluator(tree,budget);
        try {
            while ((until==pv::Time::max() || Clock::now()<until) && tree.ticket()) simulate(evaluator);
        } catch (Interrupted&) {
            if (!tree.stopped()) throw;
        } catch (...) {
            state.cancel();
            throw;
        }
    }
    std::vector<std::string> line(const Edge& first) const {
        std::vector<std::string> pv;
        auto edge=&first;
        while (edge && pv.size()<64) {
            pv.push_back(P::text(edge->move));
            if (!edge->child || edge->child->edges.empty()) break;
            auto& edges=edge->child->edges;
            edge=&*std::max_element(edges.begin(),edges.end(),[](auto& a,auto& b){return a.n<b.n;});
            if (!edge->n) break;
        }
        return pv;
    }
    void review(const std::vector<size_t>& order) {
        auto& edges=tree.root.edges;
        size_t n=std::min(order.size(),size_t(cfg.top));
        if (n<2) {output["d_reason"]="single_candidate";return;}
        state.phase="verifying";
        auto before=budget.nodes.load();
        std::vector<Review> previous,latest;
        for (int depth=1;depth<=cfg.depth;++depth) {
            if (budget.nodes>=uint64_t(cfg.ab) || Clock::now()>=hard || state.aborted) break;
            std::vector<Review> round(n);
            std::atomic<size_t> next{0},finished{0};
            dispatch(std::min(cfg.threads,int(n)),[&](int) {
                Budget local;
                local.parent=&budget;
                local.opt=budget.opt;
                local.opt.lmr=false;
                local.opt.time_ms=0;
                local.opt.max_nodes=0;
                local.phase_limit=cfg.ab;
                local.deadline=hard;
                local.abort=&state.aborted;
                auto engine=std::make_unique<Searcher>(local);
                try {
                    for (size_t k;(k=next++)<n;) {
                        state.mark(Point::Review);
                        auto p=position.fork();
                        auto move=edges[order[k]].move;
                        p.make(move);
                        auto& candidate=round[k];
                        candidate.cp=-engine->negamax(p,depth-1,1,-INF,INF,candidate.pv);
                        candidate.value=normalized<P>(candidate.cp);
                        candidate.pv.insert(candidate.pv.begin(),move);
                        ++finished;
                    }
                } catch (Interrupted&) {}
            });
            state.d_nodes=budget.nodes-before;
            if (finished!=n || state.aborted || Clock::now()>=hard) break;
            previous=std::move(latest);
            latest=std::move(round);
            state.d_depth=depth;
            Json scores=Json::object();
            for (size_t i=0;i<n;++i) scores[P::text(edges[order[i]].move)]=latest[i].cp;
            output["reviews"].push_back({{"depth",depth},{"scores",scores}});
        }
        auto winner=RootDecision::decide(previous,latest,cfg.margin);
        output["d_reason"]=winner?"stable_lead":previous.empty()?"insufficient_depth":"keep_visits";
        if (!latest.empty()) {
            std::vector<std::string> pv;
            for (Move m:latest[winner].pv) pv.push_back(P::text(m));
            output["pv"]=pv;
            output["bestmove"]=pv[0];
            output["score"]=latest[winner].cp;
            output["review_value"]=latest[winner].value;
            auto& chosen=edges[order[winner]];
            output["value"]=chosen.w/chosen.n;
            output["depth"]=state.d_depth.load();
        }
    }
    void halve() {
        auto& g=tree.gumbel;
        g.start(tree.root,cfg,rng,cfg.self && position.ply()<size_t(cfg.temperature_plies) && cfg.temperature>0);
        // Clock-only halving shares the remaining time between rounds.
        // Stop issuing tickets at each boundary, then drain in-flight work
        // against the move deadline before re-ranking the root.
        while (!cfg.simulations && !tree.stopped()) {
            auto k=g.active.size();
            int rounds=std::max(1,int(std::ceil(std::log2(k))));
            auto now=Clock::now();
            auto until=now+(tree.deadline-now)/rounds;
            dispatch(cfg.threads,[&](int){explore(until);});
            if (k>1) g.rank(tree.root,cfg,rounds==1?1:(k+1)/2);
        }
        while (!tree.stopped() && state.completed<cfg.simulations) {
            int k=int(g.active.size()),left=cfg.simulations-state.completed;
            int rounds=std::max(1,int(std::ceil(std::log2(k))));
            // Freeze the candidate set while workers are active. In-flight
            // reservations count toward balancing but never toward ranking.
            int quota=k==1?left:std::min(left,k*std::max(1,left/(k*rounds)));
            tree.limit=state.completed+quota;
            dispatch(std::min(cfg.threads,quota),[&](int){explore();});
            if (k>1) g.rank(tree.root,cfg,state.completed==cfg.simulations?1:(k+1)/2);
        }
        output["halving"]=g.rounds;
    }
    // A terminal reply is a proof of loss. Keep the original visit counts,
    // champion and PV statistics, and only replace the final move after the
    // alternative has passed a complete rules check within the deadline.
    size_t checked_choice(const std::vector<size_t>& order) {
        const std::string opponent=position.state().black?"1-0":"0-1";
        Json rejected=Json::array();
        for (size_t i:order) {
            if (tree.stopped()) break;
            auto p=position.fork();
            auto move=tree.root.edges[i].move;
            p.make(move);
            auto replies=p.legal();
            auto end=p.adjudicate(replies);
            bool lost=end.over() && end.score==opponent;
            std::string witness;
            if (!end.over()) for (auto reply:replies) {
                if (tree.stopped()) return order.front();
                p.make(reply);
                auto result=p.adjudicate(p.legal());
                p.unmake();
                if (result.over() && result.score==opponent) {
                    witness=P::text(reply);
                    lost=true;
                    break;
                }
            }
            if (!lost) {
                output["immediate_losses"]=std::move(rejected);
                return i;
            }
            rejected.push_back({{"move",P::text(move)},{"reply",witness}});
        }
        return order.front();
    }
    void decide() {
        auto& edges=tree.root.edges;
        std::vector<size_t> order;
        Json visits=Json::array();
        for (size_t i=0;i<edges.size();++i) {
            auto& e=edges[i];
            if (e.n) order.push_back(i);
            visits.push_back({{"move",P::text(e.move)},{"action",pv::action<P>(e.move,position.state().black)},
                {"n",e.n},{"w",e.w},{"i",e.i},{"prior",e.prior},{"pi",state.completed?double(e.n)/state.completed:0}});
        }
        std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return edges[a].n>edges[b].n;});
        output["visits"]=std::move(visits);
        if (state.aborted || order.empty()) return;
        // Root mean over real, committed visits, independent of temperature sampling.
        double sum=0,draws=0,remaining=0;
        for (auto& e:edges) {
            sum+=e.w;
            if (draws>=0) draws=e.draw_sum<0?-1:draws+e.draw_sum;
            if (remaining>=0) remaining=e.moves_sum<0?-1:remaining+e.moves_sum;
        }
        output["root_q"]=std::clamp(sum/state.completed.load(),-1.,1.);
        output["root_draw"]=draws<0?-1.:std::min(1.,draws/state.completed.load());
        if (tree.root.draw>=0 && draws>=0)
            output["searched"]["wdl"]=pv::Prediction::probabilities(sum/state.completed,draws/state.completed);
        if (tree.root.moves_left>=0 && remaining>=0)
            output["searched"]["moves_left"]=remaining/state.completed;
        auto choice=order.front();
        if (cfg.algorithm=="gumbel") {
            auto pi=Gumbel::policy(tree.root,cfg);
            for (size_t i=0;i<pi.size();++i) output["visits"][i]["pi"]=pi[i];
            auto winner=tree.gumbel.active.front();
            if (edges[winner].n) choice=winner;
        }
        output["champion"]=P::text(edges[choice].move);
        if (cfg.avoid_immediate_loss) choice=checked_choice(order);
        if (cfg.self && cfg.algorithm=="puct") choice=RootDecision::sample(edges,position.ply()<size_t(cfg.temperature_plies)?cfg.temperature:0.,rng,choice);
        auto& edge=edges[choice];
        double q=edge.w/edge.n;
        output["bestmove"]=P::text(edge.move);
        output["pv"]=line(edge);
        output["value"]=q;
        output["score"]=int(std::round((P::W==9?600:400)*std::atanh(std::clamp(q,-.999999,.999999))));
        output["d_reason"]=cfg.self?"sampled":cfg.avoid_immediate_loss && choice!=order.front()
                           ?"immediate_loss":"disabled";
        if (cfg.verify) review(order);
    }
public:
    SearchCoordinator(P& root,Budget& b,Progress& progress,const Dispatch& pool):
        position(root),budget(b),state(progress),cfg(state.config),dispatch(pool),rng(cfg.seed),
        hard(cfg.ms?b.start+std::chrono::milliseconds(cfg.ms):pv::Time::max()),
        tree(progress,cfg.ms && cfg.verify?b.start+std::chrono::microseconds(
            int64_t(cfg.ms*1000.*(1-cfg.reserve))):hard) {}

    Json run() {
        state.phase="exploring";
        output={{"plan",cfg.plan},{"reviews",Json::array()},{"visits",Json::array()},
            {"champion",""},{"bestmove",""},{"pv",Json::array()},{"depth",0},{"score",0},
            {"d_reason","not_run"},{"sample_valid",false}};
        auto moves=position.legal();
        auto end=position.adjudicate(moves);
        if (end.over()) {
            output["stop_reason"]=end.reason;
            output["score"]=terminal_score(end,position.state().black,0);
        } else if (cfg.minimax()) {
            Athenan<P>(position,tree).run(output,dispatch,budget);
            if (!state.completed && !cfg.self && !state.aborted && output["bestmove"]=="") {
                output["bestmove"]=P::text(moves.front());
                output["pv"]=Json::array({P::text(moves.front())});
            }
        } else {
            try {
                LeafEvaluator<P> eval(tree,budget);
                auto& root=tree.root;
                root.value=eval.expand(position,moves,++tree.serial,root.edges,root.draw,root.moves_left,&rng,&output);
                output["network_value"]=root.value;
                root.expanded=true;
                if (cfg.algorithm=="gumbel") halve();
                else {
                    do {
                        dispatch(cfg.threads,[&](int){ explore(); });
                    } while (tree.recycle());
                }
            } catch (Interrupted&) {
                if (!tree.stopped()) throw;
            }
            state.phase="draining";
            tree.accepting=false;
            if (!tree.clean()) throw std::logic_error("incomplete tree drain");
            state.phase="frozen";
            output["stop_reason"]=state.aborted?"cancelled":!cfg.recycle_tree && tree.full?"memory":
                                cfg.simulations && state.completed>=cfg.simulations?"simulations":"time";
            output["tree_bytes"]=std::max(tree.peak_bytes,tree.bytes);
            if (cfg.recycle_tree) output["tree_recycles"]=tree.recycles;
            decide();
            if (!state.completed && !cfg.self && !state.aborted) {
                output["bestmove"]=P::text(moves.front());
                output["pv"]=Json::array({P::text(moves.front())});
            }
        }
        state.phase="done";
        output.update(state.snapshot());
        output["sample_valid"]=cfg.self && !state.aborted && valid_sample(output);
        return std::move(output);
    }
};
} // namespace ca::mcts
