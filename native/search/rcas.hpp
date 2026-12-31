#pragma once
#include "tree.hpp"
#include <optional>

namespace ca::mcts::rcas {
// Packed ONNX factors. Both moves use the root player's coordinates.
// Only score legal replies, with a query conditioned on the proposed move.
struct Forecast {
    std::vector<float> factors;
    double risk=0,gain=0,per_request=0,guidance=0;
    std::optional<Move> reply;

    double feature(int channel,int action) const {
        return double(factors[channel*90+action/90])+factors[(channel+1)*90+action%90];
    }
    template<class P>
    void predict(Move move,bool black,const Line& replies,const Config& cfg,size_t actions) {
        int id=pv::action<P>(move,black);
        risk=1./(1.+std::exp(-feature(0,id)));
        gain=2*std::tanh(feature(2,id));
        guidance=cfg.rcas_guidance*factors.back();
        per_request=gain/(double(actions)*cfg.simulations);
        double best=-INFINITY;
        for (Move m:replies) {
            int response=pv::action<P>(m,black);
            double score=0;
            for (int i=0;i<4;i++) score+=feature(4+2*i,id)*feature(12+2*i,response);
            if (score>best) {best=score;reply=m;}
        }
    }
    int threshold(int base) const {
        // Scale the cost proxy to a 0.25 value gain per 1024 evaluations.
        double priority=.5*(risk+std::clamp(per_request*4096,0.,1.));
        double scaled=std::round(base*std::max(0.,1+guidance*(.25-1.35*priority)));
        return int(std::min(scaled,double(std::numeric_limits<int>::max())));
    }
};

// The controller operates on ordered actions and comparable scores from the
// current player's perspective. It never infers a proof from a heuristic score.
struct Gate {
    int gap=0;
    bool alert=false,audit=false;
    bool deepen() const {return alert || audit;}
    double probability=0;

    Gate(int regret,const Config& cfg,bool forced,int threshold):gap(regret) {
        alert=!forced && gap>=threshold;
        probability=forced?0.:alert?1.:cfg.self?cfg.rcas_audit:0.;
        // Do not perturb the temperature or internal-sample random streams.
        std::mt19937 random(uint32_t(cfg.seed)^0x6f2b75adu);
        audit=!alert && probability>0 && std::bernoulli_distribution(probability)(random);
    }
    size_t choose(size_t proposed,size_t challenger,int improvement,int margin,
                  bool proof,bool proposed_safe) const {
        if (proof || !proposed_safe || improvement>=margin) return challenger;
        return proposed;
    }
};

// Adapter for alternating, perfect-information games with a negamax probe.
// A future region/life-and-death probe can supply the same ordered evidence.
struct Evidence {
    int score=0;
    Line replies;
    bool terminal=false;
};
struct Screen {
    Forecast forecast;
    std::vector<Evidence> evidence;
    size_t proposal=0,best=0;
    std::optional<Gate> gate;
    bool complete() const {return gate.has_value();}

    template<class P>
    void inspect(P& start,const Line& moves,const std::vector<double>& prior,Tree& tree,Budget& budget) {
        const auto& cfg=tree.cfg;
        auto& state=tree.progress;
        Budget probe;
        probe.parent=&budget;
        probe.opt=cfg.search;
        probe.opt.lmr=false;
        probe.phase_limit=cfg.rcas_nodes;
        probe.deadline=tree.deadline;
        probe.abort=&state.aborted;
        // A single full-window root pass. Discard the entire comparison when
        // interrupted. The separate fork may be left at arbitrary depth.
        auto engine=std::make_unique<Searcher>(probe);
        auto board=start.fork();
        ++state.probes;
        evidence.resize(moves.size());
        bool black=start.state().black;
        if (!prior.empty()) proposal=std::max_element(prior.begin(),prior.end())-prior.begin();
        try {
            for (size_t i=0;i<moves.size();++i) {
                auto& e=evidence[i];
                board.make(moves[i]);
                auto replies=board.legal();
                e.terminal=board.adjudicate(replies).over();
                engine->reply_hint={};
                if (i==proposal && !forecast.factors.empty() && !e.terminal) {
                    forecast.predict<P>(moves[i],black,replies,cfg,moves.size());
                    if (cfg.rcas_guidance>0 && forecast.reply) engine->reply_hint=*forecast.reply;
                }
                e.score=-engine->negamax(board,cfg.rcas_depth-1,1,-INF,INF,e.replies);
                board.unmake();
                if (e.score>evidence[best].score) best=i;
            }
        } catch (Interrupted&) {
            ++state.skips;
            state.b_nodes+=probe.nodes.load();
            return;
        }
        state.b_nodes+=probe.nodes.load();
        ++state.used;
        state.max_depth=cfg.rcas_depth;
        if (prior.empty()) proposal=best;
        bool forced=moves.size()==1 || (evidence[best].terminal && evidence[best].score>0);
        gate.emplace(evidence[best].score-evidence[proposal].score,cfg,forced,forecast.threshold(cfg.rcas_gap));
    }
};
} // namespace ca::mcts::rcas
