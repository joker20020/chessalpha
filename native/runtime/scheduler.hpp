#pragma once
#include "../search/hybrid.hpp"
#include "../include/chessalpha.h"
#include <condition_variable>
#include <functional>
#include <deque>
#include <mutex>
#include <thread>
#include <variant>
#include <memory>

namespace ca {
using Board=std::variant<Chess,Xiangqi>;
struct Report {
    int depth=0, score=0, elapsed=0;
    std::vector<std::string> pv;
    std::string reason="queued";
};

struct Task {
    Board root;
    Budget budget;
    std::string id;
    const std::string evaluator;
    bool annotate=false, root_scores=false;
    std::vector<std::string> moves;
    std::vector<int> scores;
    std::vector<Key> inputs;
    std::string final_result;
    std::mutex mutex;
    std::condition_variable done;
    unsigned state=CA_QUEUED;
    Report report;
    std::unique_ptr<mcts::Progress> progress;
    mcts::Json detail=mcts::Json::object();
    Task(Board board,Options opt,std::string request):
        root(std::move(board)),budget{opt},id(std::move(request)),
        evaluator(std::visit([](const auto& p){return p.model_id();},root)) {}

    void cancel() {
        std::lock_guard lock(mutex);
        if (state>=CA_DONE) return;
        budget.cancelled=true;
        if (progress) progress->cancel();
        if (state==CA_QUEUED) {
            state=CA_CANCELLED;
            report.reason="cancelled";
            done.notify_all();
        }
    }
};

// Coordinators reserve a complete per-tree quota before enqueueing work.
// They never occupy a search slot while waiting for the end of a round.
class Scheduler {
    struct Round {
        std::function<void(int)> work;
        int pending;
        std::exception_ptr error;
    };
    std::mutex mutex;
    std::condition_variable incoming,wake,finished;
    std::deque<std::shared_ptr<Task>> queue;
    std::vector<std::pair<Round*,int>> ready;
    bool closing=false;
    int available;
    std::vector<std::thread> workers,coordinators;

    void worker() {
        std::unique_lock lock(mutex);
        for (;;) {
            wake.wait(lock,[&]{return closing || !ready.empty();});
            if (closing) return;
            auto [round,index]=ready.back();
            ready.pop_back();
            lock.unlock();
            std::exception_ptr failure;
            try { round->work(index); } catch (...) { failure=std::current_exception(); }
            lock.lock();
            if (failure) round->error=failure;
            if (--round->pending==0) finished.notify_all();
        }
    }

    void dispatch(int count,std::function<void(int)> fn) {
        Round round{std::move(fn),count,{}};
        std::unique_lock lock(mutex);
        for (int i=0;i<count;++i) ready.emplace_back(&round,i);
        wake.notify_all();
        finished.wait(lock,[&]{return !round.pending;});
        if (round.error) std::rethrow_exception(round.error);
    }

    template<class Pos>
    std::string search(Task& task, Pos& root) {
        auto& b=task.budget;
        auto moves=root.legal();
        auto result=root.adjudicate(moves);
        if (result.over()) {
            std::lock_guard lock(task.mutex);
            task.report.score=terminal_score(result,root.state().black,0);
            return result.reason;
        }
        std::vector<std::unique_ptr<Searcher>> engines;
        for (int i=0;i<b.opt.threads;++i)
            engines.emplace_back(std::make_unique<Searcher>(b));
        std::vector<int> scores(moves.size());
        std::vector<Line> lines(moves.size());
        std::vector<size_t> order;
        for (size_t i=0;i<moves.size();++i) order.push_back(i);
        {
            std::lock_guard lock(task.mutex);
            task.report.pv={Pos::text(moves[0])};
            task.report.score=evaluate(root,b.opt.nnue_int8);
        }
        for (int d=1;d<=b.opt.depth;++d) {
            if (d>1 && b.opt.time_ms && b.elapsed()>=b.opt.time_ms*9/10) return "time";
            std::atomic<size_t> next{0};
            dispatch(b.opt.threads,[&](int index) {
                if (index>=b.opt.threads) return;
                try {
                    while (!b.stopped && !b.cancelled) {
                        auto n=next.fetch_add(1);
                        if (n>=order.size()) break;
                        auto i=order[n];
                        auto p=root.fork();
                        p.make(moves[i]);
                        scores[i]=-engines[index]->negamax(p,d-1,1,-INF,INF,lines[i]);
                    }
                } catch (Interrupted&) { b.stopped=true; }
            });
            if (b.cancelled) return "cancelled";
            if (b.stopped) return b.opt.max_nodes && b.nodes>=b.opt.max_nodes ?
                                  "nodes" : b.opt.time_ms && b.elapsed()>=b.opt.time_ms ? "time" : "stack";
            // Tie breaking always follows the canonical root order.
            auto best=std::max_element(scores.begin(),scores.end())-scores.begin();
            Report report{d,scores[best],b.elapsed(),{Pos::text(moves[best])},"searching"};
            for (auto m: lines[best]) report.pv.push_back(Pos::text(m));
            {
                std::lock_guard lock(task.mutex);
                task.report=std::move(report);
                if (task.root_scores) {
                    auto& values=task.detail["root_scores"];
                    for (size_t i=0;i<moves.size();++i)
                        values[Pos::text(moves[i])]=scores[i];
                }
            }
            if (b.opt.ordering)
                std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t c){return scores[a]>scores[c];});
        }
        return "depth";
    }

    template<class Pos>
    std::string annotate(Task& task,Pos& p) {
        // Only complete iterations are eligible as teacher labels.
        // Include the last position for FEN-only records and truncated games.
        // When games run in parallel, keep one TT per game and share the root
        // alpha bound across moves. No worker barrier per position or depth.
        auto& budget=task.budget;
        std::unique_ptr<Searcher> teacher;
        if (budget.opt.threads==1 && budget.opt.depth>=3)
            teacher=std::make_unique<Searcher>(budget);
        for (size_t i=0;;++i) {
            if (task.budget.cancelled) return "cancelled";
            auto outcome=p.adjudicate(p.legal());
            if (outcome.over() && i<task.moves.size())
                throw std::invalid_argument("moves after terminal position");
            if (!outcome.over()) {
                if (teacher) {
                    Line pv;
                    int score=0;
                    try {
                        for (int d=1;d<=budget.opt.depth;++d)
                            score=teacher->negamax(p,d,0,-INF,INF,pv);
                    } catch (Interrupted&) { return budget.cancelled?"cancelled":"stack"; }
                    std::lock_guard lock(task.mutex);
                    task.report.score=score;
                    task.report.depth=budget.opt.depth;
                } else if (task.budget.opt.depth>0) {
                    auto reason=search(task,p);
                    if (reason!="depth") return reason;
                }
                auto key=nnue::input_key(p);
                std::lock_guard lock(task.mutex);
                if (task.budget.opt.depth>0) task.scores.push_back(task.report.score);
                task.inputs.push_back(key);
            }
            if (i==task.moves.size()) {
                std::lock_guard lock(task.mutex);
                task.final_result=outcome.score;
                return "annotated";
            }
            p.play(task.moves[i]);
        }
    }

    void run() {
        for (;;) {
            std::shared_ptr<Task> task;
            {
                std::unique_lock lock(mutex);
                incoming.wait(lock,[&]{return closing || (!queue.empty() && queue.front()->budget.opt.threads<=available);});
                if (closing) return;
                task=queue.front();
                queue.pop_front();
                available-=task->budget.opt.threads;
                incoming.notify_all();
            }
            struct Quota {
                Scheduler& pool;
                int count;
                ~Quota() {
                    std::lock_guard lock(pool.mutex);
                    pool.available+=count;
                    pool.incoming.notify_all();
                }
            } quota{*this,task->budget.opt.threads};
            auto& t=*task;
            {
                std::lock_guard lock(t.mutex);
                if (t.state==CA_CANCELLED) continue;
                t.state=CA_RUNNING;
                t.report.reason="searching";
                t.budget.start=Clock::now();
            }
            std::string reason;
            unsigned state=CA_DONE;
            mcts::Json detail=mcts::Json::object();
            try {
                if (t.progress) {
                    mcts::Dispatch pool=[this](int count,auto fn){dispatch(count,std::move(fn));};
                    detail=std::visit([&](auto& p) {
                        return mcts::SearchCoordinator(p,t.budget,*t.progress,pool).run();
                    },t.root);
                    reason=detail.at("stop_reason").get<std::string>();
                } else reason=std::visit([&](auto& p){ return t.annotate ? annotate(t,p) : search(t,p); },t.root);
                if (t.annotate && reason!="annotated") state=CA_FAILED;
            }
            catch (const nnue::ModelError& e) { state=CA_FAILED; reason=e.what(); }
            catch (const std::invalid_argument&) { state=CA_FAILED; reason="invalid game record"; }
            catch (...) { state=CA_FAILED; reason="internal"; }
            std::lock_guard lock(t.mutex);
            if (t.progress) {
                t.detail=std::move(detail);
                t.progress->phase="done";
            }
            t.state=t.budget.cancelled ? unsigned(CA_CANCELLED) : state;
            t.report.reason=t.budget.cancelled ? "cancelled" : std::move(reason);
            if (t.state!=CA_DONE) t.report.pv.clear();
            t.report.elapsed=t.budget.elapsed();
            t.done.notify_all();
        }
    }
    void shutdown() {
        {
            std::lock_guard lock(mutex);
            closing=true;
        }
        incoming.notify_all();
        wake.notify_all();
        for (auto& t:coordinators) t.join();
        for (auto& t:workers) t.join();
    }
public:
    explicit Scheduler(int threads):available(threads) {
        try {
            workers.reserve(threads);
            ready.reserve(threads);
            coordinators.reserve(threads);
            for (int i=0;i<threads;++i) workers.emplace_back([this]{worker();});
            for (int i=0;i<threads;++i) coordinators.emplace_back([this]{run();});
        } catch (...) { shutdown(); throw; }
    }
    ~Scheduler() { shutdown(); }
    int capacity() const { return int(workers.size()); }
    void submit(std::shared_ptr<Task> t) {
        std::lock_guard lock(mutex);
        if (queue.size()>=128) throw std::logic_error("search queue full");
        queue.push_back(std::move(t));
        incoming.notify_one();
    }
};
} // namespace ca
