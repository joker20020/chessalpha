#pragma once
#include "../search/alpha_beta.hpp"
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
    std::mutex mutex;
    std::condition_variable done;
    unsigned state=CA_QUEUED;
    Report report;
    Task(const Board& board,Options opt,std::string request):
        root(board),budget{opt},id(std::move(request)) {}

    void cancel() {
        std::lock_guard lock(mutex);
        if (state>=CA_DONE) return;
        budget.cancelled=true;
        if (state==CA_QUEUED) {
            state=CA_CANCELLED;
            report.reason="cancelled";
            done.notify_all();
        }
    }
};

// One coordinator owns the queue's current job. A generation barrier separates
// iterations, so workers never wait on tasks submitted back to their own pool.
class Scheduler {
    std::mutex mutex;
    std::condition_variable incoming, wake, finished;
    std::deque<std::shared_ptr<Task>> queue;
    bool closing=false;
    int pending=0;
    unsigned long long generation=0;
    std::function<void(int)> work;
    std::exception_ptr error;
    std::vector<std::thread> workers;
    std::thread coordinator;

    void worker(int index) {
        std::unique_lock lock(mutex);
        unsigned long long seen=0;
        for (;;) {
            wake.wait(lock,[&]{return closing || generation!=seen;});
            if (closing) return;
            seen=generation;
            lock.unlock();
            std::exception_ptr failure;
            try { work(index); } catch (...) { failure=std::current_exception(); }
            lock.lock();
            if (failure) error=failure;
            if (--pending==0) finished.notify_one();
        }
    }

    void dispatch(std::function<void(int)> fn) {
        std::unique_lock lock(mutex);
        work=std::move(fn);
        error=nullptr;
        pending=int(workers.size());
        ++generation;
        wake.notify_all();
        finished.wait(lock,[&]{return !pending;});
        work={};
        if (error) std::rethrow_exception(error);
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
            task.report.score=evaluate(root);
        }
        for (int d=1;d<=b.opt.depth;++d) {
            if (d>1 && b.opt.time_ms && b.elapsed()>=b.opt.time_ms*9/10) return "time";
            std::atomic<size_t> next{0};
            dispatch([&](int index) {
                if (index>=b.opt.threads) return;
                try {
                    while (!b.stopped && !b.cancelled) {
                        auto n=next.fetch_add(1);
                        if (n>=order.size()) break;
                        auto i=order[n];
                        auto p=root;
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
            }
            if (b.opt.ordering)
                std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t c){return scores[a]>scores[c];});
        }
        return "depth";
    }

    void run() {
        for (;;) {
            std::shared_ptr<Task> task;
            {
                std::unique_lock lock(mutex);
                incoming.wait(lock,[&]{return closing || !queue.empty();});
                if (closing) return;
                task=queue.front();
                queue.pop_front();
            }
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
            try { reason=std::visit([&](auto& p){ return search(t,p); },t.root); }
            catch (...) { state=CA_FAILED; reason="internal"; }
            std::lock_guard lock(t.mutex);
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
        if (coordinator.joinable()) coordinator.join();
        for (auto& t:workers) t.join();
    }
public:
    explicit Scheduler(int threads) {
        try {
            workers.reserve(threads);
            for (int i=0;i<threads;++i) workers.emplace_back([this,i]{worker(i);});
            coordinator=std::thread([this]{run();});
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
