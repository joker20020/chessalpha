#pragma once
#include "onnx.hpp"
#include "../search/alpha_beta.hpp"
#include <condition_variable>
#include <deque>
#include <thread>
#include <stop_token>
#include <functional>

namespace ca::pv {
using Time=Clock::time_point;
struct Delivery {
    Prediction result;
    int batch=0;
    int64_t wait_us=0, inference_us=0;
    bool cross_game=false;
};
inline void validate(const Prediction& p,int count) {
    if (p.logits.size()!=size_t(count) || !std::isfinite(p.value) || std::abs(p.value)>1 ||
        !std::all_of(p.logits.begin(),p.logits.end(),[](float x){return std::isfinite(x);}))
        throw nnue::ModelError("invalid policy/value output");
}

// Each request owns all of its buffers. A device completion cannot address a
// tree, even after a cancelled task or a runtime/model switch.
class Batcher {
    struct Request {
        uint64_t generation,token;
        Input input;
        Time start,deadline;
        std::stop_token stop;
        bool play,auxiliary,done=false;
        std::exception_ptr error;
        Delivery delivery;
        bool expired() const { return stop.stop_requested() || Clock::now()>=deadline; }
    };
    using Ptr=std::shared_ptr<Request>;
    std::vector<std::shared_ptr<Backend>> models;
    std::vector<uint64_t> rows;
    size_t limit,capacity;
    std::chrono::microseconds delay;
    std::mutex mutex;
    std::condition_variable_any changed;
    std::deque<Ptr> queue;
    bool closing=false;
#ifdef CA_MCTS_TEST
    size_t waiting=0;
#endif
    std::vector<std::thread> workers;

    void loop(size_t device) {
        std::unique_lock lock(mutex);
        while (!closing) {
            changed.wait(lock,[&]{return closing || !queue.empty();});
            if (closing) break;
            while (!closing) {
                if (std::erase_if(queue,[](const Ptr& r){return r->expired();})) changed.notify_all();
                if (queue.empty() || queue.size()>=limit) break;
                auto due=queue.front()->start+delay;
                for (const auto& r:queue) due=std::min(due,r->deadline-std::chrono::microseconds(100));
                if (due<=Clock::now()) break;
                changed.wait_until(lock,due);
            }
            if (queue.empty() || closing) continue;
            std::vector<Ptr> selected;
            Batch batch;
            while (!queue.empty() && batch.size()<limit) {
                auto it=queue.begin();
                if (Clock::now()-(*it)->start<delay*2) {
                    auto fast=std::find_if(it,queue.end(),[](auto& r){return r->play;});
                    if (fast!=queue.end()) it=fast;
                }
                auto request=*it;
                queue.erase(it);
                if (request->expired()) continue;
                selected.push_back(request);
                batch.push_back(std::move(request->input));
            }
            changed.notify_all();
            if (batch.empty()) continue;
            lock.unlock();
            auto start=Clock::now();
            Predictions output;
            std::exception_ptr error;
            try {
                // Leaf batches never need root-only RCAS factors.
                bool auxiliary=std::any_of(selected.begin(),selected.end(),[](auto& r){return r->auxiliary;});
                output=models[device]->run(batch,auxiliary);
                if (output.size()!=batch.size()) throw nnue::ModelError("wrong batch size");
                for (size_t i=0;i<batch.size();++i) {
                    const auto size=batch[i].size();
                    const int actions=size==6*361?362:size==6*225?225:size==3840?4184:8100;
                    validate(output[i],actions);
                }
            } catch (...) { error=std::current_exception(); }
            auto end=Clock::now();
            lock.lock();
            if (!error) rows[device]+=batch.size();
            bool cross=std::any_of(selected.begin(),selected.end(),[&](auto& r){
                return r->generation!=selected.front()->generation;
            });
            for (size_t i=0;i<selected.size();++i) {
                auto& r=*selected[i];
                if (r.expired()) continue;
                r.error=error;
                if (!error) r.delivery={std::move(output[i]),int(batch.size()),
                    std::chrono::duration_cast<std::chrono::microseconds>(start-r.start).count(),
                    std::chrono::duration_cast<std::chrono::microseconds>(end-start).count(),cross};
                r.done=true;
            }
            changed.notify_all();
        }
    }
    void shutdown() {
        { std::lock_guard lock(mutex); closing=true; }
        changed.notify_all();
        for (auto& worker:workers) worker.join();
    }
public:
    Batcher(std::vector<std::shared_ptr<Backend>> backends,int maximum,int slots,int us):
        models(std::move(backends)),rows(models.size()),limit(maximum),capacity(slots),delay(us) {
        if (models.empty()) throw nnue::ModelError("missing inference backend");
        for (auto& m:models)
            if (m->id()!=models.front()->id()) throw nnue::ModelError("inconsistent inference weights");
        try {
            for (size_t i=0;i<models.size();++i) workers.emplace_back([this,i]{loop(i);});
        } catch (...) { shutdown(); throw; }
    }
    Batcher(std::shared_ptr<Backend> m,int maximum,int slots,int us):
        Batcher(std::vector<std::shared_ptr<Backend>>{std::move(m)},maximum,slots,us) {}
    ~Batcher() {shutdown();}
    std::vector<uint64_t> counts() {
        std::lock_guard lock(mutex);
        return rows;
    }
    std::string id() const {return models.front()->id();}
#ifdef CA_MCTS_TEST
    bool gate(size_t depth,size_t blocked) {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock,std::chrono::seconds(10),[&]{
            return queue.size()==depth && waiting==blocked;
        });
    }
#endif
    // Enqueue siblings together. Even when the queue is smaller than a
    // legal move list, device workers can drain it while the caller waits.
    std::vector<Delivery> siblings(Batch inputs,uint64_t generation,Time deadline,
                                   std::stop_token stop,bool play) {
        std::vector<Ptr> pending;
        std::stop_callback wake(stop,[this]{changed.notify_all();});
        std::unique_lock lock(mutex);
        auto wait=[&](auto ready) {
            if (deadline==Time::max()) changed.wait(lock,stop,ready);
            else changed.wait_until(lock,stop,deadline,ready);
            if (closing || stop.stop_requested() || Clock::now()>=deadline) throw Interrupted{};
        };
        for (auto& input:inputs) {
            wait([&]{return closing || queue.size()<capacity;});
            auto r=std::make_shared<Request>(Request{generation,pending.size(),std::move(input),
                                                Clock::now(),deadline,stop,play,false,false,{},{}});
            pending.push_back(r);
            queue.push_back(r);
            changed.notify_all();
        }
        std::vector<Delivery> results;
        for (auto& r:pending) {
            wait([&]{return closing || r->done;});
            if (r->error) std::rethrow_exception(r->error);
            results.push_back(std::move(r->delivery));
        }
        return results;
    }
    Delivery get(Input input,uint64_t generation,uint64_t token,Time deadline,
                 std::stop_token stop,bool play,bool auxiliary=false) {
        auto r=std::make_shared<Request>(Request{generation,token,std::move(input),Clock::now(),
                                                deadline,stop,play,auxiliary,false,{},{}});
        std::stop_callback wake(stop,[this]{changed.notify_all();});
        std::unique_lock lock(mutex);
        auto wait=[&](auto ready) {
            if (deadline==Time::max()) changed.wait(lock,stop,ready);
            else changed.wait_until(lock,stop,deadline,ready);
            if (closing || r->expired()) throw Interrupted{};
        };
#ifdef CA_MCTS_TEST
        ++waiting;
        changed.notify_all();
        try { wait([&]{return closing || queue.size()<capacity;}); }
        catch (...) { --waiting; changed.notify_all(); throw; }
        --waiting;
#else
        wait([&]{return closing || queue.size()<capacity;});
#endif
        queue.push_back(r);
        changed.notify_all();
        wait([&]{return closing || r->done;});
        if (r->error) std::rethrow_exception(r->error);
        return std::move(r->delivery);
    }
};
using Service=std::shared_ptr<Batcher>;
} // namespace ca::pv
