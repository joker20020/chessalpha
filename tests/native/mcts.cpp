#define CA_MCTS_TEST
#include "runtime/scheduler.hpp"
#include <future>
#include <iostream>
#include <latch>

using namespace ca;
using namespace ca::mcts;
using namespace std::chrono_literals;
#define CHECK(x) do { if (!(x)) throw std::runtime_error("line "+std::to_string(__LINE__)+": " #x); } while(false)

struct Fixed:pv::Backend {
    std::atomic<int> calls{0},aux_calls{0};
    std::function<void(int)> before;
    bool invalid=false;
    std::string id() const override {return "fixed";}
    pv::Predictions run(const pv::Batch& batch,bool auxiliary) override {
        if (auxiliary) ++aux_calls;
        int n=++calls;
        if (before) before(n);
        pv::Predictions results;
        for (auto& x:batch)
            results.push_back({std::vector<float>(x.size()==3840?4184:8100),invalid?NAN:.5f});
        return results;
    }
};

Config plan(int threads=1,int simulations=8) {
    return Config::parse({{"mode","hybrid"},{"threads",threads},{"simulations",simulations},
                         {"depth",2},{"ab_nodes",2048}},8,true);
}
template<class P>
std::shared_ptr<Task> make_job(P p,Config c,pv::Service service) {
    Options o;
    o.threads=c.threads;
    auto t=std::make_shared<Task>(Board(std::move(p)),o,"test");
    t->progress=std::make_unique<Progress>(c,service);
    return t;
}
void finish(Task& t,unsigned state=CA_DONE) {
    std::unique_lock lock(t.mutex);
    CHECK(t.done.wait_for(lock,30s,[&]{return t.state>=CA_DONE;}));
    CHECK(t.state==state);
    auto& p=*t.progress;
    CHECK(!p.tokens && !p.in_commit && !p.outstanding);
}

void shared_queue() {
    auto first=std::make_shared<Fixed>(),second=std::make_shared<Fixed>();
    std::promise<void> running,release;
    auto gate=release.get_future().share();
    std::atomic<int> started{0};
    first->before=second->before=[&](int) {
        if (++started==2) running.set_value();
        gate.wait_for(5s);
    };
    pv::Batcher batcher({first,second},1,2,0);
    auto submit=[&] { return batcher.get(pv::Input(3840),1,1,pv::Time::max(),{},false); };
    auto a=std::async(std::launch::async,submit),b=std::async(std::launch::async,submit);
    auto both=running.get_future().wait_for(3s);
    release.set_value();
    CHECK(both==std::future_status::ready);
    CHECK(a.get().result.value==.5 && b.get().result.value==.5);
    CHECK(batcher.counts()==std::vector<uint64_t>({1,1}));
}

void auxiliary_outputs() {
    auto model=std::make_shared<Fixed>();
    pv::Batcher batcher(model,4,8,0);
    batcher.get(pv::Input(5940),1,0,pv::Time::max(),{},false,true);
    CHECK(model->aux_calls==1);
    batcher.siblings(pv::Batch(4,pv::Input(5940)),1,pv::Time::max(),{},false);
    batcher.get(pv::Input(5940),2,0,pv::Time::max(),{},false);
    CHECK(model->aux_calls==1);
}

void statistics() {
    Stats e{4,0,2.};
    ++e.i;
    CHECK(std::abs(TreePolicy::q(e,1,e.i)-.2)<1e-9);
    auto other=e;
    e.commit(.8);
    other.release();
    CHECK(e.n==5 && !e.i && std::abs(e.w-2.8)<1e-9);
    CHECK(other.n==4 && !other.i && other.w==2.);
    Config cfg;
    cfg.moves_left_bonus=.03;
    std::vector<Edge> choices{{Move{},.5},{Move{},.5}};
    for (double value:{.8,-.8,0.}) {
        for (int i=0;i<2;++i) {
            auto& s=choices[i];
            s.n=1; s.w=value; s.moves_sum=i?10:40; s.draw_sum=i?.2:0;
        }
        CHECK(&TreePolicy::select(choices,cfg,value,25,.1,0)==&choices[value>0]);
    }
    cfg.draw_bias=.1;
    CHECK(&TreePolicy::select(choices,cfg,0,25,.1,0)==&choices[1]);
    CHECK(&TreePolicy::select(choices,cfg,0,25,.1,1)==&choices[0]);
    CHECK(&TreePolicy::select(choices,cfg,0,-1,-1,0)==&choices[0]);
    std::vector<Review> a(3),b(3);
    a[1].value=.3;
    b[1].value=.4;
    CHECK(RootDecision::decide(a,b,.25)==1);
    CHECK(RootDecision::decide({},b,.25)==0);
    a[1].value=.2;
    CHECK(RootDecision::decide(a,b,.25)==0);
    a.pop_back();
    CHECK(RootDecision::decide(a,b,.25)==0);
    a.resize(1);
    CHECK(RootDecision::decide(a,a,.25)==0);
    int next=4096;
    for (int f=0;f<8;++f) for (int t=0;t<8;++t) if (std::abs(f-t)<=1) {
        for (char piece:std::string_view("qrbn")) {
            CHECK(pv::action<Chess>({48+f,56+t,piece},false)==next);
            CHECK(pv::action<Chess>({8+f,t,piece},true)==next++);
        }
    }
    CHECK(next==4184);
}

template<class P>
void collision(Scheduler& pool,P only) {
    CHECK(only.legal().size()==1);
    auto fake=std::make_shared<Fixed>();
    auto service=std::make_shared<pv::Batcher>(fake,1,8,0);
    auto t=make_job(only,plan(8,8),service);
    std::latch collided(7);
    std::atomic<int> conflicts=0;
    // The first evaluator must see all other paths release their tickets.
    fake->before=[&](int call) {
        if (call==2) {
            collided.wait();
            CHECK(t->progress->outstanding==1 && t->progress->tokens==1);
        }
    };
    t->progress->hook=[&](Point step) {
        if (step==Point::Collision && ++conflicts<=7) collided.count_down();
        if (step==Point::Committed && t->progress->completed==1)
            CHECK(t->progress->requests>=2);
    };
    pool.submit(t);
    finish(*t);
    CHECK(conflicts>=7 && t->progress->completed==8);
    CHECK(t->detail["d_reason"]=="single_candidate");
    CHECK(fake->calls<=9);
}

template<class P>
void blend(Scheduler& pool) {
    // A high fixed value exercises the disagreement detector. Check a
    // complete one-ply evaluation against an independent AB search.
    auto fake=std::make_shared<Fixed>();
    auto service=std::make_shared<pv::Batcher>(fake,1,1,0);
    auto c=Config::parse({{"mode","hybrid"},{"profile","eval"},{"simulations",1},
        {"fusion",{{"leaf",{{"depth",1},{"nodes",10000},{"mix",.35}}}}}},1,true);
    auto t=make_job(P{},c,service);
    pool.submit(t);
    finish(*t);
    P child;
    child.make(child.legal().front());
    Budget budget;
    Line pv;
    auto engine=std::make_unique<Searcher>(budget);
    int cp=engine->negamax(child,1,0,-INF,INF,pv);
    CHECK(t->progress->used==1 && t->progress->max_depth==1);
    double expected=-(.65*.5+.35*normalized<P>(cp));
    CHECK(std::abs(t->detail["value"].template get<double>()-expected)<1e-7);
    c.leaf_nodes=1;
    auto partial=make_job(P{},c,service);
    pool.submit(partial);
    finish(*partial);
    CHECK(partial->progress->used==0 && partial->progress->b_nodes==1);
    CHECK(partial->detail["value"]==-.5);
}

template<class P>
void cancellation(Scheduler& pool) {
    for (Point target:{Point::Reserved,Point::Inference,Point::Tactical,Point::Admission,
                       Point::Admitted,Point::Review}) {
        auto fake=std::make_shared<Fixed>();
        auto service=std::make_shared<pv::Batcher>(fake,1,1,0);
        auto t=make_job(P{},plan(),service);
        std::atomic<bool> visited=false;
        t->progress->hook=[&](Point step) {
            if (step==target && !visited.exchange(true)) t->cancel();
        };
        pool.submit(t);
        finish(*t,CA_CANCELLED);
        CHECK(visited);
        int expected=target==Point::Review?8:target==Point::Admitted?1:0;
        CHECK(t->progress->completed==expected);
        CHECK(!t->detail.at("sample_valid").template get<bool>());
    }
    auto fake=std::make_shared<Fixed>();
    auto service=std::make_shared<pv::Batcher>(fake,1,4,0);
    fake->before=[](int n){ if (n==2) throw nnue::ModelError("injected"); };
    auto failed=make_job(P{},plan(4),service);
    pool.submit(failed);
    finish(*failed,CA_FAILED);
    CHECK(failed->progress->completed<8);
}

template<class P>
void late(Scheduler& pool) {
    std::latch entered(1),release(1);
    auto fake=std::make_shared<Fixed>();
    auto service=std::make_shared<pv::Batcher>(fake,1,1,0);
    fake->before=[&](int n){ if (n==2) {entered.count_down();release.wait();} };
    auto old=make_job(P{},plan(),service);
    pool.submit(old);
    entered.wait();
    old->cancel();
    finish(*old,CA_CANCELLED);
    auto generation=old->progress->generation;
    old.reset();
    P p;
    p.make(p.legal().front());
    auto next=make_job(p,plan(),service);
    pool.submit(next);
    CHECK(service->gate(1,0));
    auto blocked=make_job(P{},plan(),service);
    pool.submit(blocked);
    CHECK(service->gate(1,1));
    blocked->cancel();
    finish(*blocked,CA_CANCELLED);
    release.count_down();
    finish(*next);
    CHECK(next->progress->generation!=generation && next->progress->completed==8);
    p.play(next->detail["bestmove"].template get<std::string>());
}

template<class P>
void batches(Scheduler& pool) {
    auto fake=std::make_shared<Fixed>();
    auto service=std::make_shared<pv::Batcher>(fake,2,4,1000000);
    auto a=make_job(P{},plan(),service);
    pool.submit(a);
    CHECK(service->gate(1,0));
    a->cancel();
    finish(*a,CA_CANCELLED);
    auto b=make_job(P{},plan(),service),c=make_job(P{},plan(),service);
    pool.submit(b);
    pool.submit(c);
    finish(*b);
    finish(*c);
    CHECK(b->progress->cross && c->progress->cross);
    CHECK(b->detail["visits"]==c->detail["visits"]);
    CHECK(b->progress->requests==9 && c->progress->requests==9);
    auto broken=std::make_shared<Fixed>();
    broken->invalid=true;
    auto bad=std::make_shared<pv::Batcher>(broken,2,2,1000000);
    auto d=make_job(P{},plan(),bad),e=make_job(P{},plan(),bad);
    pool.submit(d);
    pool.submit(e);
    finish(*d,CA_FAILED);
    finish(*e,CA_FAILED);
    CHECK(broken->calls==1);
}

template<class P>
void samples(Scheduler& pool) {
    auto c=Config::parse({{"mode","hybrid"},{"profile","selfplay"},{"bootstrap",true},
                          {"simulations",8}},1,false);
    auto t=make_job(P{},c,nullptr);
    pool.submit(t);
    finish(*t);
    auto data=t->detail;
    CHECK(valid_sample(data));
    data["in_flight"]=1;
    CHECK(!valid_sample(data));
    data=t->detail;
    data["visits"][0]["i"]=1;
    CHECK(!valid_sample(data));
    data=t->detail;
    data["simulations"]=0;
    CHECK(!valid_sample(data));
}

template<class P>
void run(Scheduler& pool,P only) {
    blend<P>(pool);
    collision(pool,only);
    cancellation<P>(pool);
    late<P>(pool);
    batches<P>(pool);
    samples<P>(pool);
    std::cout<<P::variant<<" MCTS gates OK"<<std::endl;
}
int main() {
    shared_queue();
    auxiliary_outputs();
    statistics();
    Scheduler pool(8);
    run(pool,Chess("7k/8/6K1/8/8/8/8/7R b - - 0 1"));
    run(pool,Xiangqi("4k4/9/9/9/9/9/9/9/9/3K5 w - - 0 1"));
}
