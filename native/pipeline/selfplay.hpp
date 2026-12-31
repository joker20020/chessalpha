#pragma once
#include "../runtime/scheduler.hpp"
#include "replay.hpp"
#ifndef _WIN32
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ca::replay {
struct Exclusive {
#ifdef _WIN32
    HANDLE handle;
    explicit Exclusive(const File& file):handle(CreateFileW(file.c_str(),GENERIC_WRITE,0,nullptr,
                                                OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr)) {
        if (handle==INVALID_HANDLE_VALUE) throw std::runtime_error("selfplay directory busy");
    }
    ~Exclusive(){ CloseHandle(handle); }
#else
    int fd;
    explicit Exclusive(const File& file):fd(open(file.c_str(),O_RDWR|O_CREAT,0600)) {
        if (fd<0 || flock(fd,LOCK_EX|LOCK_NB)) {
            if (fd>=0) close(fd);
            throw std::runtime_error("selfplay directory busy");
        }
    }
    ~Exclusive(){ close(fd); }
#endif
};
inline void publish(const File& file,const std::string& data) {
    auto tmp=file;
    tmp+=".tmp";
    std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
    out.write(data.data(),data.size());
    out.close();
    if (!out || bytes(tmp)!=data) throw std::runtime_error("selfplay write failed");
#ifdef _WIN32
    if (!MoveFileExW(tmp.c_str(),file.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("selfplay publish failed");
#else
    std::filesystem::rename(tmp,file);
#endif
}

struct Generation {
    File dir;
    Json meta;
    Json prior;
    mcts::Config cfg;
    pv::Service service;
    nnue::Model model;
    int games,active,max_plies,capacity;
    bool xq;

    Generation(Json j,int workers,pv::Service network,nnue::Model weights,Json batching):
        dir(nnue::utf8_path(j.at("output").get<std::string>())),model(std::move(weights)) {
        using namespace mcts;
        keys(j,"selfplay",{"schema","kind","request_id","output","variant","games","max_plies",
            "starts","rules","write_queue","parallel","mode","profile","bootstrap","limits","fusion","seed","rgsc",
            "simulations","threads","ab_nodes","cpuct","temperature","alpha","noise","virtual_loss",
            "tree_mb","exploration","temperature_plies","tt","pvs","lmr","ordering","quiescence",
            "tt_entries","q_depth","lmr_depth","lmr_after","lmr_reduction","nnue_int8"});
        require(!dir.empty() && !j.at("request_id").get<std::string>().empty(),"request_id or output");
        xq=j.at("variant")=="xiangqi";
        require(xq || j.at("variant")=="chess","variant");
        if (j.contains("rules")) require(j.at("rules")== (xq?Xiangqi::rules:Chess::rules),"rules");
        games=param(j,"games",1,1,100000);
        max_plies=param(j,"max_plies",320,1,2048);
        capacity=param(j,"write_queue",4,1,256);
        auto parallel=j.value("parallel",Json::object());
        active=param(parallel,"active_games",1,1,workers);
        require(active<=games,"active_games");
        parallel.erase("active_games");
        if (!parallel.contains("workers_per_tree") && !j.contains("threads"))
            parallel["workers_per_tree"]=workers/active;
        j["parallel"]=parallel;
        require(j.value("profile","selfplay")=="selfplay","selfplay profile");
        if (!j.contains("mode")) j["mode"]="hybrid";
        j["profile"]="selfplay";
        cfg=Config::parse(j,workers,bool(network));
        require(active*cfg.threads<=workers,"combined worker quota");
        if (!cfg.bootstrap) service=network;
        require(!cfg.ms,"selfplay requires a simulation budget without a clock");
        auto starts=j.value("starts",Json::array({"startpos"}));
        require(starts.is_array() && !starts.empty() && starts.size()<=1024,"starts");
        for (auto& fen:starts) {
            auto text=fen.get<std::string>();
            Board board=xq?Board(Xiangqi(text)):Board(Chess(text));
            std::visit([&](auto& p){
                require(!p.adjudicate(p.legal()).over(),"terminal start");
                fen=p.fen();
            },board);
        }
        meta={{"schema",1},{"encoding",1},{"generator","ca-selfplay-v1"},{"run",j.at("request_id")},
              {"variant",j.at("variant")},{"rules",xq?Xiangqi::rules:Chess::rules},
              {"model_id",model?model->id():"classical-v1"},{"policy_id",service?service->id():"bootstrap"},
              {"seed",cfg.seed},{"plan",cfg.plan},{"games",games},{"active_games",active},
              {"workers",workers},{"workers_per_tree",cfg.threads},{"batching",batching},
              {"write_queue",capacity},{"max_plies",max_plies},{"starts",starts}};
        if (j.contains("rgsc")) {
            auto& options=j.at("rgsc");
            keys(options,"rgsc",{"probability","temperature","capacity","alpha","buffer"});
            require(cfg.algorithm=="gumbel","RGSC requires Gumbel");
            int size=param(options,"capacity",100,1,1000);
            prior=options.value("buffer",Json::array());
            require(prior.is_array() && int(prior.size())<=size,"RGSC buffer");
            for (auto& e:prior) {
                keys(e,"rgsc.buffer",{"start","moves","regret"});
                require(std::find(starts.begin(),starts.end(),e.at("start"))!=starts.end() &&
                        e.at("regret")>=0 && e.at("regret")<=4 && e.at("moves").is_array() &&
                        !e.at("moves").empty() && e.at("moves").size()<=4096,"RGSC opening");
            }
            meta["rgsc"]={{"capacity",size},{"probability",param(options,"probability",.5,0.,1.)},
                {"temperature",param(options,"temperature",.1,.01,10.)},{"alpha",param(options,"alpha",.5,0.,1.)},
                {"prior_crc",checksum(prior.dump())}};
        }
    }
};

class Producer {
    Scheduler& pool;
    Task& parent;
    const Generation& gen;
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Json> queue;
    std::vector<int> todo;
    std::map<int,Json> committed;
    std::unique_ptr<rgsc::Buffer> buffer;
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::string error;
    int live=0,rows=0,truncated=0,reused=0;
    std::atomic<uint64_t> moves{0},simulations{0};
    std::vector<uint64_t> initial_rows;
    bool stopping() const { return failed || parent.budget.cancelled; }
    void fail(std::string message) {
        std::lock_guard lock(mutex);
        if (!failed.exchange(true)) error=std::move(message);
        changed.notify_all();
    }
    void progress() {
        std::lock_guard lock(parent.mutex);
        parent.detail={{"games",committed.size()},{"target",gen.games},{"reused",reused},
            {"rows",rows},{"truncated",truncated},{"moves",moves.load()},
            {"simulations",simulations.load()},{"policy_id",gen.meta["policy_id"]},
            {"model_id",gen.meta["model_id"]},{"active_games",gen.active},{"threads",gen.cfg.threads}};
        if (gen.service) {
            auto rows=gen.service->counts();
            for (size_t i=0;i<rows.size();++i) rows[i]-=initial_rows[i];
            parent.detail["inference_rows"]=rows;
        }
    }
    Json search(Board& board,int seed,mcts::Config& cfg) {
        cfg.seed=seed;
        cfg.plan["seed"]=seed;
        Options opt=cfg.search;
        opt.threads=cfg.threads;
        auto task=std::make_shared<Task>(std::visit([](auto& p)->Board{return p.fork();},board),opt,parent.id);
        task->progress=std::make_unique<mcts::Progress>(cfg,gen.service);
        pool.submit(task);
        std::unique_lock lock(task->mutex);
        while (task->state<CA_DONE) {
            if (stopping()) {
                lock.unlock();
                task->cancel();
                lock.lock();
            }
            task->done.wait_for(lock,std::chrono::milliseconds(10),[&]{return task->state>=CA_DONE;});
        }
        if (stopping()) throw Interrupted{};
        if (task->state!=CA_DONE || !task->detail.at("sample_valid").get<bool>() ||
            task->detail.at("policy_id")!=gen.meta["policy_id"] || task->evaluator!=gen.meta["model_id"].get<std::string>())
            throw std::runtime_error("unusable selfplay search: "+task->report.reason);
        return std::move(task->detail);
    }
    Json play(int index) {
        const auto& meta=gen.meta;
        auto& starts=meta.at("starts");
        Json opening=buffer?buffer->sample(seed_for(meta,index,-1)):Json(nullptr);
        bool restart=!opening.is_null();
        auto start=(restart?opening.at("start"):starts.at(index%starts.size())).get<std::string>();
        auto cfg=gen.cfg;
        if (buffer && !restart) cfg.candidate=std::make_shared<mcts::RegretCandidate>();
        Board board=gen.xq?Board(Xiangqi(start,gen.model)):Board(Chess(start,gen.model));
        if (restart) {
            auto& history=opening.at("moves");
            std::visit([&](auto& p){rgsc::restore(p,history);},board);
            // Preserve the absolute rules history but start the exploration
            // schedule at the first move of this continuation.
            cfg.temperature_plies+=int(history.size());
        }
        auto steps=Json::array();
        Result result;
        for (int ply=0;ply<gen.max_plies;++ply) {
            if (stopping()) throw Interrupted{};
            int seed=seed_for(meta,index,ply);
            auto report=search(board,seed,cfg);
            Json visits=Json::array();
            for (auto& e:report.at("visits")) if (e.at("n")>0)
                visits.push_back({e.at("action"),e.at("n")});
            auto best=report.at("bestmove").get<std::string>();
            std::visit([&](auto& p) {
                using P=std::decay_t<decltype(p)>;
                for (auto m:p.legal()) if (P::text(m)==best) {
                    steps.push_back({{"move",best},{"action",pv::action<P>(m,p.state().black)},
                        {"black",p.state().black},{"seed",seed},{"visits",std::move(visits)},
                        {"simulations",report.at("simulations")},{"root",report.at("network_value")},
                        {"q",report.at("root_q")},{"draw",report.at("root_draw")},
                        {"b_triggers",report.at("b_triggers")},{"d_nodes",report.at("d_nodes")},
                        {"in_flight",report.at("in_flight")}});
                    if (gen.cfg.algorithm!="puct") {
                        auto& step=steps.back();
                        if (buffer) step["selected_q"]=report.at("value");
                        if (gen.cfg.algorithm=="rcas") step["rcas"]=report.at("rcas");
                        step["policy"]=Json::array();
                        for (auto& e:report.at("visits"))
                            step["policy"].push_back({e.at("action"),e.at("pi")});
                        if (gen.cfg.minimax()) {
                            step["main_expansions"]=report.at("simulations").get<int>()-
                                (report.at("ubfm_expansions")>0?report.at("descent_expansions").get<int>():0);
                            if (report.contains("tree_samples")) step["tree_samples"]=report.at("tree_samples");
                        }
                    }
                    p.make(m);
                    result=p.adjudicate(p.legal());
                    return;
                }
                throw std::logic_error("illegal selfplay move");
            },board);
            ++moves;
            simulations+=report.at("simulations").get<uint64_t>();
            if (result.over()) break;
        }
        int z=result.score=="1-0"?1:result.score=="0-1"?-1:0;
        for (auto& step:steps) {
            step["valid"]=result.over();
            step["z"]=step.at("black").get<bool>()?-z:z;
        }
        Json game={{"meta",meta},{"id",parent.id+"-"+std::to_string(index)},{"index",index},
                {"start",start},{"seed",seed_for(meta,index,0)},{"result",result.score},
                {"reason",result.over()?result.reason:"truncated"},{"steps",std::move(steps)},{"d_nodes",0}};
        if (buffer) game["rgsc"]=std::visit([&](auto& p){
            return rgsc::event<std::decay_t<decltype(p)>>(game.at("steps"),result.over(),opening,cfg.candidate.get());
        },board);
        return game;
    }
    void worker() {
        try {
            while (!stopping()) {
                auto k=next++;
                if (k>=todo.size()) break;
                auto game=play(todo[k]);
                if (buffer) buffer->record(game);
                std::unique_lock lock(mutex);
                changed.wait(lock,[&]{return stopping() || queue.size()<size_t(gen.capacity);});
                if (stopping()) break;
                queue.push_back(std::move(game));
                changed.notify_all();
            }
        } catch (Interrupted&) {
        } catch (const std::exception& e) { fail(e.what()); }
        catch (...) { fail("selfplay worker failed"); }
        std::lock_guard lock(mutex);
        --live;
        changed.notify_all();
    }
    void commit(int index,const std::string& data,bool write) {
        auto game=unpack(data);
        check(game.at("index")==index);
        if (gen.xq) decode<Xiangqi>(game,gen.meta);
        else decode<Chess>(game,gen.meta);
        if (write) publish(shard(gen.dir,index),data);
        else if (buffer) buffer->record(game);
        committed.emplace(index,entry(game,data));
        rows+=committed.at(index).at("rows").get<int>();
        truncated+=game.at("result")=="*";
        progress();
    }
    void write_game(Json game) {
        auto body=game.dump();
        uint32_t fields[]={uint32_t(body.size()),checksum(body)};
        std::string data="CAPV0001";
        data.append(reinterpret_cast<char*>(fields),sizeof fields);
        data+=body;
        commit(game.at("index").get<int>(),data,true);
    }
public:
    Producer(Scheduler& scheduler,Task& task,const Generation& g):pool(scheduler),parent(task),gen(g){}
    void run() {
        if (gen.meta.contains("rgsc")) buffer=std::make_unique<rgsc::Buffer>(gen.meta.at("rgsc"),gen.prior);
        if (gen.service) initial_rows=gen.service->counts();
        std::filesystem::create_directories(gen.dir);
        Exclusive guard(gen.dir/".writer");
        auto file=gen.dir/"generation.json";
        if (std::filesystem::exists(file)) check(Json::parse(bytes(file))==gen.meta);
        else publish(file,gen.meta.dump());
        for (int i=0;i<gen.games;++i) {
            if (stopping()) return;
            auto path=shard(gen.dir,i);
            if (!std::filesystem::exists(path)) todo.push_back(i);
            else { ++reused; commit(i,bytes(path),false); }
        }
        progress();
        std::vector<std::jthread> threads;
        try {
            for (int i=0;i<std::min(int(todo.size()),gen.active);++i) {
                std::lock_guard lock(mutex);
                threads.emplace_back([this]{worker();});
                ++live;
            }
            std::unique_lock lock(mutex);
            while (live || !queue.empty()) {
                changed.wait_for(lock,std::chrono::milliseconds(100),[&]{return !live || !queue.empty();});
                if (queue.empty()) {
                    lock.unlock();
                    progress();
                    lock.lock();
                    continue;
                }
                auto game=std::move(queue.front());
                queue.pop_front();
                changed.notify_all();
                lock.unlock();
                write_game(std::move(game));
                lock.lock();
            }
        } catch (...) { fail("selfplay output failed"); throw; }
        threads.clear();
        if (failed) throw std::runtime_error(error);
        auto games=Json::array();
        for (auto& [_,info]:committed) games.push_back(info);
        Json manifest={{"meta",gen.meta},{"games",games},{"rows",rows},{"truncated",truncated},
                       {"complete",int(committed.size())==gen.games}};
        if (buffer) manifest["rgsc_buffer"]=buffer->snapshot();
        publish(gen.dir/"manifest.json",manifest.dump());
        progress();
    }
};

inline void generate(Scheduler& scheduler,Task& task,const Generation& g) {
    std::string reason="complete";
    unsigned state=CA_DONE;
    try { Producer(scheduler,task,g).run(); }
    catch (const std::exception& e) {reason=e.what(); state=CA_FAILED;}
    catch (...) {reason="selfplay failed";state=CA_FAILED;}
    std::lock_guard lock(task.mutex);
    task.state=task.budget.cancelled?unsigned(CA_CANCELLED):state;
    task.report.reason=task.budget.cancelled?"cancelled":reason;
    task.report.elapsed=task.budget.elapsed();
    task.done.notify_all();
}
} // namespace ca::replay
