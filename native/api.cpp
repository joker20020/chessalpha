#define CA_BUILD_DLL
#include "include/chessalpha.h"
#include "core/position.hpp"
#include "inference/batcher.hpp"
#include "runtime/scheduler.hpp"
#include "pipeline/dataset.hpp"
#include "pipeline/notation.hpp"
#include "pipeline/selfplay.hpp"
#include "stones/search.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <variant>
#include <nlohmann/json.hpp>

using Json = nlohmann::json;
using Board = std::variant<ca::Chess,ca::Xiangqi>;

static Board fork_board(const Board& b) {
    return std::visit([](const auto& p)->Board { return p.fork(); },b);
}

struct ca_runtime {
    std::atomic<unsigned> games{0}, jobs{0}, datasets{0};
    ca::nnue::Model chess,xiangqi;
    ca::pv::Service policy[2],go,gomoku;
    Json batching=Json::object();
    ca::Scheduler scheduler;
    explicit ca_runtime(int threads):scheduler(threads) {}
};
struct ca_stones:ca::stones::Board {using Board::Board;};
struct ca_stone_tree:ca::stones::Search {using Search::Search;};
struct ca_dataset {
    ca_runtime* parent;
    std::variant<ca::Dataset,ca::replay::Reader> reader;
};
struct ca_job {
    ca_runtime* parent;
    std::shared_ptr<ca::Task> task;
    std::jthread generator{};
};
struct ca_game {
    ca_runtime* parent;
    Board board;
};

namespace {
thread_local char diagnostic[512]{};
struct ApiError { int status; const char* what; };

int fail(int status, const char* what) noexcept {
    std::snprintf(diagnostic,sizeof diagnostic,"%s",what);
    return status;
}

template<class F>
int protect(F action) noexcept {
    diagnostic[0]=0;
    try {
        action();
        return CA_OK;
    } catch (ApiError e) {
        return fail(e.status,e.what);
    } catch (const ca::nnue::ModelError& e) {
        return fail(CA_MODEL,e.what());
    } catch (const Json::exception&) {
        return fail(CA_INVALID,"invalid JSON or field type");
    } catch (const std::invalid_argument& e) {
        return fail(CA_INVALID,e.what());
    } catch (const std::logic_error& e) {
        return fail(CA_STATE,e.what());
    } catch (...) {
        return fail(CA_INTERNAL,"internal error in native engine");
    }
}

void require(bool ok,const char* msg) {
    if (!ok) throw ApiError{CA_INVALID,msg};
}

int limit(const Json& j,const char* name,int fallback,int low,int high=std::numeric_limits<int>::max()) {
    if (!j.contains(name)) return fallback;
    const auto& n=j.at(name);
    require(n.is_number_integer() && n>=low && n<=high,"invalid search limit");
    return n.get<int>();
}

Json parse(const char* raw, std::initializer_list<std::string_view> fields) {
    require(raw,"missing JSON");
    Json j=Json::parse(raw);
    require(j.is_object(),"expected JSON object");
    if (!j.contains("schema") || !j.at("schema").is_number_integer() || j.at("schema")!=1)
        throw ApiError{CA_BAD_VERSION,"expected schema 1"};
    for (const auto& entry : j.items()) {
        if (entry.key()!="schema")
            require(std::find(fields.begin(),fields.end(),entry.key())!=fields.end(),
                    "unknown configuration field");
    }
    return j;
}

void write_json(const Json& data, char* dst, uint64_t capacity, uint64_t* needed) {
    auto text=data.dump();
    *needed=text.size()+1;
    if (capacity<*needed) throw ApiError{CA_BUFFER_SMALL,"buffer too small"};
    std::memcpy(dst,text.c_str(),*needed);
}

template<class Pos>
Json snapshot(Pos& p) {
    auto moves=p.legal();
    auto result=p.adjudicate(moves);
    Json legal=Json::array();
    if (!result.over()) for (auto m : moves) legal.push_back(Pos::text(m));
    char hash[17];
    std::snprintf(hash,sizeof hash,"%016llx",static_cast<unsigned long long>(p.state().key));
    return {{"schema",1},{"variant",Pos::variant},{"rules",Pos::rules},
            {"model_id",p.model_id()},{"fen",p.fen()},{"turn",p.state().black?"b":"w"},{"in_check",p.state().check},
            {"hash",hash},{"ply",p.ply()},{"last_move",p.last_move()},
            {"legal_moves",std::move(legal)},{"result",result.score},{"reason",result.reason}};
}
} // namespace

extern "C" {
uint32_t CA_CALL ca_abi_version() { return CA_ABI_VERSION; }
const char* CA_CALL ca_last_error() { return diagnostic; }

int32_t CA_CALL ca_runtime_create(const char* raw,ca_runtime** out) {
    return protect([&] {
        require(out,"null output");
        *out=nullptr;
        auto j=parse(raw,{"threads","models","policies","ort","batch_size","queue_size","batch_us",
                          "inference_gpu","inference_gpus"});
        auto r=std::make_unique<ca_runtime>(limit(j,"threads",1,1));
        if (j.contains("models")) {
            require(j.at("models").is_object(),"expected model paths");
            for (auto& [name,path]:j.at("models").items()) {
                require(name=="chess" || name=="xiangqi","unknown model variant");
                (name=="chess"?r->chess:r->xiangqi)=
                    std::make_shared<ca::nnue::Network>(path.get<std::string>(),name=="xiangqi");
            }
        }
        if (j.contains("policies")) {
            require(j.at("policies").is_object(),"expected policy paths");
            int n=r->scheduler.capacity();
            r->batching={{"batch_size",limit(j,"batch_size",std::min(8,n),1)},
                {"queue_size",limit(j,"queue_size",64,1)},{"batch_us",limit(j,"batch_us",500,0)}};
            int gpu=limit(j,"inference_gpu",-1,-1);
            int devices=limit(j,"inference_gpus",1,1,gpu<0?1:std::numeric_limits<int>::max()-gpu);
            int batch=r->batching.at("batch_size").get<int>();
            // Preserve exact CPU manifests for interrupted jobs.
            if (gpu>=0) r->batching["inference_gpu"]=gpu;
            // Replica count is runtime placement, not part of the replay contract.
            // An interrupted generation may resume with fewer visible cards.
            for (auto& [name,path]:j.at("policies").items()) {
                require(name=="chess" || name=="xiangqi" || name=="go" || name=="gomoku","unknown policy variant");
                auto& service=name=="go"?r->go:name=="gomoku"?r->gomoku:r->policy[name=="xiangqi"];
                std::vector<std::shared_ptr<ca::pv::Backend>> models;
                for (int i=0;i<devices;++i)
                    models.push_back(std::make_shared<ca::pv::Onnx>(j.at("ort").get<std::string>(),
                                                        path.get<std::string>(),name,gpu+i,batch));
                service=std::make_shared<ca::pv::Batcher>(std::move(models),
                    batch,limit(j,"queue_size",64,1),
                    limit(j,"batch_us",500,0));
            }
        }
        *out=r.release();
    });
}

int32_t CA_CALL ca_runtime_destroy(ca_runtime* r) {
    return protect([&] {
        require(r,"null runtime");
        if (r->games || r->jobs || r->datasets) throw ApiError{CA_STATE,"close games, jobs and datasets before runtime"};
        delete r;
    });
}

int32_t CA_CALL ca_record_parse(ca_runtime* r,const char* raw,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(r && needed && (dst || !size),"invalid record arguments");
        auto j=parse(raw,{"variant","start","moves","result","pgn"});
        require(j.at("variant")=="chess" || j.at("variant")=="xiangqi","invalid variant");
        write_json(j.at("variant")=="chess"?ca::notation::parse<ca::Chess>(j):
                   ca::notation::parse<ca::Xiangqi>(j),dst,size,needed);
    });
}

int32_t CA_CALL ca_game_create(ca_runtime* r,const char* raw,ca_game** out) {
    return protect([&] {
        require(out,"null output");
        *out=nullptr;
        require(r,"null runtime");
        auto j=parse(raw,{"variant","rules","start","moves"});
        auto name=j.at("variant").get<std::string>();
        auto fen=j.value("start",std::string("startpos"));
        require(name=="chess" || name=="xiangqi","invalid variant");
        auto game=std::make_unique<ca_game>(r, name=="chess" ? Board(ca::Chess(fen,r->chess))
                                                           : Board(ca::Xiangqi(fen,r->xiangqi)));
        std::visit([&](auto& p) {
            require(j.value("rules",std::string(p.rules))==p.rules,"invalid rules for variant");
            if (j.contains("moves")) {
                require(j.at("moves").is_array(),"moves must be an array");
                for (const auto& m : j.at("moves")) p.play(m.template get<std::string>());
            }
        },game->board);
        ++r->games;
        *out=game.release();
    });
}

int32_t CA_CALL ca_game_destroy(ca_game* g) {
    return protect([&] {
        require(g,"null game");
        --g->parent->games;
        delete g;
    });
}

int32_t CA_CALL ca_game_play(ca_game* g,const char* move) {
    return protect([&] {
        require(g && move,"null game or move");
        std::visit([&](auto& p) { p.play(move); },g->board);
    });
}

int32_t CA_CALL ca_game_undo(ca_game* g) {
    return protect([&] {
        require(g,"null game");
        std::visit([](auto& p) { p.unmake(); },g->board);
    });
}

int32_t CA_CALL ca_game_snapshot(const ca_game* g,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && needed && (dst || !size),"invalid snapshot argument");
        auto copy=fork_board(g->board);
        write_json(std::visit([](auto& p){ return snapshot(p); }, copy),dst,size,needed);
    });
}

int32_t CA_CALL ca_game_evaluate(const ca_game* g,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && needed && (dst || !size),"invalid evaluation argument");
        std::visit([&](const auto& p) {
            Json data={{"indices",ca::nnue::indices(p)},{"model_id",p.model_id()}};
            if (p.has_network()) {
                std::array<float,3> fp32{},int8{};
                data["score"]=p.template explain_score<false>(fp32);
                data["int8_score"]=p.template explain_score<true>(int8);
                data["int8_backend"]=ca::nnue::Dense8::name();
                data["full"]=p.neural_score(true);
                data["acc_error"]=p.acc_error();
                auto [width,hidden,second]=p.network().dimensions();
                data["architecture"]={{"nnue_width",width},{"nnue_hidden",hidden},{"nnue_hidden2",second}};
                if (p.network().is_pika()) {
                    auto flags=p.network().options(),heads=p.network().head_count();
                    auto& arch=data["architecture"];
                    arch["nnue_pikafish"]=true;
                    arch["nnue_heads"]=heads;
                    unsigned bit=1;
                    for (auto name:{"nnue_material","nnue_threats","nnue_pairwise","nnue_dual",
                                    "nnue_skip","nnue_psqt","nnue_qat"}) {
                        arch[name]=bool(flags&bit);
                        bit<<=1;
                    }
                    auto rows=ca::nnue::pika::encode(p,flags,heads);
                    auto parts=[](const auto& s) {
                        return Json{{"network",s[0]},{"skip",s[1]},{"psqt",s[2]}};
                    };
                    auto end=ca::nnue::pika::slots(flags)-1;
                    auto relations=std::count_if(rows[0].begin()+32,rows[0].begin()+end,[](int id){return id>=0;});
                    data["breakdown"]={{"fp32",parts(fp32)},{"int8",parts(int8)},
                        {"head",rows[0][end]+1},{"relations",relations}};
                    for (int b=0;b<2;++b)
                        data["indices"][b]=std::span(rows[b]).first(ca::nnue::pika::slots(flags));
                }
            }
            write_json(data,dst,size,needed);
        },g->board);
    });
}

int32_t CA_CALL ca_game_encode(const ca_game* g,ca_tensor* out,uint32_t check_wins,
                               char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && out && needed && (dst || !size),"invalid encode argument");
        auto board=fork_board(g->board);
        std::visit([&](auto& p) {
            using P=std::decay_t<decltype(p)>;
            constexpr uint32_t channels=P::W==9?66:60;
            require(out->data && uintptr_t(out->data)%alignof(float)==0 && out->dtype==CA_F32 &&
                    out->rank==3 && out->shape[0]==channels && out->shape[1]==P::H &&
                    out->shape[2]==P::W && out->shape[3]==1 &&
                    out->byte_capacity>=sizeof(float)*channels*P::S,"invalid observation buffer");
            auto features=ca::pv::planes(p);
            std::copy(features.begin(),features.end(),static_cast<float*>(out->data));
            auto legal=p.legal();
            Json actions=Json::object(), wins=Json::array();
            if (!p.adjudicate(legal).over()) for (auto m:legal) {
                actions[P::text(m)]=ca::pv::action<P>(m,p.state().black);
                if (check_wins) {
                    p.make(m);
                    auto result=p.adjudicate(p.legal());
                    p.unmake();
                    if (result.over() && result.score==(p.state().black?"0-1":"1-0"))
                        wins.push_back(P::text(m));
                }
            }
            if (check_wins) write_json(Json::array({actions,wins}),dst,size,needed);
            else write_json(actions,dst,size,needed);
        },board);
    });
}

int32_t CA_CALL ca_stones_create(const char* raw,ca_stones** out) {
    return protect([&] {
        require(out,"null stone board");
        *out=nullptr;
        auto j=parse(raw,{"go","board","turn","passes"});
        *out=new ca_stones(j.at("go").get<bool>(),j.at("board").get<std::string>(),
                           limit(j,"turn",0,0,1),limit(j,"passes",0,0,2));
    });
}
int32_t CA_CALL ca_stones_destroy(ca_stones* b) {delete b;return CA_OK;}
int32_t CA_CALL ca_stones_move(ca_stones* b,int32_t move) {
    return protect([&] {
        require(b,"null stone board");
        if (move==-1) b->undo(); else b->play(move);
    });
}
int32_t CA_CALL ca_stones_read(const ca_stones* b,int32_t mode,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(b && needed && (dst || !size),"invalid stone board");
        Json data;
        if (mode==0) {
            std::string board(b->cells,'.');
            for (int i=0;i<b->cells;++i) if (b->at(i)>=0) board[i]=b->at(i)?'x':'X';
            data={{"board",board},{"turn",b->pos().turn?"b":"w"},{"passes",b->pos().passes},
                  {"result",!b->outcome?"*":b->outcome==1?"1-0":b->outcome==-1?"0-1":"1/2-1/2"},
                  {"reason",!b->outcome?"ongoing":b->go?"area":b->outcome==2?"full":"five"}};
            if (b->go && b->outcome) {
                auto& s=b->final_score;
                data["points"]={s.black,s.white};
                Json life={{"alive",Json::array()},{"dead",Json::array()},{"unsettled",Json::array()}};
                for (int i=0;i<b->cells;++i) if (b->at(i)>=0)
                    life[s.alive[i]?"alive":s.dead[i]?"dead":"unsettled"].push_back(b->text(i));
                data["life"]=std::move(life);
            }
        } else if (mode==1) {
            std::vector<double> scores;
            auto actions=b->actions(&scores);
            data=Json::array();
            for (size_t i=0;i<actions.size();++i) data.push_back({b->text(actions[i]),scores[i]});
        } else if (mode==2 || mode==3) {
            data=Json::array();
            if (!b->outcome) for (int i:b->forced(mode==3)) data.push_back(b->text(i));
        } else throw std::invalid_argument("invalid stone read");
        write_json(data,dst,size,needed);
    });
}
int32_t CA_CALL ca_stones_encode(const ca_stones* b,float* dst,uint64_t length) {
    return protect([&] {
        require(b && dst && length==uint64_t(6*b->cells),"invalid observation buffer");
        b->encode(dst,b->actions());
    });
}
int32_t CA_CALL ca_stone_tree_create(const ca_stones* b,const ca_runtime* runtime,const char* raw,
                                     ca_stone_tree** out) {
    return protect([&] {
        require(out,"null tree pointer");
        *out=nullptr;
        require(b && raw,"invalid stone tree");
        ca::pv::Service service;
        if (runtime) service=b->go?runtime->go:runtime->gomoku;
        *out=new ca_stone_tree(*b,Json::parse(raw),std::move(service));
    });
}
int32_t CA_CALL ca_stone_tree_destroy(ca_stone_tree* t) {delete t;return CA_OK;}
int32_t CA_CALL ca_stone_tree_run(ca_stone_tree* t) {
    return protect([&] {require(t,"null tree");t->run();});
}
int32_t CA_CALL ca_stone_tree_cancel(ca_stone_tree* t) {
    return protect([&] {require(t,"null tree");t->cancel();});
}
int32_t CA_CALL ca_stone_tree_inputs(const ca_stone_tree* t,float* out,uint64_t length,uint32_t* count) {
    return protect([&] {
        require(t && out && count,"invalid stone inputs");
        size_t stride=6*t->cells();
        require(length>=stride*t->pending.size(),"short observation buffer");
        for (auto& leaf:t->pending) {
            require(leaf.input.size()==stride,"no external observations");
            std::copy(leaf.input.begin(),leaf.input.end(),out);
            out+=stride;
        }
        *count=uint32_t(t->pending.size());
    });
}
int32_t CA_CALL ca_stone_tree_feed(ca_stone_tree* t,const double* values,uint64_t length,int32_t logits) {
    return protect([&] {require(t,"null tree");t->feed(values,length,logits!=0);});
}
int32_t CA_CALL ca_stone_tree_read(const ca_stone_tree* t,int32_t row,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(t && needed && (dst || !size),"invalid stone tree output");
        if (row==-1 || row==-2) write_json(t->report(row==-2),dst,size,needed);
        else {
            require(row>=0 && size_t(row)<t->pending.size(),"invalid leaf row");
            Json path=Json::array();
            for (auto* edge:t->pending[row].path) path.push_back(edge->action);
            write_json(path,dst,size,needed);
        }
    });
}

int32_t CA_CALL ca_placement_policy(const ca_runtime* r,const char* variant,const float* planes,
                                    uint64_t length,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(r && variant && planes && needed && (dst || !size),"invalid placement argument");
        std::string_view name(variant);
        require((name=="go" && length==6*361) || (name=="gomoku" && length==6*225),
                "incorrect placement input");
        auto service=name=="go"?r->go:r->gomoku;
        require(bool(service),"no placement policy");
        auto d=service->get(ca::pv::Input(planes,planes+length),0,0,ca::pv::Time::max(),{},true,true);
        auto& p=d.result;
        Json data={{"policy_id",service->id()},{"logits",p.logits},{"value",p.value}};
        if (p.draw>=0) {
            data["draw"]=p.draw;
            data["wdl"]=p.wdl();
        }
        if (!p.action_wdl.empty()) data["action_wdl"]=p.action_wdl;
        if (p.regret>=0) {
            data["rgsc"]={p.regret,p.rank};
            data["rgsc_ready"]=p.ranked;
        }
        if (p.moves_left>=0) data["moves_left"]=p.moves_left;
        write_json(data,dst,size,needed);
    });
}

int32_t CA_CALL ca_placement_batch(const ca_runtime* r,const char* variant,const float* planes,
                                   uint64_t length,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(r && variant && planes && needed && (dst || !size),"invalid placement batch");
        std::string_view name(variant);
        const uint64_t stride=name=="go"?6*361:name=="gomoku"?6*225:0;
        require(stride && length && length%stride==0 && length/stride<=64,"incorrect placement batch");
        auto service=name=="go"?r->go:r->gomoku;
        require(bool(service),"no placement policy");
        ca::pv::Batch inputs;
        for (uint64_t i=0;i<length;i+=stride)
            inputs.emplace_back(planes+i,planes+i+stride);
        auto rows=service->siblings(std::move(inputs),0,ca::pv::Time::max(),{},true);
        Json data=Json::array();
        for (auto& row:rows)
            data.push_back({{"logits",row.result.logits},{"value",row.result.value},{"batch",row.batch}});
        write_json(data,dst,size,needed);
    });
}

int32_t CA_CALL ca_game_policy(const ca_game* g,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && needed && (dst || !size),"invalid policy argument");
        auto board=fork_board(g->board);
        std::visit([&](auto& p) {
            using P=std::decay_t<decltype(p)>;
            auto input=ca::pv::planes(p);
            auto legal=p.legal();
            if (p.adjudicate(legal).over()) legal.clear();
            Json actions=Json::object();
            std::vector<int> ids;
            std::vector<int> mask(P::W==9?8100:4184);
            for (auto m:legal) {
                int id=ca::pv::action<P>(m,p.state().black);
                require(!mask.at(id) && ca::pv::decode<P>(id,p.state().black,legal)==m,"action collision");
                actions[P::text(m)]=id;
                mask[id]=1;
                ids.push_back(id);
            }
            Json data={{"planes",input},{"mask",mask},{"actions",actions}};
            if (auto service=g->parent->policy[P::W==9]) {
                auto d=service->get(std::move(input),0,0,ca::pv::Time::max(),{},true,true);
                data["policy_id"]=service->id();
                data["logits"]=d.result.logits;
                data["value"]=d.result.value;
                if (d.result.draw>=0) {
                    data["draw"]=d.result.draw;
                    data["wdl"]=d.result.wdl();
                }
                if (!d.result.rcas.empty()) data["rcas"]=d.result.rcas;
                if (d.result.regret>=0) {
                    data["rgsc"]={d.result.regret,d.result.rank};
                    data["rgsc_ready"]=d.result.ranked;
                }
                if (!d.result.action_wdl.empty()) {
                    Json outcomes=Json::object();
                    for (size_t i=0;i<ids.size();++i) {
                        auto t=d.result.action_wdl.data()+3*ids[i];
                        outcomes[P::text(legal[i])]={t[0],t[1],t[2]};
                    }
                    data["action_wdl"]=std::move(outcomes);
                }
                if (d.result.moves_left>=0) data["moves_left"]=d.result.moves_left;
                Json priors=Json::object();
                if (!ids.empty()) {
                    auto prob=ca::pv::softmax(d.result.logits,ids);
                    for (size_t i=0;i<ids.size();++i) priors[P::text(legal[i])]=prob[i];
                }
                data["priors"]=priors;
            }
            write_json(data,dst,size,needed);
        },board);
    });
}

int32_t CA_CALL ca_dataset_open(ca_runtime* r,const char* raw,ca_dataset** out) {
    return protect([&] {
        require(out,"null dataset output");
        *out=nullptr;
        require(r,"null runtime");
        auto j=parse(raw,{"path","variant","split","seed","beta","cursor","paths","capacity","shuffle_rows","pika"});
        require(j.at("seed").is_number_unsigned() && j.at("seed")<=UINT32_MAX,"invalid seed");
        if (j.contains("paths")) {
            require(!j.contains("path") && !j.contains("split") && !j.contains("beta") && !j.contains("pika"),"mixed dataset options");
            *out=new ca_dataset{r,ca::replay::Reader(j)};
        }
        else {
            require(!j.contains("capacity") && !j.contains("shuffle_rows"),"unexpected policy options");
            *out=new ca_dataset{r,ca::Dataset(j)};
        }
        ++r->datasets;
    });
}

int32_t CA_CALL ca_dataset_next(ca_dataset* d,ca_tensor* buffers,uint32_t count,uint32_t* rows) {
    return protect([&] {
        require(d && rows,"invalid dataset argument");
        *rows=0;
        *rows=std::visit([&](auto& reader){return reader.next(buffers,count);},d->reader);
        if (!*rows) throw ApiError{CA_END,"end of dataset"};
    });
}

int32_t CA_CALL ca_dataset_cursor(const ca_dataset* d,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(d && needed && (dst || !size),"invalid cursor argument");
        write_json(std::visit([](auto& reader){return reader.cursor();},d->reader),dst,size,needed);
    });
}

int32_t CA_CALL ca_dataset_close(ca_dataset* d) {
    return protect([&] {
        require(d,"null dataset");
        --d->parent->datasets;
        delete d;
    });
}

int32_t CA_CALL ca_job_submit(ca_runtime* r,const ca_game* g,const char* raw,ca_job** out) {
    return protect([&] {
        require(out,"null job output");
        *out=nullptr;
        require(r && raw,"invalid runtime or job");
        if (!g) {
            auto j=Json::parse(raw);
            require(j.at("schema")==1 && j.at("kind")=="selfplay","expected selfplay job");
            bool xq=j.at("variant")=="xiangqi";
            ca::replay::Generation spec(j,r->scheduler.capacity(),r->policy[xq],
                                        xq?r->xiangqi:r->chess,r->batching);
            auto task=std::make_shared<ca::Task>(Board(ca::Chess{}),ca::Options{},
                                                 j.at("request_id").get<std::string>());
            task->state=CA_RUNNING;
            task->report.reason="generating";
            auto job=std::make_unique<ca_job>(r,task);
            job->generator=std::jthread([r,task,spec=std::move(spec)]{
                ca::replay::generate(r->scheduler,*task,spec);
            });
            ++r->jobs;
            *out=job.release();
            return;
        }
        require(g->parent==r,"invalid game owner");
        auto j=parse(raw,{"kind","mode","request_id","depth","time_ms","nodes","threads","root_scores",
                          "tt","ordering","pvs","lmr","quiescence","moves","tt_entries","q_depth",
                          "lmr_depth","lmr_after","lmr_reduction","nnue_int8","profile","bootstrap",
                          "simulations","limits","ab_nodes","tree_mb","parallel","virtual_loss",
                          "fusion","exploration","seed","cpuct","temperature","temperature_plies","alpha","noise"});
        bool annotate=j.at("kind")=="annotate";
        require(annotate ? j.at("moves").is_array() && !j.contains("time_ms") && !j.contains("nodes")
                         : !j.contains("moves"),"invalid annotation options");
        auto policy=r->policy[g->board.index()];
        if (!j.contains("mode")) j["mode"]=!annotate && policy?"hybrid":"ab";
        bool ab=j.at("mode")=="ab";
        require((annotate && ab) || j.at("kind")=="search","invalid job kind");
        if (ab) {
            for (auto name:{"profile","bootstrap","simulations","limits","ab_nodes","tree_mb","parallel",
                            "virtual_loss","fusion","exploration","seed","cpuct","temperature","temperature_plies","alpha","noise"})
                require(!j.contains(name),"unexpected MCTS option for AB");
        } else require(!j.contains("nodes"),"use ab_nodes for hybrid");
        if (!annotate && !j.contains("nnue_int8") && j.value("profile","play")=="play" &&
            std::visit([](const auto& p){return p.has_network();},g->board))
            j["nnue_int8"]=true;
        auto opt=ca::mcts::alpha_beta(j);
        int max=r->scheduler.capacity();
        opt.threads=limit(j,"threads",max,1,max);
        opt.depth=limit(j,"depth",4,annotate?0:1,ca::MAX_PLY-1);
        opt.time_ms=limit(j,"time_ms",0,0,3600000);
        opt.max_nodes=limit(j,"nodes",0,0,2000000000);
        auto task=std::make_shared<ca::Task>(fork_board(g->board),opt,j.value("request_id",""));
        if (!ab) {
            auto plan=ca::mcts::Config::parse(j,max,bool(policy));
            task->budget.opt.threads=plan.threads;
            task->progress=std::make_unique<ca::mcts::Progress>(plan,plan.bootstrap?nullptr:policy);
        }
        task->annotate=annotate;
        if (j.contains("root_scores")) {
            require(ab && !annotate && j.at("root_scores").is_boolean(),"root_scores requires AB search");
            task->root_scores=j.at("root_scores").get<bool>();
        }
        if (annotate) task->moves=j.at("moves").get<std::vector<std::string>>();
        auto job=std::make_unique<ca_job>(r,task);
        r->scheduler.submit(task);
        ++r->jobs;
        *out=job.release();
    });
}

int32_t CA_CALL ca_job_poll(const ca_job* j,uint32_t* state,char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(j && state && needed && (dst || !size),"invalid poll arguments");
        auto& t=*j->task;
        std::lock_guard lock(t.mutex);
        auto& b=t.budget;
        auto& v=t.report;
        *state=t.state;
        Json report={{"schema",1},{"model_id",t.evaluator},{"request_id",t.id},{"depth",v.depth},{"score",v.score},
                    {"bestmove",v.pv.empty() ? "" : v.pv[0]},{"pv",v.pv},
                    {"elapsed_ms",t.state==CA_RUNNING ? b.elapsed() : v.elapsed},
                    {"nodes",b.nodes.load()},{"qnodes",b.quiet_nodes.load()},
                    {"tt_hits",b.hits.load()},{"reductions",b.reductions.load()},
                    {"threads",b.opt.threads},{"stop_reason",v.reason}};
        if (t.evaluator!="classical-v1")
            report["nnue_backend"]=b.opt.nnue_int8?ca::nnue::Dense8::name():"fp32";
        if (t.progress) {
            report.update(t.progress->snapshot());
            report.update(t.detail);
            if (t.state!=CA_DONE) {
                report["bestmove"]="";
                report["pv"]=Json::array();
                report["sample_valid"]=false;
                report["stop_reason"]=v.reason;
            }
        }
        if (j->generator.joinable()) report.update(t.detail);
        if (t.root_scores && t.state==CA_DONE) report.update(t.detail);
        if (t.annotate && t.state==CA_DONE) {
            report["scores"]=t.scores;
            report["inputs"]=t.inputs;
            report["result"]=t.final_result;
        }
        write_json(report,dst,size,needed);
    });
}

int32_t CA_CALL ca_job_cancel(ca_job* j) {
    return protect([&]{require(j,"null job"); j->task->cancel();});
}

int32_t CA_CALL ca_job_wait(ca_job* j,uint32_t ms) {
    return protect([&] {
        require(j,"null job");
        auto& t=*j->task;
        std::unique_lock lock(t.mutex);
        if (!t.done.wait_for(lock,std::chrono::milliseconds(ms),[&]{return t.state>=CA_DONE;}))
            throw ApiError{CA_TIMEOUT,"job not finished"};
    });
}

int32_t CA_CALL ca_job_destroy(ca_job* j) {
    return protect([&] {
        require(j,"null job");
        {
            std::lock_guard lock(j->task->mutex);
            if (j->task->state<CA_DONE) throw ApiError{CA_STATE,"job still active"};
        }
        --j->parent->jobs;
        delete j;
    });
}

int32_t CA_CALL ca_game_perft(const ca_game* g,uint32_t depth,uint32_t divide,
                             char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && needed && (dst || !size),"invalid perft argument");
        require(depth<=6 && divide<=1,"perft depth 0..6 and divide 0..1 required");
        auto copy=fork_board(g->board);
        std::visit([&](auto& p) {
            uint64_t nodes=0;
            Json counts=Json::object();
            if (!divide || depth==0) nodes=p.perft(depth);
            else for (auto m : p.legal()) {
                p.make(m);
                auto n=p.perft(depth-1);
                p.unmake();
                counts[p.text(m)]=n;
                nodes+=n;
            }
            write_json({{"depth",depth},{"nodes",nodes},{"divide",std::move(counts)}},
                       dst,size,needed);
        },copy);
    });
}
}
