#define CA_BUILD_DLL
#include "include/chessalpha.h"
#include "core/position.hpp"
#include <atomic>
#include <cstdio>
#include <cstring>
#include <memory>
#include <variant>
#include <nlohmann/json.hpp>

using Json = nlohmann::json;
using Board = std::variant<ca::Chess,ca::Xiangqi>;

struct ca_runtime {
    std::atomic<unsigned> games{0};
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
            {"fen",p.fen()},{"turn",p.state().black?"b":"w"},{"in_check",p.state().check},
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
        parse(raw,{});
        *out=new ca_runtime;
    });
}

int32_t CA_CALL ca_runtime_destroy(ca_runtime* r) {
    return protect([&] {
        require(r,"null runtime");
        if (r->games.load()) throw ApiError{CA_STATE,"close games before runtime"};
        delete r;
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
        auto game=std::make_unique<ca_game>(r, name=="chess" ? Board(ca::Chess(fen))
                                                           : Board(ca::Xiangqi(fen)));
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
        auto copy=g->board;
        write_json(std::visit([](auto& p){ return snapshot(p); }, copy),dst,size,needed);
    });
}

int32_t CA_CALL ca_game_perft(const ca_game* g,uint32_t depth,uint32_t divide,
                             char* dst,uint64_t size,uint64_t* needed) {
    return protect([&] {
        require(g && needed && (dst || !size),"invalid perft argument");
        require(depth<=6 && divide<=1,"perft depth 0..6 and divide 0..1 required");
        auto copy=g->board;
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
