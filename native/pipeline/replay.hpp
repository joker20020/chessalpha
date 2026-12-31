#pragma once
#include "notation.hpp"
#include "regret.hpp"
#include "../search/fusion.hpp"
#include "../include/chessalpha.h"
#include <nlohmann/json.hpp>
#include <random>
#include <unordered_set>
#include <map>

namespace ca::replay {
using Json=nlohmann::json;
using File=std::filesystem::path;
inline void check(bool valid) {
    if (!valid) throw std::invalid_argument("invalid policy replay or incompatible manifest");
}
inline std::string bytes(const File& file) {
    std::ifstream f(file,std::ios::binary|std::ios::ate);
    auto n=f.tellg();
    check(n>0 && n<=64*1024*1024);
    std::string data(size_t(n),'\0');
    check(bool(f.seekg(0).read(data.data(),n)));
    return data;
}
inline uint32_t checksum(const std::string& data) {
    return nnue::crc32(data.data(),data.size());
}
inline Json unpack(const std::string& data) {
    check(data.size()>=16 && !data.compare(0,8,"CAPV0001"));
    uint32_t fields[2];
    std::memcpy(fields,data.data()+8,8);
    check(fields[0]==data.size()-16 && fields[1]==nnue::crc32(data.data()+16,fields[0]));
    return Json::parse(data.begin()+16,data.end());
}
inline Json entry(const Json& game,const std::string& data) {
    size_t extra=0;
    for (auto& step:game.at("steps")) if (step.contains("tree_samples")) extra+=step.at("tree_samples").size();
    Json info={{"id",game.at("id")},{"index",game.at("index")},{"rows",game.at("steps").size()+extra},
            {"result",game.at("result")},{"reason",game.at("reason")},
            {"bytes",data.size()},{"crc",checksum(data)}};
    if (game.at("meta").at("plan").at("fusion").at("tree").at("strategy")=="rcas") {
        size_t deep=0,audits=0,audited_changes=0,examples=0,changed=0,incomplete=0;
        // Augmented inverse-probability estimator over eligible positions.
        // Exclude zero-support, terminal and unfinished probes explicitly.
        size_t eligible=0,unsupported=0;
        double residual=0,prior_sum=0,weight=0,weight2=0;
        for (auto& step:game.at("steps")) {
            const auto& r=step.at("rcas");
            deep+=r.at("deep").get<bool>();
            audits+=r.at("audit").get<bool>();
            incomplete+=!r.at("complete").get<bool>();
            audited_changes+=r.at("audit").get<bool>() && r.value("changed",false);
            changed+=r.value("changed",false);
            examples+=r.contains("counterexample");
            if (!r.contains("targets") || r.at("forced").get<bool>()) continue;
            double prob=r.at("probability").get<double>();
            if (prob<=0) {++unsupported;continue;}
            ++eligible;
            double prior=r.value("predicted_gain",0.)*r.value("guidance",0.);
            prior_sum+=prior;
            if (r.at("deep").get<bool>()) {
                double w=1./prob;
                weight+=w;
                weight2+=w*w;
                residual+=w*(r.at("deep_gain").get<double>()-prior);
            }
        }
        extra+=examples;
        info["rows"]=game.at("steps").size()+extra;
        info["rcas"]={{"deep",deep},{"audits",audits},{"audited_changes",audited_changes},{"changed",changed},
                      {"counterexamples",examples},{"incomplete",incomplete}};
        if (eligible || unsupported) info["rcas"]["estimator"]={{"eligible",eligible},{"unsupported",unsupported},
            {"prior_sum",prior_sum},{"residual",residual},{"weight",weight},{"weight2",weight2}};
    }
    if (game.contains("rgsc")) info["rgsc"]=game.at("rgsc").at("source");
    if (extra) info["internal"]=extra;
    return info;
}
inline File shard(const File& dir,int index) {
    return dir/("game-"+std::to_string(index)+".capv");
}
inline int seed_for(const Json& meta,int index,int ply) {
    auto key=random_key(meta.at("seed").get<uint32_t>()^checksum(meta.at("run").get<std::string>()));
    return int(random_key(key^(uint64_t(index)<<32)^uint32_t(ply))&0x7fffffff);
}

struct Row {
    pv::Input input;
    std::vector<int> legal;
    std::vector<std::pair<int,float>> policy;
    float value,q=2,draw=-1,remaining=0,regret=-1;
    uint8_t valid;
    std::array<float,6> targets{-1,-1,-1,0,0,0};
    std::vector<int> replies;
};

// Validate both the stored supervision and the actual sequence of legal moves.
// Passing no destination verifies a recovered game without preparing tensors.
template<class P>
void decode(const Json& game,const Json& meta,std::vector<Row>* rows=nullptr) {
    int index=game.at("index").get<int>();
    const auto& steps=game.at("steps");
    auto result=game.at("result").get<std::string>();
    auto& tree=meta.at("plan").at("fusion").at("tree");
    auto route=tree.at("strategy").get<std::string>();
    bool minimax=route=="athenan" || route=="athenan_plus" || route=="rcas";
    check(minimax || route=="puct" || route=="gumbel");
    check(game.at("meta")==meta && meta.at("schema")==1 && meta.at("encoding")==1 &&
          meta.at("rules")==P::rules && meta.at("variant")==P::variant &&
          meta.at("plan").at("profile")=="selfplay" && (meta.at("plan").at("mode")=="hybrid" ||
           (meta.at("plan").at("mode")=="puct" && meta.at("plan").at("bootstrap")==false)) &&
          meta.at("plan").at("exploration")==true && meta.at("generator")=="ca-selfplay-v1" &&
          meta.at("plan").at("fusion").at("final").at("strategy")==mcts::selfplay_decision(route) &&
          meta.at("plan").at("fusion").at("leaf").at("strategy")==(meta.at("plan").at("mode")=="hybrid"?"tactical_leaf":"network") &&
          index>=0 && index<meta.at("games").get<int>() &&
          game.at("id")==meta.at("run").get<std::string>()+"-"+std::to_string(index) &&
          game.at("seed")==seed_for(meta,index,0) && steps.is_array() && !steps.empty() &&
          steps.size()<=meta.at("max_plies").get<size_t>() && game.at("d_nodes")==0);
    P p(game.at("start").get<std::string>());
    const auto& starts=meta.at("starts");
    check(starts.is_array() && !starts.empty() && game.contains("rgsc")==meta.contains("rgsc"));
    std::vector<double> regrets;
    bool restart=false;
    if (meta.contains("rgsc")) {
        check(route=="gumbel");
        regrets=rgsc::targets(steps,result!="*");
        auto& event=game.at("rgsc");
        auto source=event.at("source").get<std::string>();
        restart=source=="replay";
        if (restart) {
            check(std::find(starts.begin(),starts.end(),game.at("start"))!=starts.end() &&
                  event.at("regret")==regrets.front());
            rgsc::restore(p,event.at("moves"));
        } else if (source=="none") {
            check(!event.contains("regret") && (result=="*" || steps.size()==1));
        } else {
            auto& path=event.at("moves");
            check(result!="*" && path.is_array() && !path.empty());
            if (source=="tree") {
                check(!rgsc::on_line(steps,path) && event.at("regret")>=0 && event.at("regret")<=4);
                if (!rows) {
                    auto branch=p.fork();
                    rgsc::restore(branch,path);
                }
            } else check((source=="trajectory" || source=="bootstrap") &&
                         rgsc::on_line(steps,path) && event.at("regret")==regrets[path.size()]);
        }
    }
    if (!restart) check(game.at("start")==starts.at(index%starts.size()));
    for (size_t i=0;i<steps.size();++i) {
        auto& step=steps.at(i);
        auto legal=p.legal();
        bool black=p.state().black;
        check(!p.adjudicate(legal).over() && step.at("black")==black && step.at("in_flight")==0 &&
              step.at("d_nodes")==0 && step.at("valid")== (result!="*") &&
              step.at("seed")==seed_for(meta,index,int(i)) && step.at("visits").is_array() &&
              step.at("simulations").is_number_unsigned() && step.at("simulations")>0 &&
              step.at("simulations")<=meta.at("plan").at("simulations"));
        Row row;
        row.valid=result!="*";
        if (!regrets.empty()) row.regret=float(regrets[i]);
        row.value=(result=="1-0"?1.f:result=="0-1"?-1.f:0.f)*(black?-1.f:1.f);
        check(step.at("z")==row.value);
        if (row.valid) row.remaining=float(steps.size()-i);
        if (step.contains("q") || step.contains("draw")) {
            row.q=step.at("q").get<float>();
            row.draw=step.at("draw").get<float>();
            check(std::abs(row.q)<=1 && (row.draw==-1 || (row.draw>=0 &&
                  row.draw<=1 && std::abs(row.q)+row.draw<=1.00001f)));
        }
        for (auto m:legal) row.legal.push_back(pv::action<P>(m,black));
        std::unordered_set<int> unique;
        uint64_t sum=0;
        auto total=step.at("simulations").get<uint64_t>();
        if (minimax) {
            auto main=step.at("main_expansions").get<uint64_t>();
            check(main>0 && main<=total);
            // Each child is evaluated once at root expansion, then once
            // per additional main-tree expansion on its line.
            total=legal.size()+main-1;
        }
        for (auto& pair:step.at("visits")) {
            check(pair.is_array() && pair.size()==2 && pair[0].is_number_unsigned() &&
                  pair[0]<=(P::W==9?8099:4183) && pair[1].is_number_unsigned() &&
                  pair[1]>0 && pair[1]<=total);
            int action=pair[0].get<int>();
            auto visits=pair[1].get<uint64_t>();
            check(unique.insert(action).second &&
                  std::find(row.legal.begin(),row.legal.end(),action)!=row.legal.end());
            sum+=visits;
            row.policy.emplace_back(action,float(double(visits)/total));
        }
        auto action=step.at("action").get<int>();
        check(sum==total && unique.count(action));
        if (route!="puct") {
            auto& pi=step.at("policy");
            check(pi.is_array() && pi.size()==row.legal.size());
            double mass=0;
            row.policy.clear();
            for (size_t k=0;k<pi.size();++k) {
                auto& pair=pi.at(k);
                check(pair.is_array() && pair.size()==2 && pair.at(0)==row.legal[k]);
                auto weight=pair.at(1).get<double>();
                check(weight>=0 && weight<=1);
                mass+=weight;
                row.policy.emplace_back(row.legal[k],float(weight));
            }
            check(std::abs(mass-1)<1e-6);
        }
        check(step.contains("rcas")==(route=="rcas"));
        if (route=="rcas") {
            auto& r=step.at("rcas");
            check(r.at("deep").is_boolean() && r.at("audit").is_boolean() && r.at("complete").is_boolean());
            if (!r.at("deep").get<bool>()) check(step.at("simulations")==1 && !step.contains("tree_samples"));
            if (r.at("complete").get<bool>()) {
                double prob=r.at("probability").get<double>();
                check(prob>=0 && prob<=1 && (!r.at("audit").get<bool>() ||
                    (r.at("deep").get<bool>() && prob>0 && !r.at("alert").get<bool>())));
            }
            if (r.contains("targets")) {
                const auto& ids=r.at("targets");
                check(r.at("complete").get<bool>() && ids.is_array() && ids.size()==3);
                for (int j=0;j<3;++j)
                    check(ids[j].is_number_integer() && ids[j]>=(j==2?-1:0) && ids[j]<8100);
                int a=ids[0],b=ids[1],reply=ids[2];
                auto candidate=pv::decode<P>(a,black,legal);
                check(P::text(candidate)==r.at("proposal").get<std::string>() && (a!=b)==r.at("changed").get<bool>());
                pv::decode<P>(b,black,legal);
                if (reply>=0) {
                    auto branch=p.fork();
                    branch.make(candidate);
                    auto moves=branch.legal();
                    check(!branch.adjudicate(moves).over());
                    // Unlike the counterexample row, the query remains at the root.
                    check(P::text(pv::decode<P>(reply,black,moves))==r.at("reply").get<std::string>());
                    for (Move m:moves) row.replies.push_back(pv::action<P>(m,black));
                }
                bool reviewed=r.at("deep").get<bool>();
                double prob=r.at("probability").get<double>();
                bool alert=r.at("alert").get<bool>(),forced=r.at("forced").get<bool>();
                check(prob==(forced?0.:alert?1.:tree.at("rcas_audit").get<double>()) &&
                    reviewed==(alert || r.at("audit").get<bool>()) && (!reviewed || prob>0));
                double gain=reviewed?r.at("deep_gain").get<double>():0.;
                check(std::abs(gain)<=2);
                row.targets={float(a),float(b),float(reply),float(gain),reviewed?float(prob):0.f,
                    float(a!=b && r.at("gain")>0)};
            }
            if (r.contains("counterexample")) {
                // Replay the rejected move with its actual repetition history.
                // Only the tactical reply is supervised. Never attach the
                // played game's result or duration to this alternative branch.
                auto& pair=r.at("counterexample");
                check(r.at("complete").get<bool>() && r.at("changed").get<bool>() && r.at("gain")>0 &&
                      pair.is_array() && pair.size()==2 && pair[0].is_number_unsigned() &&
                      pair[1].is_number_unsigned() && pair[0]<8100 && pair[1]<8100);
                auto candidate=pv::decode<P>(pair[0].get<int>(),black,legal);
                check(P::text(candidate)==r.at("proposal").get<std::string>());
                auto branch=p.fork();
                branch.make(candidate);
                auto replies=branch.legal();
                check(!branch.adjudicate(replies).over());
                int response=pair[1].get<int>();
                check(P::text(pv::decode<P>(response,!black,replies))==r.at("reply").get<std::string>());
                if (rows) {
                    Row counter{};
                    counter.input=pv::planes(branch);
                    for (Move m:replies) counter.legal.push_back(pv::action<P>(m,!black));
                    counter.policy.emplace_back(response,1.f);
                    rows->push_back(std::move(counter));
                }
            }
        }
        if (step.contains("tree_samples")) {
            auto& samples=step.at("tree_samples");
            check(minimax && samples.is_array() && samples.size()<=16 && samples.size()<=tree.at("tree_samples"));
            for (auto& sample:samples) {
                check(sample.is_array() && sample.size()==3 && sample[0].is_array() &&
                      !sample[0].empty() && sample[0].size()<=64);
                auto branch=p.fork();
                for (auto& id:sample[0]) {
                    auto moves=branch.legal();
                    check(!branch.adjudicate(moves).over() && id.is_number_unsigned() && id<8100);
                    branch.make(pv::decode<P>(id.get<int>(),branch.state().black,moves));
                }
                auto moves=branch.legal();
                check(!branch.adjudicate(moves).over());
                Row internal{};
                internal.remaining=-1; // value-only, no observed outcome, policy or duration
                internal.q=sample[1].get<float>();
                internal.draw=sample[2].get<float>();
                check(std::abs(internal.q)<=1 && (internal.draw==-1 || (internal.draw>=0 &&
                      std::abs(internal.q)+internal.draw<=1.00001f)));
                if (rows) {
                    for (auto m:moves) internal.legal.push_back(pv::action<P>(m,branch.state().black));
                    internal.input=pv::planes(branch);
                    rows->push_back(std::move(internal));
                }
            }
        }
        auto move=pv::decode<P>(action,black,legal);
        check(step.at("move")==P::text(move));
        if (rows) {
            row.input=pv::planes(p);
            rows->push_back(std::move(row));
        }
        p.make(move);
    }
    auto end=p.adjudicate(p.legal());
    check(end.score==result && (end.over()?game.at("reason")==end.reason:
          game.at("reason")=="truncated" && steps.size()==meta.at("max_plies").get<size_t>()));
}

// Supervised game records have one observed action, never synthetic search
// statistics. Unknown outcomes still provide valid imitation targets.
template<class P>
void supervised(const File& file,const Json& info,std::vector<Row>& rows) {
    std::ifstream stream(file,std::ios::binary);
    auto length=info.at("bytes").get<size_t>();
    check(length>0 && length<1024*1024);
    std::string raw(length,'\0');
    check(bool(stream.seekg(info.at("offset").get<std::streamoff>()).read(raw.data(),length)));
    check(checksum(raw)==info.at("crc").get<uint32_t>());
    auto game=Json::parse(raw);
    auto& moves=game.at("moves");
    auto result=game.at("result").get<std::string>();
    check(game.at("variant")==P::variant && game.at("rules")==P::rules &&
          moves.is_array() && moves.size()==info.at("rows") && info.at("result")==result &&
          (result=="*" || result=="1-0" || result=="0-1" || result=="1/2-1/2"));
    P p(game.at("start").get<std::string>());
    float score=result=="1-0"?1.f:result=="0-1"?-1.f:0.f;
    size_t remaining=moves.size();
    const size_t first=rows.size();
    for (auto& token:moves) {
        auto legal=p.legal();
        check(!p.adjudicate(legal).over());
        auto move=notation::resolve(p,legal,token.get<std::string>(),false);
        bool black=p.state().black;
        Row row;
        row.input=pv::planes(p);
        for (Move m:legal) row.legal.push_back(pv::action<P>(m,black));
        row.policy.emplace_back(pv::action<P>(move,black),1.f);
        if constexpr(P::W==9) if (rows.size()>first) {
            auto& prev=rows.back();
            int proposal=prev.policy.front().first;
            prev.targets={float(proposal),float(proposal),float(pv::action<P>(move,!black)),0,0,0};
            for (Move m:legal) prev.replies.push_back(pv::action<P>(m,!black));
        }
        row.valid=result!="*";
        row.value=black?-score:score;
        if (row.valid) row.remaining=float(remaining--);
        rows.push_back(std::move(row));
        p.make(move);
    }
    auto end=p.adjudicate(p.legal());
    check(!end.over() || end.score==result);
}

class Reader {
    struct Item { File path; Json info; std::shared_ptr<const Json> meta; size_t skip=0; };
    std::vector<Item> items;
    std::vector<Row> cache;
    size_t position=0,offset=0,consumed=0,shuffle_rows=512;
    bool xq;
    std::mt19937 rng;
    Json signature;
    template<class T>
    void shuffle(std::vector<T>& values) {
        for (size_t n=values.size();n>1;--n) {
            constexpr uint64_t range=uint64_t(1)<<32;
            uint64_t draw;
            do { draw=rng(); } while (draw>=range-range%n);
            std::swap(values[n-1],values[draw%n]);
        }
    }
    bool available() {
        if (offset<cache.size()) return true;
        cache.clear();
        offset=0;
        while (position<items.size() && cache.size()<shuffle_rows) {
            const auto& item=items[position++];
            const auto before=cache.size();
            if (item.meta->value("source","")=="record-v1") {
                if (xq) supervised<Xiangqi>(item.path,item.info,cache);
                else supervised<Chess>(item.path,item.info,cache);
            } else {
                auto data=bytes(item.path);
                auto game=unpack(data);
                check(entry(game,data)==item.info);
                if (xq) decode<Xiangqi>(game,*item.meta,&cache);
                else decode<Chess>(game,*item.meta,&cache);
            }
            // Replay the full boundary game for rule and feature history, then
            // discard only the old positions outside the FIFO window.
            if (item.skip) cache.erase(cache.begin()+before,cache.begin()+before+item.skip);
        }
        shuffle(cache);
        return !cache.empty();
    }
public:
    explicit Reader(const Json& cfg):xq(cfg.at("variant")=="xiangqi"),rng(cfg.at("seed").get<uint32_t>()) {
        auto& paths=cfg.at("paths");
        check(paths.is_array() && !paths.empty() && (xq || cfg.at("variant")=="chess"));
        std::unordered_set<std::string> ids;
        signature={{"schema",1},{"seed",cfg.at("seed")},{"variant",cfg.at("variant")},{"manifests",Json::array()}};
        size_t total=0;
        for (auto& path:paths) {
            auto dir=nnue::utf8_path(path.get<std::string>());
            auto raw=bytes(dir/"manifest.json");
            auto manifest=Json::parse(raw);
            auto meta=std::make_shared<Json>(manifest.at("meta"));
            check(meta->at("variant")==cfg.at("variant") && meta->at("encoding")==1 &&
                  meta->at("rules")== (xq?Xiangqi::rules:Chess::rules) &&
                  manifest.at("complete")==true && manifest.at("games").is_array() &&
                  manifest.at("games").size()==meta->at("games").get<size_t>());
            signature["manifests"].push_back({meta->at("run"),checksum(raw)});
            size_t rows=0,truncated=0,index=0;
            for (auto& info:manifest.at("games")) {
                check(info.at("index")==index++ && info.at("rows").is_number_unsigned() &&
                      info.at("rows")>0 && info.at("rows")<=2048*18 &&
                      ids.insert(info.at("id").get<std::string>()).second);
                rows+=info.at("rows").get<size_t>();
                truncated+=info.at("result")=="*";
                auto file=meta->value("source","")=="record-v1"?dir/"games.jsonl":shard(dir,info.at("index").get<int>());
                items.push_back({file,info,meta});
            }
            total+=rows;
            check(manifest.at("rows")==rows && manifest.at("truncated")==truncated);
        }
        check(!items.empty());
        if (cfg.contains("shuffle_rows")) {
            check(cfg.at("shuffle_rows").is_number_unsigned() && cfg.at("shuffle_rows")>=1 &&
                  cfg.at("shuffle_rows")<=16384);
            shuffle_rows=cfg.at("shuffle_rows").get<size_t>();
            signature["shuffle_rows"]=shuffle_rows;
        }
        if (cfg.contains("capacity")) {
            check(cfg.at("capacity").is_number_unsigned());
            size_t cap=cfg.at("capacity").get<size_t>();
            signature["capacity"]=cap;
            if (cap && cap<total) {
                auto first=items.begin();
                while (total-first->info.at("rows").get<size_t>()>=cap) {
                    total-=first->info.at("rows").get<size_t>();
                    ++first;
                }
                first->skip=total-cap;
                items.erase(items.begin(),first);
            }
        }
        shuffle(items);
        if (cfg.contains("cursor")) {
            auto current=cfg.at("cursor");
            check(current.at("rows").is_number_unsigned());
            auto skip=current.at("rows").get<size_t>();
            current.erase("rows");
            check(current==signature);
            while (consumed<skip) {
                check(available());
                auto n=std::min(skip-consumed,cache.size()-offset);
                consumed+=n;
                offset+=n;
            }
        }
    }
    Json cursor() const {
        auto result=signature;
        result["rows"]=consumed;
        return result;
    }
    uint32_t next(ca_tensor* b,uint32_t count) {
        check(b && (count==5 || count==6 || (xq && count==8)));
        uint32_t n=b[0].shape[0],a=xq?8100:4184,c=xq?66:60,h=xq?10:8,w=xq?9:8;
        uint32_t extra_width=count>=6 && b[5].shape[1]==4 ? 4 : 3;
        uint32_t shapes[8][4]={{n,c,h,w},{n,a,1,1},{n,a,1,1},{n,1,1,1},{n,1,1,1},{n,extra_width,1,1},{n,6,1,1},{n,a,1,1}};
        uint32_t ranks[]={4,2,2,1,1,2,2,2},types[]={CA_F32,CA_U8,CA_F32,CA_F32,CA_U8,CA_F32,CA_F32,CA_U8};
        uintptr_t start[8],end[8];
        for (uint32_t i=0;i<count;++i) {
            auto unit=types[i]==CA_U8?1:4;
            uint64_t size=uint64_t(n)*shapes[i][1]*shapes[i][2]*shapes[i][3]*unit;
            start[i]=uintptr_t(b[i].data);
            end[i]=start[i]+size;
            check(n && start[i] && start[i]%unit==0 && end[i]>start[i] &&
                  b[i].byte_capacity>=size && b[i].dtype==types[i] && b[i].rank==ranks[i] &&
                  std::equal(shapes[i],shapes[i]+4,b[i].shape));
            for (uint32_t j=0;j<i;++j) check(end[j]<=start[i] || start[j]>=end[i]);
        }
        auto* input=static_cast<float*>(b[0].data);
        auto* mask=static_cast<uint8_t*>(b[1].data);
        auto* pi=static_cast<float*>(b[2].data);
        uint32_t written=0;
        while (written<n && available()) {
            auto& row=cache[offset++];
            input=std::copy(row.input.begin(),row.input.end(),input);
            std::fill_n(mask,a,0);
            std::fill_n(pi,a,0.f);
            for (int action:row.legal) mask[action]=1;
            for (auto [action,p]:row.policy) pi[action]=p;
            static_cast<float*>(b[3].data)[written]=row.value;
            static_cast<uint8_t*>(b[4].data)[written]=row.valid;
            if (count==8) {
                std::copy(row.targets.begin(),row.targets.end(),static_cast<float*>(b[6].data)+6*written);
                auto replies=static_cast<uint8_t*>(b[7].data)+size_t(a)*written;
                std::fill_n(replies,a,0);
                for (int id:row.replies) replies[id]=1;
            }
            if (count>=6) {
                auto* extra=static_cast<float*>(b[5].data)+extra_width*written;
                extra[0]=row.q;
                extra[1]=row.draw;
                extra[2]=row.remaining;
                if (extra_width==4) extra[3]=row.regret;
            }
            mask+=a;
            pi+=a;
            ++written;
            ++consumed;
        }
        return written;
    }
};
} // namespace ca::replay
