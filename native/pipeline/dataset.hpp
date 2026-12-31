#pragma once
#include "../search/alpha_beta.hpp"
#include "../include/chessalpha.h"
#include <nlohmann/json.hpp>
#include <random>
#include <unordered_set>

namespace ca {
class Dataset {
    using Json=nlohmann::json;
    struct Sample { std::vector<int32_t> features; float target; };
    unsigned flags=0,heads=0,slots=32;
    std::ifstream file;
    Json header;
    std::vector<size_t> games;
    std::vector<Sample> samples;
    size_t next_game=0, row=0;
    uint64_t consumed=0;
    std::mt19937 rng;
    const Json config;
    bool xq;
    float beta;
    static void check(bool valid) {
        if (!valid) throw std::invalid_argument("invalid or incompatible training shard");
    }
    // Specify the shuffle so a cursor is portable between C++ standard libraries.
    template<class T>
    void shuffle(std::vector<T>& values) {
        for (size_t n=values.size();n>1;--n) {
            constexpr uint64_t range=uint64_t(1)<<32;
            uint64_t draw;
            do { draw=rng(); } while (draw>=range-range%n);
            std::swap(values[n-1],values[draw%n]);
        }
    }
    uint32_t u32() {
        uint32_t n;
        check(bool(file.read(reinterpret_cast<char*>(&n),4)));
        return n;
    }
    Json read(uint32_t size,uint32_t checksum) {
        check(size>0 && size<=64u*1024*1024);
        std::string bytes(size,'\0');
        check(bool(file.read(bytes.data(),size)) && nnue::crc32(bytes.data(),size)==checksum);
        return Json::parse(bytes);
    }

    template<class P>
    void replay(const Json& record) {
        P p(record.at("start").get<std::string>());
        const auto &moves=record.at("moves"), &keep=record.at("keep"),
                   &scores=record.at("scores"), &result=record.at("result");
        bool teacher=header.at("depth")!=0;
        check(moves.is_array() && keep.is_array() && scores.is_array() &&
              scores.size()==(teacher?keep.size():0) &&
              (result=="1-0" || result=="0-1" || result=="1/2-1/2" || result=="*"));
        for (size_t i=0;;++i) {
            if (i==moves.size()) {
                auto end=p.adjudicate(p.legal());
                check(keep.size()==i+!end.over() && (!end.over() || end.score==result.get<std::string>()));
                if (end.over()) break;
            }
            if (keep.at(i).get<bool>() && (teacher || result!="*")) {
                float z=result=="1-0"?1.f:(result=="0-1"?-1.f:0.f);
                if (p.state().black) z=-z;
                float t=z;
                if (teacher) {
                    check(scores.at(i).is_number_integer() &&
                          scores.at(i)>=-32000 && scores.at(i)<=32000);
                    int cp=scores.at(i).get<int>();
                    float value=std::tanh(cp/(xq?600.f:400.f));
                    t=result=="*" ? value : beta*value+(1-beta)*z;
                }
                Sample sample{{},t};
                sample.features.reserve(2*slots);
                auto append=[&](const auto& rows) {
                    for (auto& view:rows)
                        sample.features.insert(sample.features.end(),view.begin(),view.begin()+slots);
                };
                if (heads) append(nnue::pika::encode(p,flags,heads));
                else append(nnue::indices(p));
                samples.push_back(std::move(sample));
            }
            if (i==moves.size()) break;
            p.play(moves.at(i).get<std::string>());
        }
    }

    bool available() {
        while (row==samples.size() && next_game<games.size()) {
            samples.clear();
            row=0;
            // Shuffle small windows of complete games without keeping an epoch in RAM.
            for (int i=0;i<16 && next_game<games.size();++i) {
                auto& entry=header.at("games").at(games[next_game++]);
                file.seekg(entry.at("offset").get<std::streamoff>());
                auto size=u32();
                check(entry.at("size")==size);
                auto record=read(size,entry.at("crc").get<uint32_t>());
                auto before=samples.size();
                if (xq) replay<Xiangqi>(record);
                else replay<Chess>(record);
                check(samples.size()-before==entry.at("rows"));
            }
            shuffle(samples);
        }
        return row<samples.size();
    }
public:
    explicit Dataset(Json cfg):file(nnue::utf8_path(cfg.at("path").get<std::string>()),
                                  std::ios::binary),rng(cfg.at("seed").get<uint32_t>()),config(cfg),
                                  xq(cfg.at("variant")=="xiangqi"),beta(cfg.at("beta").get<float>()) {
        if (cfg.contains("pika")) {
            const auto& options=cfg.at("pika");
            check(options.at("flags").is_number_unsigned() && options.at("flags")<=nnue::pika::All &&
                  options.at("heads").is_number_unsigned() && options.at("heads")>=1 && options.at("heads")<=16);
            flags=options.at("flags");
            heads=options.at("heads");
            slots=nnue::pika::slots(flags);
        }
        char magic[8];
        check(file.read(magic,8) && !std::memcmp(magic,"CADATA1\0",8));
        auto size=u32();
        header=read(size,u32());
        check(header.at("schema")==1 && header.at("encoding")==nnue::Encoding &&
              header.at("variant")==cfg.at("variant") &&
              header.at("variant")== (xq?"xiangqi":"chess") &&
              header.at("rules")== (xq?Xiangqi::rules:Chess::rules) &&
              header.at("id").is_string() && header.at("depth").is_number_unsigned() &&
              header.at("depth")<MAX_PLY && (header.at("depth")==0 || header.at("teacher").is_string()) &&
              header.at("games").is_array() && beta>=0 && beta<=1 &&
              (cfg.at("split")=="train" || cfg.at("split")=="valid"));
        uint64_t offset=16+size;
        std::unordered_set<std::string> ids;
        size_t i=0;
        for (auto& e:header.at("games")) {
            check(ids.insert(e.at("id").get<std::string>()).second);
            check(e.at("offset")==offset-16-size && e.at("size").is_number_unsigned() &&
                  e.at("size")<=64*1024*1024 && (e.at("split")=="train" || e.at("split")=="valid"));
            e["offset"]=offset;
            offset+=4+e.at("size").get<uint64_t>();
            if (e.at("split")==cfg.at("split")) games.push_back(i);
            ++i;
        }
        file.seekg(0,std::ios::end);
        check(file.tellg()==std::streamoff(offset) && header.at("body_size")==offset-16-size);
        shuffle(games);
        if (cfg.contains("cursor")) {
            auto c=cfg.at("cursor");
            check(c.at("rows").is_number_unsigned());
            auto skip=c.at("rows").get<uint64_t>();
            c["rows"]=0;
            check(c==cursor());
            while (consumed<skip) {
                check(available());
                auto n=std::min<uint64_t>(skip-consumed,samples.size()-row);
                consumed+=n;
                row+=n;
            }
        }
    }
    Json cursor() const {
        Json result={{"schema",1},{"id",header.at("id")},{"split",config.at("split")},
                {"seed",config.at("seed")},{"beta",beta},{"rows",consumed}};
        if (heads) result["pika"]=config.at("pika");
        return result;
    }
    uint32_t next(ca_tensor* buffers,uint32_t count) {
        if (!buffers || count!=2) throw std::invalid_argument("expected indices and targets");
        uint32_t n=buffers[0].shape[0];
        for (int i=0;i<2;++i) {
            auto& b=buffers[i];
            if (!n || !b.data || uintptr_t(b.data)%4 || b.dtype!=(i?CA_F32:CA_I32) ||
                b.rank!=(i?1u:3u) || b.shape[0]!=n || b.shape[1]!=(i?1u:2u) ||
                b.shape[2]!=(i?1u:slots) || b.shape[3]!=1 ||
                b.byte_capacity<uint64_t(n)*(i?4:8*slots))
                throw std::invalid_argument("invalid NNUE batch buffer");
        }
        auto a=uintptr_t(buffers[0].data), b=uintptr_t(buffers[1].data);
        if ((a<=b && b-a<uint64_t(n)*8*slots) || (a>b && a-b<uint64_t(n)*4))
            throw std::invalid_argument("overlapping NNUE buffers");
        auto indices=static_cast<int32_t*>(buffers[0].data);
        auto targets=static_cast<float*>(buffers[1].data);
        uint32_t written=0;
        while (written<n && available()) {
            const auto& s=samples[row++];
            indices=std::copy(s.features.begin(),s.features.end(),indices);
            targets[written++]=s.target;
            ++consumed;
        }
        return written;
    }
};
} // namespace ca
