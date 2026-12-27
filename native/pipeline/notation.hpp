#pragma once
#include "../inference/features.hpp"
#include <nlohmann/json.hpp>

namespace ca::notation {
using Json=nlohmann::json;

// Compare SAN to a legal move. The complete legal list supplies disambiguation,
// including pins, castling rights and en-passant legality.
inline bool san(const Chess& pos,Move move,std::string_view token) {
    if (move.castle) return token==(move.to>move.from?"O-O":"O-O-O");
    if (move.promotion) {
        if (token.size()<4 || token.back()!=type(move.promotion)) return false;
        token.remove_suffix(1);
        if (token.ends_with('=')) token.remove_suffix(1);
    }
    if (!token.ends_with(Chess::coord(move.to))) return false;
    token.remove_suffix(2);
    auto pc=type(pos.piece(move.from));
    if (pc!='P') {
        if (!token.starts_with(pc)) return false;
        token.remove_prefix(1);
    }
    bool capture=move.en_passant || pos.piece(move.to);
    if (capture!=token.ends_with('x')) return false;
    if (capture) token.remove_suffix(1);
    auto origin=Chess::coord(move.from);
    if (pc=='P') return capture ? token.size()==1 && token[0]==origin[0] : token.empty();
    return token.empty() || token==origin ||
           (token.size()==1 && (token[0]==origin[0] || token[0]==origin[1]));
}

template<class Pos>
Move resolve(const Pos& p,const std::vector<Move>& legal,std::string text,bool pgn) {
    if (pgn) {
        while (!text.empty() && std::string_view("+#?!").find(text.back())!=std::string_view::npos)
            text.pop_back();
        if constexpr(Pos::W==8) std::replace(text.begin(),text.end(),'0','O');
        else {
            if (text.size()==5 && text[2]=='-') text.erase(2,1);
            for (char& c:text) if (c>='A' && c<='I') c+='a'-'A';
        }
    }
    Move match{};
    int count=0;
    for (Move m:legal) {
        bool fits=Pos::text(m)==text;
        if constexpr(Pos::W==8) if (pgn && !fits) fits=san(p,m,text);
        if (fits) {match=m; ++count;}
    }
    if (count!=1) throw std::invalid_argument((count?"ambiguous move ":"illegal move ")+text.substr(0,40));
    return match;
}

template<class Pos>
Json parse(const Json& record) {
    Pos pos(record.value("start","startpos"));
    const auto& tokens=record.at("moves");
    const bool pgn=record.value("pgn",false);
    if (!tokens.is_array() || tokens.empty() || tokens.size()>2048)
        throw std::invalid_argument("expected 1..2048 moves");
    auto start=pos.fen();
    auto moves=Json::array();
    Json ending=nullptr;
    int pieces=0;
    for (int i=0;i<Pos::S;++i) pieces+=pos.piece(i)!=0;
    for (const auto& token:tokens) {
        auto legal=pos.legal();
        try {
            if (pos.adjudicate(legal).over()) throw std::invalid_argument("move after end");
            Move m=resolve(pos,legal,token.get<std::string>(),pgn);
            if (ending.is_null() && pieces<=(Pos::W==8?10:12) && !pos.state().check)
                ending={{"fen",pos.fen()},{"ply",moves.size()},{"pieces",pieces}};
            if (pos.piece(m.to) || m.en_passant) --pieces;
            moves.push_back(Pos::text(m));
            pos.make(m);
        } catch (const std::invalid_argument& err) {
            throw std::invalid_argument("ply "+std::to_string(moves.size()+1)+": "+err.what());
        }
    }
    auto final=pos.adjudicate(pos.legal());
    auto result=record.value("result","*");
    if (result=="*") result=final.score;
    if ((result!="*" && result!="1-0" && result!="0-1" && result!="1/2-1/2") ||
        (final.over() && result!=final.score))
        throw std::invalid_argument("result conflicts with position");
    return {{"variant",Pos::variant},{"rules",Pos::rules},{"start",start},{"moves",std::move(moves)},
            {"result",result},{"ending",ending}};
}
} // namespace ca::notation
