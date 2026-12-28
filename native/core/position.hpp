#pragma once
#include "../inference/nnue.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ca {

using Key = std::uint64_t;
struct Move {
    int from, to;
    char promotion = 0;
    bool en_passant = false, castle = false;
    bool operator==(const Move&) const = default;
};
struct Result {
    std::string score = "*", reason = "ongoing";
    bool over() const { return score != "*"; }
};
struct State {
    bool black = false;
    int rights = 0, ep = -1;
    std::uint64_t half = 0, full = 1;
    std::array<int, 2> king{-1, -1};
    Key key = 0;
    bool check = false;
    bool operator==(const State&) const = default;
};
struct Undo {
    State before;
    Move move;
    char piece, captured;
    bool operator==(const Undo&) const = default;
};

constexpr char type(char c) { return c >= 'a' ? c - 32 : c; }
constexpr bool dark(char c) { return c >= 'a'; }
constexpr char side(char c, bool black) { return black ? c + 32 : c; }

constexpr Key random_key(Key n) {
    n += 0x9e3779b97f4a7c15ULL;
    n = (n ^ (n >> 30)) * 0xbf58476d1ce4e5b9ULL;
    n = (n ^ (n >> 27)) * 0x94d049bb133111ebULL;
    return n ^ (n >> 31);
}
constexpr Key piece_key(int sq, char pc) {
    return pc ? random_key(256 + sq * 128 + pc) : 0;
}
struct Dir { int x, y; };
constexpr Dir rays[] = {{1,0},{-1,0},{0,1},{0,-1},{1,1},{1,-1},{-1,1},{-1,-1}};
constexpr Dir jumps[] = {{1,2},{-1,2},{1,-2},{-1,-2},{2,1},{2,-1},{-2,1},{-2,-1}};

template<bool X>
class Position {
public:
    static constexpr int W = X ? 9 : 8, H = X ? 10 : 8, S = W*H;
    static constexpr char base = X ? '0' : '1';
    static constexpr const char* variant = X ? "xiangqi" : "chess";
    static constexpr const char* rules = X ? "xiangqi-casual-v1" : "chess-casual-v1";
    static constexpr const char* start = X ?
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1" :
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    explicit Position(std::string_view fen = "startpos",nnue::Model weights={})
        : model(std::move(weights)) {
        load(fen == "startpos" ? start : fen);
        if (model) {
            nnue::indices(*this); // Also checks the v1 piece limit.
            accumulators=model->full(*this);
        }
    }
    std::string model_id() const { return model ? model->id() : "classical-v1"; }
    bool has_network() const { return bool(model); }
    const nnue::Network& network() const { return *model; }
    float quantized_score() const { return model->fast_score(current_accumulator(),st.black); }
    template<bool Fast>
    float explain_score(std::array<float,3>& parts) const {
        return model->evaluate<Fast>(current_accumulator(),st.black,&parts);
    }
    float neural_score(bool refresh=false) const {
        if (!model) throw std::logic_error("no NNUE for this variant");
        if (refresh) return model->score(model->full(*this),st.black);
        return model->score(current_accumulator(),st.black);
    }
    float acc_error() const {
        auto expected=model->full(*this);
        float error=0;
        auto actual=current_accumulator();
        for (size_t i=0;i<expected.size();++i)
            error=std::max(error,std::abs(expected[i]-actual[i]));
        return error;
    }
    // Search needs all repetition history but never undoes pre-root moves.
    Position fork() const {
        Position child(Scratch{});
        child.board=board;
        child.st=st;
        child.history=history;
        child.model=model;
        if (model) {
            auto top=current_accumulator();
            child.accumulators.assign(top.begin(),top.end());
        }
        return child;
    }
    bool operator==(const Position&) const = default;
    const State& state() const { return st; }
    char piece(int i) const { return board[i]; }
    // TT bounds depend on the reversible path, not just the board.
    Key context_key() const {
        Key h=random_key(st.half);
        auto count=std::min<std::size_t>(st.half,history.size());
        for (auto i=history.size()-count; i<history.size(); ++i)
            h=random_key(h ^ history[i].before.key);
        return h;
    }
    const std::vector<Undo>& past() const { return history; }
    std::size_t ply() const { return history.size(); }
    std::string last_move() const { return history.empty() ? "" : text(history.back().move); }
    static std::string coord(int sq) { return {char('a'+sq%W), char(base+sq/W)}; }
    static std::string text(Move m) {
        auto s = coord(m.from) + coord(m.to);
        if (m.promotion) s += m.promotion;
        return s;
    }
    std::string fen() const;
    std::vector<Move> legal();
    // Fast path for already generated moves. External inputs must use play().
    void make(Move m);
    void unmake();
    void play(std::string_view name) {
        auto moves = legal();
        if (adjudicate(moves).over()) throw std::logic_error("game already over");
        for (Move m : moves) if (text(m) == name) { make(m); return; }
        throw std::invalid_argument("illegal coordinate move");
    }
    Result adjudicate(const std::vector<Move>& moves) const;
    Key recompute() const {
        Key key = metadata();
        for (int i=0; i<S; ++i) key ^= piece_key(i, board[i]);
        return key;
    }
    std::uint64_t perft(int depth) {
        if (depth == 0) return 1;
        const auto moves = legal();
        if (depth == 1) return moves.size();
        std::uint64_t total = 0;
        for (auto m : moves) {
            make(m);
            total += perft(depth-1);
            unmake();
        }
        return total;
    }
private:
    std::array<char, S> board{};
    State st;
    std::vector<Undo> history;
    nnue::Model model;
    // One flat stack retains capacity across unmake/make, including variable-width models.
    std::vector<float> accumulators;
    std::span<const float> current_accumulator() const {
        return std::span(accumulators).last(model->stride());
    }

    static bool inside(int x, int y) { return unsigned(x)<W && unsigned(y)<H; }
    static bool palace(int x, int y, bool b) {
        return x>=3 && x<=5 && (b ? y>=7 && y<=9 : y>=0 && y<=2);
    }
    static int sq(int x, int y) { return y*W+x; }
    char at(int x, int y) const { return inside(x,y) ? board[sq(x,y)] : 0; }
    void load(std::string_view fen);
    struct Scratch {};
    explicit Position(Scratch) {}
    bool attacked(int king, bool us) const;
    bool safe(Move m);
    bool legal_ep() const;
    Key metadata() const {
        return random_key(X) ^ random_key(2+st.black) ^ random_key(4+st.rights)
            ^ (st.ep >= 0 && legal_ep() ? random_key(20+st.ep%W) : 0);
    }
    int capture_square(Move m) const {
        return m.en_passant ? m.to + (st.black ? W : -W) : m.to;
    }
    static int corner(Move m) { return m.to > m.from ? m.from+3 : m.from-4; }
    static int rights_mask(int i) {
        switch (i) {
            case 4: return 3;
            case 60: return 12;
            case 7: return 1;
            case 0: return 2;
            case 63: return 4;
            case 56: return 8;
            default: return 0;
        }
    }
    void put(int i, char pc) {
        st.key ^= piece_key(i,board[i]) ^ piece_key(i,pc);
        board[i] = pc;
    }
};

using Chess = Position<false>;
using Xiangqi = Position<true>;

template<bool X>
void Position<X>::make(Move m) {
    int cap = capture_square(m);
    char pc = board[m.from], taken = board[cap];
    history.push_back({st,m,pc,taken});
    if (model) {
        try {
            const size_t offset=accumulators.size(), n=model->stride();
            accumulators.resize(offset+n);
            std::copy_n(accumulators.data()+offset-n,n,accumulators.data()+offset);
        }
        catch (...) { history.pop_back(); throw; }
    }
    st.key ^= metadata();
    put(m.from,0);
    if (m.en_passant) put(cap,0);
    if (m.castle) {
        put((m.from+m.to)/2, board[corner(m)]);
        put(corner(m),0);
    }
    put(m.to, m.promotion ? side(type(m.promotion),st.black) : pc);
    if (type(pc)=='K') st.king[st.black]=m.to;
    st.ep = -1;
    if constexpr (!X) {
        st.rights &= ~(rights_mask(m.from) | rights_mask(m.to));
        if (type(pc)=='P' && std::abs(m.to-m.from)==2*W) st.ep=(m.to+m.from)/2;
    }
    st.half = taken || (!X && type(pc)=='P') ? 0 : st.half+1;
    st.full += st.black;
    st.black = !st.black;
    st.check = attacked(st.king[st.black],st.black);
    if (model) model->update(std::span(accumulators).last(model->stride()),*this,history.back());
    st.key ^= metadata();
    assert(st.key == recompute());
}

template<bool X>
void Position<X>::unmake() {
    if (history.empty() || (model && accumulators.size()<=model->stride()))
        throw std::logic_error("no move to undo");
    if (model) accumulators.resize(accumulators.size()-model->stride());
    auto [previous,m,pc,taken] = history.back();
    history.pop_back();
    st = previous;
    board[m.from]=pc;
    board[m.to]=0;
    board[capture_square(m)]=taken;
    if (m.castle) {
        board[corner(m)]=board[(m.from+m.to)/2];
        board[(m.from+m.to)/2]=0;
    }
    assert(st.key == recompute());
}

template<bool X>
Result Position<X>::adjudicate(const std::vector<Move>& moves) const {
    auto loss = [](bool black, const char* why) -> Result {
        return {black ? "1-0" : "0-1", why};
    };
    if (moves.empty()) {
        if (st.check) return loss(st.black,"checkmate");
        if (X) return loss(st.black,"stalemate");
        return {"1/2-1/2","stalemate"};
    }
    // Scan the latest two cycles. Check status belongs to the resulting position.
    bool continuous[2] = {true,true};
    bool check = st.check;
    int repeats = 1;
    for (auto it=history.rbegin(); it!=history.rend(); ++it) {
        continuous[it->before.black] &= check;
        check = it->before.check;
        if (it->before.key == st.key && ++repeats == 3) {
            if (X && continuous[0] != continuous[1])
                return loss(continuous[1],"perpetual_check");
            return {"1/2-1/2","threefold"};
        }
    }
    if (st.half >= (X ? 120 : 100)) return {"1/2-1/2","move_limit"};
    if constexpr (!X) {
        int minors=0, colors=0, knights=0;
        for (int i=0; i<S; ++i) {
            char p=type(board[i]);
            if (!p || p=='K') continue;
            if (p!='B' && p!='N') return {};
            ++minors;
            knights += p=='N';
            colors |= 1 << ((i/W+i%W)&1);
        }
        if (minors<=1 || (!knights && colors!=3))
            return {"1/2-1/2","insufficient_material"};
    }
    return {};
}

} // namespace ca

#include "fen.hpp"
#include "../rules/moves.hpp"
