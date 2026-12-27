#pragma once
namespace ca {

// Look outwards from the king. For a horse the obstruction is measured
// from its source, not from the attacked square.
template<bool X>
bool Position<X>::attacked(int king, bool us) const {
    int x=king%W, y=king/W;
    bool enemy=!us;
    char pawn=side('P',enemy);
    int py=y+(enemy ? 1 : -1);
    if constexpr (X) {
        if (at(x,py)==pawn) return true;
        if ((enemy ? y<=4 : y>=5) && (at(x-1,y)==pawn || at(x+1,y)==pawn))
            return true;
    } else if (at(x-1,py)==pawn || at(x+1,py)==pawn) return true;

    for (auto [dx,dy] : jumps) {
        if (at(x+dx,y+dy)!=side('N',enemy)) continue;
        if (!X || !at(x+dx-dx/2,y+dy-dy/2)) return true;
    }
    for (int i=0; i<(X ? 4 : 8); ++i) {
        auto [dx,dy]=rays[i];
        bool screen=false;
        for (int a=x+dx,b=y+dy; inside(a,b); a+=dx,b+=dy) {
            char c=board[sq(a,b)];
            if (!c) continue;
            if constexpr (X) {
                // Advisors and elephants cannot reach the opposing palace.
                if (screen) {
                    if (c==side('C',enemy)) return true;
                    break;
                }
                if (c==side('R',enemy) || (!dx && c==side('K',enemy))) return true;
                screen=true;
            } else {
                if (dark(c)==enemy) {
                    char p=type(c);
                    if (p=='Q' || p==(i<4 ? 'R':'B') ||
                        (p=='K' && a==x+dx && b==y+dy)) return true;
                }
                break;
            }
        }
    }
    return false;
}

// Temporary legality probes leave counters, history and hash untouched.
template<bool X>
bool Position<X>::safe(Move m) {
    int cap=capture_square(m);
    char pc=board[m.from], taken=board[cap];
    board[m.from]=board[cap]=0;
    board[m.to]=pc;
    if (m.castle) std::swap(board[corner(m)],board[(m.from+m.to)/2]);
    bool ok=!attacked(type(pc)=='K' ? m.to : st.king[st.black],st.black);
    if (m.castle) std::swap(board[corner(m)],board[(m.from+m.to)/2]);
    board[m.to]=0;
    board[cap]=taken;
    board[m.from]=pc;
    return ok;
}

template<bool X>
bool Position<X>::legal_ep() const {
    Position temp(Scratch{});
    temp.board=board;
    temp.st=st;
    int source=st.ep+(st.black ? W : -W);
    for (int dx : {-1,1}) {
        if (inside(source%W+dx,source/W) && board[source+dx]==side('P',st.black)
            && temp.safe({source+dx,st.ep,0,true})) return true;
    }
    return false;
}

template<bool X>
std::vector<Move> Position<X>::legal() {
    std::vector<Move> moves;
    moves.reserve(64);
    bool us=st.black;
    int forward=us ? -1 : 1;
    for (int from=0; from<S; ++from) {
        if (!board[from] || dark(board[from])!=us) continue;
        int x=from%W, y=from/W;
        char p=type(board[from]);
        auto add=[&](int a,int b,bool ep=false,bool castle=false) {
            if (!inside(a,b)) return;
            int to=sq(a,b);
            if (board[to] && (dark(board[to])==us || type(board[to])=='K')) return;
            Move m{from,to,0,ep,castle};
            if (!safe(m)) return;
            if (!X && p=='P' && (b==0 || b==7)) {
                for (char c : {'q','r','b','n'}) moves.push_back({from,to,c});
            } else moves.push_back(m);
        };
        if (p=='N') {
            for (auto [dx,dy] : jumps)
                if (!X || !at(x+dx/2,y+dy/2)) add(x+dx,y+dy);
        } else if (p=='P') {
            int b=y+forward;
            if constexpr (X) {
                add(x,b);
                if (us ? y<=4 : y>=5) {
                    add(x-1,y);
                    add(x+1,y);
                }
            } else {
                if (!at(x,b)) {
                    add(x,b);
                    if (y==(us?6:1) && !at(x,b+forward)) add(x,b+forward);
                }
                for (int a : {x-1,x+1}) {
                    if (at(a,b)) add(a,b);
                    else if (inside(a,b) && sq(a,b)==st.ep) add(a,b,true);
                }
            }
        } else if (p=='K') {
            if constexpr (X) {
                for (int i=0; i<4; ++i) {
                    auto [dx,dy]=rays[i];
                    if (palace(x+dx,y+dy,us)) add(x+dx,y+dy);
                }
            } else {
                for (auto [dx,dy] : rays) add(x+dx,y+dy);
                if (!st.check && st.rights) {
                    for (int d : {-1,1}) {
                        int mask=(d==1 ? 1 : 2) << (us ? 2 : 0);
                        if ((st.rights & mask) && !at(x+d,y) && !at(x+2*d,y)
                            && (d==1 || !at(x-3,y)) && safe({from,from+d}))
                            add(x+2*d,y,false,true);
                    }
                }
            }
        } else if (X && (p=='A' || p=='B')) {
            for (int i=4; i<8; ++i) {
                auto [dx,dy]=rays[i];
                if (p=='A') {
                    if (palace(x+dx,y+dy,us)) add(x+dx,y+dy);
                } else if (((y+2*dy>=5)==us) && !at(x+dx,y+dy))
                    add(x+2*dx,y+2*dy);
            }
        } else {
            // Sliders stop at the first blocker. Cannons may capture only
            // the second occupied square and cannot land beyond the screen.
            for (int i=(p=='B'?4:0); i<((p=='B'||p=='Q')?8:4); ++i) {
                auto [dx,dy]=rays[i];
                bool screen=false;
                for (int a=x+dx,b=y+dy; inside(a,b); a+=dx,b+=dy) {
                    if (at(a,b)) {
                        if (p=='C' && !screen) { screen=true; continue; }
                        add(a,b);
                        break;
                    }
                    if (!screen) add(a,b);
                }
            }
        }
    }
    return moves;
}

} // namespace ca
