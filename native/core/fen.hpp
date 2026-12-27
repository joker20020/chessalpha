#pragma once
namespace ca {
inline std::uint64_t number(std::string_view s) {
    std::uint64_t n = 0;
    auto [end,ec] = std::from_chars(s.data(),s.data()+s.size(),n);
    if (ec != std::errc{} || end != s.data()+s.size() || n>0xffffffffULL)
        throw std::invalid_argument("invalid FEN counter");
    return n;
}

template<bool X>
void Position<X>::load(std::string_view input) {
    std::istringstream in{std::string(input)};
    std::string layout, turn, rights, ep, half, full, extra;
    if (!(in>>layout>>turn>>rights>>ep>>half>>full) || (in>>extra))
        throw std::invalid_argument("expected six FEN fields");
    if (turn!="w" && turn!="b" && !(X && turn=="r"))
        throw std::invalid_argument("invalid FEN turn");
    st.black = turn=="b";
    st.half = number(half);
    st.full = number(full);
    if (!st.full) throw std::invalid_argument("fullmove starts at 1");
    int x=0, y=H-1;
    bool digit=false;
    for (char c : layout) {
        if (c=='/') {
            if (x!=W || y==0) throw std::invalid_argument("invalid FEN rank");
            x=0;
            --y;
        } else if (c>='1' && c<='9') {
            x+=c-'0';
            if (digit || x>W) throw std::invalid_argument("invalid FEN gap");
        } else {
            if constexpr (X) {
                if (type(c)=='H') c=side('N',dark(c));
                if (type(c)=='E') c=side('B',dark(c));
            }
            std::string_view pieces = X ? "KABNRCPkabnrcp" : "KQRBNPkqrbnp";
            if (!inside(x,y) || pieces.find(c)==pieces.npos)
                throw std::invalid_argument("invalid FEN placement");
            bool b=dark(c);
            if (type(c)=='K') {
                if (st.king[b]!=-1 || (X && !palace(x,y,b)))
                    throw std::invalid_argument("invalid king placement");
                st.king[b]=sq(x,y);
            }
            if (!X && type(c)=='P' && (y==0 || y==7))
                throw std::invalid_argument("pawn on promotion rank");
            if (X && ((type(c)=='A' && !palace(x,y,b)) ||
                      (type(c)=='B' && ((y>=5)!=b))))
                throw std::invalid_argument("advisor or elephant outside home area");
            board[sq(x++,y)]=c;
        }
        digit=c>='1' && c<='9';
    }
    if (y || x!=W || st.king[0]<0 || st.king[1]<0)
        throw std::invalid_argument("missing rank or king");
    if (rights!="-") {
        constexpr std::string_view names="KQkq";
        constexpr int rooks[]={7,0,63,56};
        for (char c : rights) {
            auto i=names.find(c);
            if (X || i==names.npos || (st.rights & (1<<i)) ||
                st.king[i/2]!=(i<2 ? 4 : 60) || board[rooks[i]]!=side('R',i>=2))
                throw std::invalid_argument("invalid castling rights");
            st.rights |= 1<<i;
        }
    }
    if (ep!="-") {
        if (X || ep.size()!=2 || ep[0]<'a' || ep[0]>'h' || ep[1]!=(st.black?'3':'6'))
            throw std::invalid_argument("invalid en passant target");
        st.ep=sq(ep[0]-'a', ep[1]-'1');
        int step=st.black ? -W : W;
        if (board[st.ep] || board[st.ep+step] ||
            board[st.ep-step]!=side('P',!st.black) || st.half)
            throw std::invalid_argument("invalid en passant position");
    }
    if (attacked(st.king[!st.black],!st.black))
        throw std::invalid_argument("non-moving king is in check");
    st.check=attacked(st.king[st.black],st.black);
    st.key=recompute();
}

template<bool X>
std::string Position<X>::fen() const {
    std::string s;
    for (int y=H-1; y>=0; --y) {
        int gaps=0;
        for (int x=0; x<W; ++x) {
            char c=at(x,y);
            if (!c) { ++gaps; continue; }
            if (gaps) s+=char('0'+gaps);
            gaps=0;
            s+=c;
        }
        if (gaps) s+=char('0'+gaps);
        if (y) s+='/';
    }
    s += st.black ? " b " : " w ";
    if (!st.rights) s+='-';
    for (int i=0; i<4; ++i) if (st.rights & (1<<i)) s+="KQkq"[i];
    s+=' ';
    s+=st.ep<0 ? "-" : coord(st.ep);
    return s+" "+std::to_string(st.half)+" "+std::to_string(st.full);
}
} // namespace ca
