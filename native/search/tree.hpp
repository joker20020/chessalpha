#pragma once
#include "gumbel.hpp"

namespace ca::mcts {
enum class Point { Reserved, Collision, Inference, Tactical, Admission, Admitted, Committed, Review };
inline std::atomic<uint64_t> next_generation{0};

struct Progress {
    const Config config;
    pv::Service service;
    const uint64_t generation=++next_generation;
    std::atomic<int> completed{0},outstanding{0},tokens{0},collisions{0},in_commit{0},
        evaluated{0},triggers{0},probes{0},used{0},max_depth{0},skips{0},
        requests{0},batch_sum{0},cross{0},d_depth{0};
    std::atomic<uint64_t> wait_us{0},infer_us{0},b_nodes{0},d_nodes{0};
    std::atomic<int> causes[4]{};
    std::atomic<const char*> phase{"queued"};
    std::atomic<bool> aborted{false};
    std::stop_source stop;
    std::function<void(Point)> hook; // Internal deterministic interleaving tests only.
    Progress(Config plan,pv::Service model):config(std::move(plan)),service(std::move(model)){}
    void mark(Point p) { if (hook) hook(p); }
    void cancel() { aborted=true; stop.request_stop(); }
    Json snapshot() const {
        int n=requests.load(),leaves=evaluated.load();
        return {{"mode",config.plan.at("mode")},{"profile",config.plan.at("profile")},
            {"generation",generation},{"phase",phase.load()},{"simulations",completed.load()},
            {"in_flight",outstanding.load()},{"committing",in_commit.load()},
            {"tokens",tokens.load()},{"collisions",collisions.load()},
            {"policy_id",service?service->id():"bootstrap"},{"effective_batch",n?double(batch_sum)/n:0},
            {"requests",n},{"cross_game",cross.load()},{"wait_us",wait_us.load()},
            {"inference_us",infer_us.load()},{"b_triggers",triggers.load()},
            {"b_rate",leaves?double(triggers)/leaves:0},{"b_calls",probes.load()},
            {"b_used",used.load()},{"b_skipped",skips.load()},{"b_depth",max_depth.load()},
            {"b_nodes",b_nodes.load()},{"d_nodes",d_nodes.load()},{"d_depth",d_depth.load()},
            {"b_reasons",{{"check",causes[0].load()},{"capture_or_promotion",causes[1].load()},
                          {"gives_check",causes[2].load()},{"disagreement",causes[3].load()}}}};
    }
};

struct Node;
struct Edge:Stats {
    Move move;
    double prior;
    Node* child=nullptr;
    Edge(Move m,double probability):move(m),prior(probability){}
};
struct Node {
    std::mutex mutex;
    std::condition_variable_any changed;
    std::vector<Edge> edges;
    uint64_t token=0;
    bool expanded=false;
    double value=0,draw=-1,moves_left=-1;
};

// Stable nodes and no recursive destruction. The root mutex also guards
// simulation tickets, admission, and the joint root-statistics update.
struct Tree {
    Progress& progress;
    const Config& cfg;
    Node root;
    Gumbel gumbel;
    int64_t limit=cfg.simulations;
    pv::Time deadline;
    std::atomic<uint64_t> serial{0};
    std::mutex arena_mutex;
    std::deque<Node> nodes;
    size_t bytes=sizeof(Node);
    size_t peak_bytes=0;
    int recycles=0;
    std::atomic<bool> full{false};
    bool accepting=true;
    explicit Tree(Progress& state,pv::Time until):progress(state),cfg(state.config),deadline(until){}
    bool stopped() const {
        return full || progress.stop.stop_requested() || Clock::now()>=deadline;
    }
    void check() const {if (stopped()) throw Interrupted{};}
    void charge(size_t amount) {
        if (bytes+amount>size_t(cfg.tree_mb)*1024*1024) {
            full=true;
            // A timed bootstrap tree can release its descendants after
            // dispatch drains. Keep the external cancellation token intact.
            if (!cfg.recycle_tree) progress.stop.request_stop();
            throw Interrupted{};
        }
        bytes+=amount;
    }
    Node* allocate() {
        std::lock_guard lock(arena_mutex);
        charge(sizeof(Node));
        return &nodes.emplace_back();
    }
    void reserve_edges(size_t n) {
        std::lock_guard lock(arena_mutex);
        charge(n*sizeof(Edge));
    }
    template<class F>
    void wait(Node& n,std::unique_lock<std::mutex>& lock,F ready) {
        auto stop=progress.stop.get_token();
        if (deadline==pv::Time::max()) n.changed.wait(lock,stop,ready);
        else n.changed.wait_until(lock,stop,deadline,ready);
    }
    bool ticket() {
        std::unique_lock lock(root.mutex);
        if (limit) {
            wait(root,lock,[&]{return !accepting || full || progress.completed>=limit ||
                int64_t(progress.completed.load())+progress.outstanding<limit;});
            if (progress.completed>=limit) return false;
        }
        if (!accepting || stopped()) return false;
        ++progress.outstanding;
        return true;
    }
    bool clean() {
        auto valid=[](const Node& n){
            return !n.token && std::all_of(n.edges.begin(),n.edges.end(),[](auto& e){return !e.i;});
        };
        int sum=0;
        for (auto& e:root.edges) sum+=e.n;
        return !progress.outstanding && !progress.in_commit && !progress.tokens &&
               sum==progress.completed && valid(root) && std::all_of(nodes.begin(),nodes.end(),valid);
    }
    bool recycle() {
        // Only called by the coordinator after all workers have returned.
        // Root edge visits and values cover the entire move, across all rounds.
        if (!cfg.recycle_tree || !full || progress.stop.stop_requested() || Clock::now()>=deadline) return false;
        if (!clean()) throw std::logic_error("incomplete tree drain before recycling");
        peak_bytes=std::max(peak_bytes,bytes);
        for (auto& edge:root.edges) edge.child=nullptr;
        nodes.clear();
        bytes=sizeof(Node)+root.edges.size()*sizeof(Edge);
        ++recycles;
        full=false;
        return !stopped();
    }
};

// Owns exactly one simulation ticket and every I increment made along its path.
// A missing token indicates either a published leaf or a collision.
class Path {
    Tree& tree;
    Progress& progress;
    const uint64_t generation;
    std::vector<std::pair<Node*,Edge*>> steps;
    Node* leaf=nullptr;
    uint64_t token=0;
    bool active=true;

    void settle(bool commit,double v,double draw=-1,double remaining=-1) noexcept {
        for (auto it=steps.rbegin();it!=steps.rend();++it) {
            auto [node,e]=*it;
            std::lock_guard lock(node->mutex);
            v=-v;
            if (remaining>=0) ++remaining;
            if (commit) e->commit(v,draw,remaining);
            else e->release();
            if (node==&tree.root) finish(commit);
        }
        if (steps.empty()) {
            std::lock_guard lock(tree.root.mutex);
            finish(commit);
        }
        active=false;
        tree.root.changed.notify_all();
    }
    void finish(bool commit) noexcept {
        --progress.outstanding;
        if (commit) { ++progress.completed; --progress.in_commit; }
    }
public:
    explicit Path(Tree& t):tree(t),progress(t.progress),generation(progress.generation){}
    Path(const Path&)=delete;
    ~Path() { rollback(); }
    void rollback() noexcept {
        if (!active) return;
        if (leaf) {
            { std::lock_guard lock(leaf->mutex); leaf->token=0; --progress.tokens; }
            leaf->changed.notify_all();
        }
        settle(false,0);
    }
    // All calls below that read or reserve an edge hold its parent's lock.
    Edge& reserve(Node& n) {
        auto& e=tree.cfg.algorithm=="gumbel"?tree.gumbel.select(n,tree.cfg,steps.empty()):
            TreePolicy::select(n.edges,tree.cfg,n.value,n.moves_left,n.draw,steps.size());
        if (!e.child) e.child=tree.allocate();
        steps.emplace_back(&n,&e);
        ++e.i;
        return e;
    }
    uint64_t claim(Node& n) {
        leaf=&n;
        ++progress.tokens;
        return token=n.token=++tree.serial;
    }
    void publish(std::vector<Edge> edges,double v,double draw=-1,double remaining=-1) {
        auto& n=*leaf;
        {
            std::lock_guard lock(n.mutex);
            tree.check();
            if (n.token!=token || generation!=progress.generation) throw Interrupted{};
            n.edges=std::move(edges);
            n.expanded=true;
            n.value=v;
            n.draw=draw;
            n.moves_left=remaining;
            n.token=0;
            leaf=nullptr;
            --progress.tokens;
        }
        n.changed.notify_all();
    }
    void commit(double value,double draw=-1,double remaining=-1) {
        progress.mark(Point::Admission);
        {
            std::lock_guard lock(tree.root.mutex);
            if (!tree.accepting || tree.stopped() || generation!=progress.generation) throw Interrupted{};
            ++progress.in_commit;
        }
        // No cancellation point between admission and the final root update.
#ifdef CA_MCTS_TEST
        try { progress.mark(Point::Admitted); }
        catch (...) { settle(true,value,draw,remaining); throw; }
#endif
        settle(true,value,draw,remaining);
        progress.mark(Point::Committed);
    }
};
} // namespace ca::mcts
