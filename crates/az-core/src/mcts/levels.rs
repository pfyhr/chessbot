//! Gathering a PUCT batch level by level, so that several threads can do it.
//!
//! One simulation after another, a batch of `k` leaves is `k` walks from the
//! root, each counting the ones before it as visits in flight, and one thread
//! has to make them all: every walk reads what the last one wrote. But no
//! value changes while a batch is gathered, only the counts in flight, and
//! PUCT at a node reads nothing but that node's edges. So the `k` choices at
//! the root can be made at once, each counted in flight for the next: that is
//! how many of the batch's visits each root move gets. A child handed `m`
//! visits makes its `m` choices the same way, and so on down. What happens
//! under one child does not depend on what happens under another, so the
//! children go to different threads. This is how Lc0 gathers a minibatch.
//!
//! A batch is gathered in passes. A pass has two halves:
//!
//! 1. **The walk** hands the visits down the tree and reads it only
//!    (`&self`). Where visits arrive at a move never tried it makes the
//!    position, its legal moves and its key, and looks the key up in the
//!    cache. It writes down what is to be done, in the order a walk down the
//!    edges in their order meets it ([`Chunk`]). Threads take subtrees; their
//!    notes are put together in that same order, whichever thread finished
//!    first.
//! 2. **The commit**, on the calling thread, does what the notes say: it
//!    brings newly taken edges forward, adds the new nodes to the tree,
//!    raises the counts in flight, records the leaves to send, and backs up
//!    the values the walk came upon.
//!
//! So a pass is a function of the tree it started from and the visits it was
//! given, and of nothing else: not of how many threads there are, nor of
//! which of them ran first. Every thread count builds the same tree, node
//! for node and bit for bit, and so does this walk on one thread with no
//! pool at all, which is the test that holds it there.
//!
//! What a visit comes to:
//!
//! * **A move never tried** whose position needs the network: one leaf to
//!   send. Further visits handed to the same move have nothing to evaluate;
//!   they stay counted in flight until the batch comes back, as the
//!   collisions of the one-at-a-time walk do ([`Phantom`]).
//! * **A leaf already waiting**: counted in flight in the same way.
//! * **A position that ends the game, or one the search has settled**: every
//!   visit is a simulation with that result, backed up at the commit.
//! * **A position found in the cache**: one simulation, expanded and backed
//!   up at the commit. Further visits handed to it are not spent: the next
//!   pass has them, and by then the node has its edges.
//!
//! The passes of one call go on until the batch is full, the budget is
//! spent, or a quarter of the batch size has run into waiting leaves, which
//! is where the one-at-a-time walk sends a batch out too.
//!
//! This is not the search the one-at-a-time walk makes, except with one leaf
//! to a call, where it is that search to the last bit. There a value found on
//! the way (a cached position, a mate) is backed up before the next
//! simulation starts; here it is backed up at the end of the pass, and the
//! visits of the pass were shared out without it. That is the price of not
//! depending on the order threads run in.
//!
//! **Patience.** A walk through cached ground asks the network nothing, so a
//! call could go on for a long time. As before, a call returns once
//! `32 * max` (at least 64) of its simulations were answered by the cache,
//! with whatever leaves it has, so the caller gets its turn. Here the count
//! is read between passes, so a call can overshoot it by less than `max`.

use super::*;

/// How the level walk is run.
pub(super) struct Levels {
    threads: usize,
    #[cfg(feature = "parallel")]
    pool: Option<Arc<rayon::ThreadPool>>,
    /// A node handed at least this many visits gives its children's shares
    /// to other threads, in runs of at least `grain` visits. The result does
    /// not depend on either; the speed does.
    fork: u32,
    grain: u32,
    /// In tests: hold threads up at random, to shuffle who finishes first.
    #[cfg(test)]
    jitter: bool,
}

/// Wait a little, or not, differently every time.
#[cfg(test)]
fn jitter() {
    use std::sync::atomic::{AtomicU64, Ordering};
    static CALLS: AtomicU64 = AtomicU64::new(0);
    let x = CALLS.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
    match x % 8 {
        0..=2 => {}
        3..=4 => std::thread::yield_now(),
        5..=6 => (0..x % 4000).for_each(|_| std::hint::spin_loop()),
        _ => std::thread::sleep(std::time::Duration::from_micros(x % 200)),
    }
}

/// The pool of `threads` threads, made once and kept for the life of the
/// process: a batch is a fraction of a millisecond of work, and threads
/// started for each would cost more than they saved.
#[cfg(feature = "parallel")]
fn pool(threads: usize) -> Arc<rayon::ThreadPool> {
    static POOLS: Mutex<Vec<(usize, Arc<rayon::ThreadPool>)>> = Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap();
    if let Some((_, pool)) = pools.iter().find(|(n, _)| *n == threads) {
        return pool.clone();
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("tree-{i}"))
        .build()
        .expect("threads for the tree walk");
    let pool = Arc::new(pool);
    pools.push((threads, pool.clone()));
    pool
}

/// What one thread's walk found, in the order a walk down the edges meets
/// it. The steps say what; their paths, swaps, new nodes and the notes of
/// the threads forked from here lie in the other lists in the same order.
pub(super) struct Chunk<G: Game> {
    steps: Vec<Step>,
    paths: Vec<(u32, usize)>,
    swaps: Vec<(u32, u32)>,
    /// A node to add, and for a leaf the key its evaluation is to be kept
    /// under.
    news: Vec<(Node<G>, Option<u64>)>,
    forks: Vec<Vec<Chunk<G>>>,
}

impl<G: Game> Chunk<G> {
    fn new() -> Self {
        Self {
            steps: Vec::new(),
            paths: Vec::new(),
            swaps: Vec::new(),
            news: Vec::new(),
            forks: Vec::new(),
        }
    }
}

/// One thing for the commit to do. `depth` is the length of the step's path:
/// its next entries in [`Chunk::paths`]. An edge index in a path is the
/// edge's place after its node's [`Step::Order`], which comes first.
#[derive(Clone, Copy)]
enum Step {
    /// Visits took edges of `node` no simulation had: every edge before
    /// `taken` is taken now. The next `swaps` swaps bring forward the edges
    /// [`Search::order_edges`] would, and `ordered` of them are in order.
    Order { node: u32, taken: u32, ordered: u32, swaps: u32 },
    /// A new position for the network, handed `visits` visits: one flight
    /// and the rest in flight behind it.
    Leaf { depth: u32, visits: u32 },
    /// A new position whose evaluation was in the cache, with its edges.
    Hit { depth: u32, value: f32 },
    /// A new position that ends the game, `visits` times.
    Ended { depth: u32, visits: u32 },
    /// `visits` visits to a leaf that is waiting.
    Collision { depth: u32, visits: u32 },
    /// `visits` visits to a node whose result is known.
    Settled { depth: u32, child: u32, visits: u32, value: f32 },
    /// The notes of the threads forked here: the next of [`Chunk::forks`].
    Fork,
}

/// An edge in reach of [`Search::select_puct`] while a node's visits are
/// shared out.
struct Live {
    /// The value PUCT reads for it; fixed while the batch is gathered.
    q: f32,
    prior: f32,
    /// Visits and visits in flight, those given here included.
    started: u32,
    given: u32,
    /// Where the edge is in the node's edges as they stand.
    at: u32,
    score: f32,
}

/// Visits handed to one edge of a node.
#[derive(Clone, Copy)]
struct Share {
    /// The edge's place once the node's edges are in order.
    place: u32,
    /// Where it is now.
    at: u32,
    visits: u32,
}

/// One thread's buffers for the walk.
struct Scratch {
    path: Vec<(u32, usize)>,
    live: Vec<Live>,
    /// Priors, and indices as they stand, of a node's edges past the ones in
    /// order, as [`Search::order_edges`] would have them by now.
    tail: Vec<(f32, u32)>,
    /// Shares of the nodes on the way down, the deepest last.
    shares: Vec<Share>,
    row: Vec<f32>,
    keys: Vec<(f32, f32)>,
    /// Whether this walk runs on the pool and may hand work to its threads.
    forking: bool,
}

impl Scratch {
    fn new(forking: bool) -> Self {
        Self {
            path: Vec::new(),
            live: Vec::new(),
            tail: Vec::new(),
            shares: Vec::new(),
            row: Vec::new(),
            keys: Vec::new(),
            forking,
        }
    }
}

/// A leaf's edges, made from its logits before they are written to the tree.
struct Grown<G: Game> {
    edges: Vec<Edge<G>>,
    /// How many of them are in order.
    ordered: u32,
    /// The logits as the network gave them, where the cache is to keep them.
    raw: Option<Box<[f32]>>,
}

/// What the passes of one call have come to so far.
#[derive(Default)]
struct Tally {
    /// Visits that ran into a waiting leaf.
    collided: u32,
    /// Simulations the cache answered.
    cached: usize,
}

impl<G: Game> Search<G> {
    /// How many threads gather a PUCT batch ([`Search::prepare_batch`]) and
    /// take in its results. One is the walk that runs one simulation after
    /// another, on the calling thread: the search as it was before there was
    /// a choice. Two or more is the level walk (see the notes of this
    /// module's source) on a pool of that many threads; which number makes
    /// no difference to the result. The halving search does not read this.
    ///
    /// Without the `parallel` feature there are no threads, and two or more
    /// is the level walk on the calling thread, with the same result.
    ///
    /// Set it between batches, at any point of a search.
    pub fn set_tree_threads(&mut self, threads: usize) {
        if threads <= 1 {
            self.levels = None;
        } else {
            self.set_level_walk(threads);
        }
    }

    /// The level walk on `threads` threads, one included: then it runs on
    /// the calling thread without a pool, which is what to compare a thread
    /// count against.
    pub fn set_level_walk(&mut self, threads: usize) {
        let threads = threads.max(1);
        self.levels = Some(Levels {
            threads,
            #[cfg(feature = "parallel")]
            pool: (threads > 1).then(|| pool(threads)),
            fork: 16,
            grain: 8,
            #[cfg(test)]
            jitter: false,
        });
    }

    /// The threads asked for; 1 for the one-at-a-time walk.
    pub fn tree_threads(&self) -> usize {
        self.levels.as_ref().map_or(1, |l| l.threads)
    }

    /// Whether batches are gathered by the level walk.
    pub fn level_walk(&self) -> bool {
        self.levels.is_some()
    }

    /// Fork from `fork` visits at a node, in runs of `grain`.
    #[cfg(test)]
    pub(super) fn set_forking(&mut self, fork: u32, grain: u32, jitter: bool) {
        let levels = self.levels.as_mut().expect("the level walk is on");
        (levels.fork, levels.grain, levels.jitter) = (fork, grain, jitter);
    }

    /// In tests: the moves of `node` that `visits` visits are shared out to,
    /// and how many each gets.
    #[cfg(test)]
    pub(super) fn shares_at(&self, node: u32, visits: u32) -> Vec<(G::Move, u32)> {
        let mut s = Scratch::new(false);
        self.share_out(node, visits, &mut s, &mut Chunk::new());
        let edges = &self.nodes[node as usize].edges;
        s.shares.iter().map(|share| (edges[share.at as usize].mv, share.visits)).collect()
    }

    #[cfg(feature = "parallel")]
    fn pool(&self) -> Option<&rayon::ThreadPool> {
        self.levels.as_ref()?.pool.as_deref()
    }

    /// `f` of every item, in the items' order, on the pool where there is
    /// one. `init` makes a buffer for each thread that takes part.
    fn fan_out<T: Sync, R: Send, S>(
        &self,
        items: &[T],
        min_len: usize,
        init: impl Fn() -> S + Sync + Send,
        f: impl Fn(&mut S, usize, &T) -> R + Sync + Send,
    ) -> Vec<R> {
        #[cfg(feature = "parallel")]
        if let Some(pool) = self.pool().filter(|_| items.len() > min_len) {
            use rayon::prelude::*;
            return pool.install(|| {
                items
                    .par_iter()
                    .enumerate()
                    .with_min_len(min_len)
                    .map_init(&init, |s, (i, item)| f(s, i, item))
                    .collect()
            });
        }
        let _ = min_len;
        let mut s = init();
        items.iter().enumerate().map(|(i, item)| f(&mut s, i, item)).collect()
    }

    // --- gathering -------------------------------------------------------------

    /// [`Search::prepare_batch`] under PUCT by the level walk: passes of a
    /// walk and a commit until `max` leaves wait on the network, the budget
    /// is spent, or too many visits ran into leaves that are waiting.
    pub(super) fn prepare_batch_levels(&mut self, max: usize) -> usize {
        // As one simulation after another: a batch with this many visits
        // gone to waiting leaves goes out as it is.
        let allowed = max.div_ceil(4) as u32;
        let patience = (32 * max).max(64);
        let mut tally = Tally::default();
        let mut rested = false;
        while self.flights.len() < max {
            // A root the rules have settled needs no more simulations.
            if self.sims_done >= self.cfg.sims || self.nodes[0].proven.is_some() {
                break;
            }
            // Every visit handed out is at most one simulation, so the
            // budget is never overrun.
            let want = ((max - self.flights.len()) as u32).min(self.cfg.sims - self.sims_done);
            let chunk = self.walk_from_root(want);
            self.commit(chunk, &mut tally);
            if tally.collided >= allowed {
                break;
            }
            if tally.cached >= patience {
                rested = true;
                break;
            }
        }
        self.close_batch(rested)
    }

    /// Hand `visits` visits down from the root. Reads the tree only.
    fn walk_from_root(&self, visits: u32) -> Chunk<G> {
        let walk = |forking: bool| {
            let mut out = Chunk::new();
            self.walk(0, visits, &mut Scratch::new(forking), &mut out);
            out
        };
        #[cfg(feature = "parallel")]
        if let (Some(pool), Some(levels)) = (self.pool(), &self.levels) {
            // A few visits are less work than handing them over.
            if visits >= levels.fork {
                return pool.install(|| walk(true));
            }
        }
        walk(false)
    }

    /// Share `visits` out among the moves of `node`, which has been
    /// evaluated and is not settled, and follow each share down.
    fn walk(&self, node: u32, visits: u32, s: &mut Scratch, out: &mut Chunk<G>) {
        let base = s.shares.len();
        self.share_out(node, visits, s, out);
        let end = s.shares.len();
        if !self.fork(node, visits, base, s, out) {
            for i in base..end {
                let share = s.shares[i];
                self.follow(node, share, s, out);
            }
        }
        s.shares.truncate(base);
    }

    /// Give the shares of `node` past `base` to the pool's threads, a run of
    /// at least `grain` visits to each. False, with nothing done, where that
    /// is not worth it or there is no pool.
    fn fork(&self, node: u32, visits: u32, base: usize, s: &Scratch, out: &mut Chunk<G>) -> bool {
        let Some(levels) = self.levels.as_ref().filter(|l| s.forking && visits >= l.fork) else {
            return false;
        };
        // Runs of neighbouring shares: put together in their order, the
        // notes read as one walk's would.
        let shares = &s.shares[base..];
        let mut runs: Vec<(usize, usize)> = Vec::new();
        let (mut from, mut sum) = (0, 0);
        for (i, share) in shares.iter().enumerate() {
            sum += share.visits;
            if sum >= levels.grain {
                runs.push((from, i + 1));
                (from, sum) = (i + 1, 0);
            }
        }
        // What is left over goes with the last run.
        if let Some(last) = runs.last_mut() {
            last.1 = shares.len();
        }
        if runs.len() < 2 {
            return false;
        }
        let path = &s.path;
        let chunks = self.fan_out(
            &runs,
            1,
            || (),
            |_, _, &(from, to)| {
                #[cfg(test)]
                if levels.jitter {
                    jitter();
                }
                let mut scratch = Scratch::new(true);
                scratch.path.extend_from_slice(path);
                let mut chunk = Chunk::new();
                for &share in &shares[from..to] {
                    self.follow(node, share, &mut scratch, &mut chunk);
                }
                chunk
            },
        );
        out.forks.push(chunks);
        out.steps.push(Step::Fork);
        true
    }

    /// PUCT's choice at `node`, `visits` times over, each choice counted in
    /// flight for the next: [`Search::select_puct`] as often, with the edges
    /// it would bring forward on the way ([`Search::order_edges`]). The
    /// shares are left on `s.shares`, in the edges' order.
    fn share_out(&self, node: u32, visits: u32, s: &mut Scratch, out: &mut Chunk<G>) {
        let p = self.cfg.puct.expect("PUCT selection without its constants");
        let n = &self.nodes[node as usize];
        let len = n.edges.len();
        let in_order = n.ordered as usize;
        let (mut taken, mut ordered) = (n.taken as usize, in_order);

        // As `select_puct`. None of this moves while a batch is gathered:
        // it is made of results, and the visits in flight are not in it.
        let front = &n.edges[..(taken + 1).min(len)];
        let (mut seen, mut value_sum, mut tried) = (0u32, 0.0f32, 0.0f32);
        for e in front {
            if e.visits > 0 {
                seen += e.visits;
                value_sum += e.value_sum;
                tried += e.prior;
            }
        }
        let here = (n.value + value_sum) / (1.0 + seen as f32);
        let untried = here - p.fpu_reduction * tried.sqrt();
        let c = p.cpuct + p.cpuct_factor * ((n.visits as f32 + p.cpuct_base) / p.cpuct_base).ln();
        let explore = c * (seen.max(1) as f32).sqrt();
        let score = |q: f32, prior: f32, started: u32| q + explore * prior / (1.0 + started as f32);

        s.live.clear();
        s.live.extend(front.iter().enumerate().map(|(i, e)| {
            let q = match e.proven {
                Some(o) => o.value(),
                None => e.q().unwrap_or(untried),
            };
            let started = e.visits + e.inflight;
            Live { q, prior: e.prior, started, given: 0, at: i as u32, score: score(q, e.prior, started) }
        }));
        s.tail.clear();
        let swaps = out.swaps.len();

        for _ in 0..visits {
            let mut best = 0;
            let mut best_score = f32::NEG_INFINITY;
            for (i, l) in s.live.iter().enumerate() {
                if l.score > best_score {
                    best_score = l.score;
                    best = i;
                }
            }
            let l = &mut s.live[best];
            l.started += 1;
            l.given += 1;
            l.score = score(l.q, l.prior, l.started);
            if best != taken {
                continue;
            }
            // The edge no simulation had taken: the next likeliest comes
            // into reach, brought forward if it is not in order yet.
            taken += 1;
            while ordered < (taken + 1).min(len) {
                if s.tail.is_empty() {
                    let rest = n.edges[in_order..].iter().enumerate();
                    s.tail.extend(rest.map(|(k, e)| (e.prior, (in_order + k) as u32)));
                }
                let from = ordered - in_order;
                let mut first = from;
                for k in from + 1..s.tail.len() {
                    if s.tail[k].0 > s.tail[first].0 {
                        first = k;
                    }
                }
                if first != from {
                    s.tail.swap(from, first);
                    out.swaps.push((ordered as u32, (in_order + first) as u32));
                }
                ordered += 1;
            }
            if taken < len {
                let (prior, at) = match taken.checked_sub(in_order) {
                    Some(k) => s.tail[k],
                    None => (n.edges[taken].prior, taken as u32),
                };
                // In tests, hold the short scan to the full one, as
                // `select_puct` does: no edge out of reach scores higher.
                #[cfg(test)]
                {
                    let past = (taken + 1).saturating_sub(in_order);
                    assert!(s.tail.iter().skip(past).all(|t| t.0 <= prior), "an edge out of reach is likelier");
                    assert!(taken >= in_order || n.edges[taken + 1..in_order].iter().all(|e| e.prior <= prior));
                    assert!(taken >= in_order || n.edges[in_order..].iter().all(|e| e.prior <= prior));
                }
                s.live.push(Live { q: untried, prior, started: 0, given: 0, at, score: score(untried, prior, 0) });
            }
        }

        if taken != n.taken as usize {
            out.steps.push(Step::Order {
                node,
                taken: taken as u32,
                ordered: ordered as u32,
                swaps: (out.swaps.len() - swaps) as u32,
            });
        }
        let given = s.live.iter().enumerate().filter(|(_, l)| l.given > 0);
        s.shares.extend(given.map(|(i, l)| Share { place: i as u32, at: l.at, visits: l.given }));
    }

    /// Take one move's share of `node`'s visits where it leads.
    fn follow(&self, node: u32, share: Share, s: &mut Scratch, out: &mut Chunk<G>) {
        let n = &self.nodes[node as usize];
        let e = &n.edges[share.at as usize];
        s.path.push((node, share.place as usize));
        let depth = s.path.len() as u32;
        let visits = share.visits;
        if e.child == NO_CHILD {
            out.paths.extend_from_slice(&s.path);
            self.create(n, e.mv, depth, visits, s, out);
        } else {
            let child = &self.nodes[e.child as usize];
            if !child.expanded {
                // Created by a simulation that is still waiting for the
                // network.
                out.paths.extend_from_slice(&s.path);
                out.steps.push(Step::Collision { depth, visits });
            } else if let Some(o) = child.terminal.or(child.proven) {
                // A settled node has nothing left to teach.
                out.paths.extend_from_slice(&s.path);
                out.steps.push(Step::Settled { depth, child: e.child, visits, value: o.value() });
            } else {
                self.walk(e.child, visits, s, out);
            }
        }
        s.path.pop();
    }

    /// The node `mv` leads to from `parent`, made as [`Search::create_child`]
    /// makes it, and looked up in the cache as
    /// [`Search::expand_from_cache`] looks it up.
    fn create(&self, parent: &Node<G>, mv: G::Move, depth: u32, visits: u32, s: &mut Scratch, out: &mut Chunk<G>) {
        let mut pos = parent.pos.clone();
        pos.play(mv);
        let mut moves = Vec::with_capacity(48); // one allocation for all but the fullest boards
        let terminal = pos.expand(&mut moves);
        let mut node = Node {
            pos,
            terminal,
            expanded: terminal.is_some(),
            visits: 0,
            value: terminal.map_or(0.0, |o| o.value()),
            edges: Vec::new(),
            moves,
            proven: terminal,
            taken: 0,
            ordered: 0,
        };
        if terminal.is_some() {
            out.steps.push(Step::Ended { depth, visits });
            out.news.push((node, None));
            return;
        }
        let key = self.cache.as_ref().and_then(|_| node.pos.eval_key());
        if let (Some(key), Some(cache)) = (key, &self.cache) {
            let hit = cache.lock().unwrap().get(key, node.moves.len(), &mut s.row);
            if let Some(value) = hit {
                let moves = std::mem::take(&mut node.moves);
                node.edges = Self::make_edges(self.cfg.puct, &node.pos, &moves, Logits::Legal(&s.row), &mut s.keys);
                order_front(&mut node.edges, 0, &mut node.ordered);
                node.value = value;
                node.expanded = true;
                out.steps.push(Step::Hit { depth, value });
                out.news.push((node, None));
                return;
            }
        }
        out.steps.push(Step::Leaf { depth, visits });
        out.news.push((node, key));
    }

    /// Do what a walk wrote down, in its order.
    fn commit(&mut self, chunk: Chunk<G>, tally: &mut Tally) {
        let Chunk { steps, paths, swaps, news, forks } = chunk;
        let (mut path_at, mut swap_at) = (0, 0);
        let mut news = news.into_iter();
        let mut forks = forks.into_iter();
        let mut next_path = |depth: u32| {
            let path = &paths[path_at..path_at + depth as usize];
            path_at += depth as usize;
            path
        };
        for step in steps {
            match step {
                Step::Order { node, taken, ordered, swaps: count } => {
                    let n = &mut self.nodes[node as usize];
                    for &(a, b) in &swaps[swap_at..swap_at + count as usize] {
                        n.edges.swap(a as usize, b as usize);
                    }
                    swap_at += count as usize;
                    (n.taken, n.ordered) = (taken, ordered);
                    // In tests: the order is the one `order_edges` keeps.
                    #[cfg(test)]
                    {
                        let front = ordered as usize;
                        assert!(front >= (taken as usize + 1).min(n.edges.len()));
                        assert!(n.edges[..front].windows(2).all(|w| w[0].prior >= w[1].prior));
                        let last = n.edges[front - 1].prior;
                        assert!(n.edges[front..].iter().all(|e| e.prior <= last));
                    }
                }
                Step::Fork => {
                    for chunk in forks.next().expect("a fork without its notes") {
                        self.commit(chunk, tally);
                    }
                }
                Step::Leaf { depth, visits } => {
                    let path = next_path(depth);
                    let (node, key) = news.next().expect("a leaf without its node");
                    let id = self.adopt(node, path);
                    self.sims_done += 1;
                    for &(n, e) in path {
                        self.nodes[n as usize].edges[e].inflight += visits;
                    }
                    if visits > 1 {
                        // The visits behind the flight took its path.
                        let behind = self.spare_path(path);
                        self.phantoms.push(Phantom { path: behind, visits: visits - 1 });
                        tally.collided += visits - 1;
                    }
                    let path = self.spare_path(path);
                    self.flights.push(Flight { node: id, path, key });
                }
                Step::Hit { depth, value } => {
                    let path = next_path(depth);
                    let (node, _) = news.next().expect("a cached position without its node");
                    let id = self.adopt(node, path);
                    self.sims_done += 1;
                    self.path.clear();
                    self.path.extend_from_slice(path);
                    self.backup(id, value);
                    tally.cached += 1;
                }
                Step::Ended { depth, visits } => {
                    let path = next_path(depth);
                    let (node, _) = news.next().expect("a finished game without its node");
                    let id = self.adopt(node, path);
                    let outcome = self.nodes[id as usize].terminal.expect("a finished game");
                    // A terminal child settles this edge for good, as in
                    // `create_child`.
                    let &(parent, edge) = path.last().expect("a new node has a parent");
                    self.nodes[parent as usize].edges[edge].proven = Some(outcome.flip());
                    self.path.clear();
                    self.path.extend_from_slice(path);
                    for _ in 0..visits {
                        self.sims_done += 1;
                        self.backup(id, outcome.value());
                    }
                }
                Step::Collision { depth, visits } => {
                    let path = next_path(depth);
                    for &(n, e) in path {
                        self.nodes[n as usize].edges[e].inflight += visits;
                    }
                    let path = self.spare_path(path);
                    self.phantoms.push(Phantom { path, visits });
                    tally.collided += visits;
                }
                Step::Settled { depth, child, visits, value } => {
                    let path = next_path(depth);
                    self.path.clear();
                    self.path.extend_from_slice(path);
                    for _ in 0..visits {
                        self.sims_done += 1;
                        self.backup(child, value);
                    }
                }
            }
        }
    }

    /// Add `node` to the tree under the last edge of `path`.
    fn adopt(&mut self, node: Node<G>, path: &[(u32, usize)]) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(node);
        let &(parent, edge) = path.last().expect("a new node has a parent");
        let e = &mut self.nodes[parent as usize].edges[edge];
        debug_assert_eq!(e.child, NO_CHILD, "two nodes for one move");
        e.child = id;
        id
    }

    /// A copy of `path` in a buffer earlier simulations have finished with.
    fn spare_path(&mut self, path: &[(u32, usize)]) -> Vec<(u32, usize)> {
        let mut own = self.spare_paths.pop().unwrap_or_default();
        own.clear();
        own.extend_from_slice(path);
        own
    }

    // --- taking in results -----------------------------------------------------

    /// [`Search::apply_batch_rows`] for the level walk: the same writes in
    /// the same order, with every leaf's edges (the softmax over its logits,
    /// the likeliest brought forward) made beforehand on the pool's threads.
    /// A leaf's edges depend on its own position and logits and on nothing
    /// in the tree.
    pub(super) fn apply_batch_levels<'a>(&mut self, values: &[f32], row: impl Fn(usize) -> Logits<'a> + Sync) {
        let (flights, phantoms) = match self.waiting.pop_front() {
            Some(batch) => batch,
            None => (std::mem::take(&mut self.flights), std::mem::take(&mut self.phantoms)),
        };
        debug_assert_eq!(values.len(), flights.len());
        let puct = self.cfg.puct;
        let keeping = self.cache.is_some();
        let nodes = &self.nodes;
        let grown: Vec<Grown<G>> = self.fan_out(&flights, 16, Vec::new, |keys, k, flight| {
            let node = &nodes[flight.node as usize];
            // As `expand_node`: only a node that somehow has no move list
            // regenerates it.
            let mut again = Vec::new();
            let moves = if node.moves.is_empty() {
                node.pos.expand(&mut again);
                &again
            } else {
                &node.moves
            };
            let mut edges = Self::make_edges(puct, &node.pos, moves, row(k), keys);
            // What the cache keeps: the logits as the network gave them.
            let raw = flight.key.filter(|_| keeping).map(|_| keys.iter().map(|k| k.1).collect());
            let mut ordered = node.ordered;
            order_front(&mut edges, node.taken, &mut ordered);
            Grown { edges, ordered, raw }
        });
        for (k, (flight, Grown { edges, ordered, raw })) in flights.into_iter().zip(grown).enumerate() {
            let node = &mut self.nodes[flight.node as usize];
            node.value = values[k];
            node.expanded = true;
            if node.terminal.is_none() {
                node.moves = Vec::new();
                node.edges = edges;
                node.ordered = ordered;
                if let (Some(key), Some(raw), Some(cache)) = (flight.key, raw, &self.cache) {
                    cache.lock().unwrap().insert_row(key, values[k], raw);
                }
            }
            if flight.node == 0 {
                // As in `apply`: the root evaluation is not a simulation.
                self.start_root_phases();
                self.nodes[0].visits = 1;
                self.left_ready = false;
                continue;
            }
            for &(n, e) in &flight.path {
                self.nodes[n as usize].edges[e].inflight -= 1;
            }
            let mut path = flight.path;
            std::mem::swap(&mut self.path, &mut path);
            self.backup(flight.node, values[k]);
            self.spare_paths.push(path);
        }
        self.take_back(phantoms);
    }

    // --- the batch, for the network ----------------------------------------------

    /// The newest batch's positions as [`Game::encode_packed`] writes them,
    /// one row of `OBS_SHAPE.0` planes each in `bits` and `scale`, and what
    /// [`Search::batch_policy_indices`] appends to `out` and `lens`. With
    /// tree threads the rows are written on them.
    pub fn batch_packed(&self, bits: &mut [u64], scale: &mut [f32], out: &mut Vec<i32>, lens: &mut Vec<u16>) {
        // Rows to a thread at a time.
        #[cfg(feature = "parallel")]
        const ROWS: usize = 16;
        let planes = G::OBS_SHAPE.0;
        debug_assert_eq!(bits.len(), self.flights.len() * planes);
        debug_assert_eq!(scale.len(), self.flights.len() * planes);
        let pack = |flights: &[Flight], bits: &mut [u64], scale: &mut [f32], out: &mut Vec<i32>, lens: &mut Vec<u16>| {
            for (j, flight) in flights.iter().enumerate() {
                let rows = j * planes..(j + 1) * planes;
                let node = &self.nodes[flight.node as usize];
                node.pos.encode_packed(&mut bits[rows.clone()], &mut scale[rows]);
                let before = out.len();
                self.policy_indices_of(flight.node, out);
                lens.push((out.len() - before) as u16);
            }
        };
        #[cfg(feature = "parallel")]
        if let Some(pool) = self.pool().filter(|_| self.flights.len() > ROWS) {
            use rayon::prelude::*;
            let parts: Vec<(Vec<i32>, Vec<u16>)> = pool.install(|| {
                self.flights
                    .par_chunks(ROWS)
                    .zip(bits.par_chunks_mut(ROWS * planes))
                    .zip(scale.par_chunks_mut(ROWS * planes))
                    .map(|((flights, bits), scale)| {
                        let (mut out, mut lens) = (Vec::new(), Vec::new());
                        pack(flights, bits, scale, &mut out, &mut lens);
                        (out, lens)
                    })
                    .collect()
            });
            for (part, part_lens) in parts {
                out.extend(part);
                lens.extend(part_lens);
            }
            return;
        }
        pack(&self.flights, bits, scale, out, lens);
    }

    /// The whole tree and everything waiting in it as one number: every
    /// node's and edge's counts and values to the bit, in the tree's own
    /// order, the leaves out and the visits in flight behind them. Two
    /// searches with the same number have, for every purpose, done the same.
    pub fn tree_digest(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let mut add = |x: u64| h = (h ^ x).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
        let code = |o: Option<Outcome>| match o {
            None => 0u64,
            Some(Outcome::Win) => 1,
            Some(Outcome::Draw) => 2,
            Some(Outcome::Loss) => 3,
        };
        add(self.nodes.len() as u64);
        add(u64::from(self.sims_done) << 1 | u64::from(self.finished));
        for n in &self.nodes {
            add(u64::from(n.visits) << 32 | u64::from(n.value.to_bits()));
            add(code(n.terminal) << 8 | code(n.proven) << 4 | u64::from(n.expanded));
            add(u64::from(n.taken) << 32 | u64::from(n.ordered));
            add((n.moves.len() as u64) << 32 | n.edges.len() as u64);
            for e in &n.edges {
                add(n.pos.policy_index(e.mv) as u64);
                add(u64::from(e.logit.to_bits()) << 32 | u64::from(e.prior.to_bits()));
                add(u64::from(e.child) << 32 | u64::from(e.visits));
                add(u64::from(e.inflight) << 32 | u64::from(e.value_sum.to_bits()));
                add(code(e.proven));
            }
        }
        let batches = self.waiting.iter().map(|(f, p)| (f, p)).chain([(&self.flights, &self.phantoms)]);
        for (flights, phantoms) in batches {
            add(flights.len() as u64);
            for f in flights {
                add(u64::from(f.node));
                add(f.key.map_or(1, |k| k.wrapping_mul(3)));
                f.path.iter().for_each(|&(n, e)| add(u64::from(n) << 32 | e as u64));
            }
            add(phantoms.len() as u64);
            for p in phantoms {
                add(u64::from(p.visits));
                p.path.iter().for_each(|&(n, e)| add(u64::from(n) << 32 | e as u64));
            }
        }
        h
    }
}
