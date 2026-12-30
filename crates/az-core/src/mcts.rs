//! Gumbel AlphaZero search.
//!
//! Follows Danihelka et al., *Policy improvement by planning with Gumbel*
//! (ICLR 2022). Three things differ from the 2017 AlphaZero search, and all three
//! matter:
//!
//! 1. **Root actions are sampled without replacement** via the Gumbel-top-k
//!    trick, then narrowed by **sequential halving**, instead of being selected
//!    by PUCT. This is what gives the policy-improvement guarantee at small
//!    simulation counts.
//! 2. **Interior nodes** select by the completed-Q improved policy rather than
//!    PUCT.
//! 3. **The training target is the improved policy**, not the visit
//!    distribution. At 32 simulations a visit histogram is mostly noise; the
//!    improved policy is not.
//!
//! Together these let the search run at ~32 simulations instead of ~800, which
//! is roughly a 25x throughput multiplier and the difference between this project
//! being feasible on one machine and not.
//!
//! No Dirichlet noise and no temperature schedule: the Gumbel perturbation at the
//! root *is* the exploration mechanism.
//!
//! # Driving the search
//!
//! Search is resumable so that many games can pool their leaf evaluations into
//! one network call. Callers loop:
//!
//! ```text
//! while search.prepare() == Status::NeedsEval {
//!     search.pending().encode(&mut obs);   // ... batched with other games
//!     search.apply(&logits, value);
//! }
//! let (mv, target) = search.result();
//! ```
//!
//! # Many leaves per network call
//!
//! One tree can also hand out several leaves at once, for a caller with a
//! single game and a network that costs about the same for 32 positions as
//! for one:
//!
//! ```text
//! while search.prepare_batch(32, 1) > 0 {
//!     for pos in search.batch_positions() { pos.encode(...) }
//!     search.apply_batch(&logits, &values);
//! }
//! ```
//!
//! This changes the order simulations run in and nothing else. Within a
//! halving phase every contender owns its own subtree, and a simulation reads
//! and writes only the subtree it descends, so one simulation from each of
//! several contenders can wait on the network together. The result is the one
//! the one-leaf loop gives, bit for bit; `batched_search_is_the_same_search`
//! holds it there.
//!
//! That fills a batch only while there are many contenders. The second
//! argument lets one contender have several simulations waiting, which fills
//! the late phases too and is no longer the same search: a simulation started
//! before its neighbours return counts their edges as visited and goes
//! elsewhere. What that costs per node is a measurement, not a theorem.
//!
//! # The PUCT rule, for play
//!
//! Sequential halving spends a fixed share of the budget on every root move
//! it starts with: at 3200 simulations and 32 candidates the two finalists
//! get under a quarter each. That is the right trade at 32 simulations and
//! for a training target, and the wrong one for a single game at thousands,
//! where the move played should come from the deepest tree the budget buys.
//!
//! With [`Config::puct`] set the same tree is steered by the 2017 rule
//! instead, at the root and below it: take the move with the highest
//! `Q + c * P * sqrt(N) / (1 + n)`, play the most visited one. There are no
//! phases, so the search can be cut anywhere, and nothing is sampled, so
//! [`Config::root_noise`] and [`Config::max_considered`] are not read. The
//! constants and their defaults are Lc0's ([`Puct`]). Proven results, the
//! tree and the two ways of driving it are shared with the Gumbel search.
//!
//! One thing it gives up: a move the network gives next to no prior is not
//! looked at for a long time, a forced win included. The Gumbel search looks
//! at every root move it was allowed to consider.
//!
//! # Keeping the tree between moves
//!
//! In a game the next position to search is the last one plus the move
//! played and the reply, and the last search spent a good part of its budget
//! below exactly those two moves. A new search finds those evaluations in the
//! [`EvalCache`], but it still creates and walks every node again, and where
//! the network is fast that walk is what the time goes to. Under PUCT
//! [`Search::advance`] makes the node the moves lead to the root instead and
//! drops the rest, as Lc0 does. Nothing has to be recomputed: PUCT steers the
//! root by the rule it steers every node by, so one leaf at a time the
//! subtree is the tree a search of that position would have built with as
//! many simulations, and the search goes on from it as that search would
//! have. The simulations kept count against the next budget.
//!
//! # Tree threads
//!
//! Where the network answers in a fraction of a millisecond, the one thread
//! that walks the tree is what a search waits for. Under PUCT, batched,
//! [`Search::set_tree_threads`] lets several threads gather a batch and take
//! in its results. They do it by another walk, which hands the batch's
//! visits down the tree level by level instead of running one simulation
//! after another; the notes at the top of `mcts/levels.rs` say how, and what
//! it changes. Its result does not depend on the number of threads or on
//! which of them runs first. With one thread, the default, nothing in this
//! file runs differently than before there was a choice.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::{Arc, Mutex};

use crate::game::{Game, Outcome};
use crate::{prof_count, prof_time};

mod levels;
pub use levels::set_tree_awake;

/// Not created yet.
const NO_CHILD: u32 = u32::MAX;

/// One root move as the caller sees it: the move, its share of the improved
/// policy, the network's raw prior, its visit count, its mean value, and any
/// result the rules guarantee.
///
/// The prior is carried separately from the improved policy because the gap
/// between them is exactly how much the search disagreed with the network.
pub type RootMove<G> = (
    <G as Game>::Move,
    f32,
    f32,
    u32,
    Option<f32>,
    Option<Outcome>,
);

/// Ranking offset for a proven result.
///
/// Deliberately far outside the range any combination of Gumbel noise, policy
/// logit and sigma-transformed value can reach. A checkmate is not a very good
/// score; it is a different kind of thing, and the arithmetic should say so.
const PROVEN: f32 = 1e6;

/// Constants of the PUCT rule. The defaults are Lc0's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Puct {
    /// Exploration weight, growing slowly with the node's visits `N`:
    /// `cpuct + cpuct_factor * ln((N + cpuct_base) / cpuct_base)`.
    pub cpuct: f32,
    pub cpuct_base: f32,
    pub cpuct_factor: f32,
    /// What an untried move is assumed to be worth: the node's own value
    /// less this, times the square root of the prior mass already tried.
    pub fpu_reduction: f32,
    /// Divides the logits before the softmax that makes the priors. Above 1
    /// it flattens them, so the search looks a little wider than the network.
    pub policy_temperature: f32,
}

impl Default for Puct {
    fn default() -> Self {
        Self {
            cpuct: 1.745,
            cpuct_base: 38739.0,
            cpuct_factor: 3.894,
            fpu_reduction: 0.330,
            policy_temperature: 1.359,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Simulation budget per move (`n` in the paper).
    pub sims: u32,
    /// How many root actions to consider (`m`). Clamped to the legal count.
    pub max_considered: usize,
    /// Scale constants for the sigma transform.
    ///
    /// `c_scale` is 0.1, not 1.0, and it is applied to completed-Q values that
    /// have been rescaled to [0, 1]. Both details matter: with raw Q in [-1, 1]
    /// and a unit scale, sigma reaches ~60 while the logits are O(1), so the
    /// improved policy collapses onto argmax-Q and throws the prior away.
    pub c_visit: f32,
    pub c_scale: f32,
    /// Add the Gumbel perturbation at the root. Self-play needs it: it is the
    /// exploration, and the policy-improvement argument assumes it. In a real
    /// game it only adds variety, so play can turn it off and rank root moves
    /// by logit + sigma(Q) alone. The seed is still drawn either way, so the
    /// caller's RNG stream does not depend on this switch.
    pub root_noise: bool,
    /// Steer by PUCT instead of Gumbel sequential halving and the improved
    /// policy; see the module notes. `None` is the Gumbel search.
    pub puct: Option<Puct>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            sims: 32,
            max_considered: 16,
            c_visit: 50.0,
            c_scale: 0.1,
            root_noise: true,
            puct: None,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Status {
    /// [`Search::pending`] needs a network evaluation.
    NeedsEval,
    /// Budget spent; call [`Search::result`].
    Complete,
}

/// Evaluations kept by position ([`Game::eval_key`]), so that a position is
/// sent to the network once: when a search reaches it again by another order
/// of moves, and when the next search of the game walks back into the tree
/// the last one built.
///
/// What is kept is what the network said: the value and the legal moves'
/// logits, before any search setting touches them. Under PUCT a leaf found
/// here is expanded and backed up on the spot, with its result in hand, and
/// the walk for the next leaf goes on; it is counted as a simulation like any
/// other. The oldest entries are dropped when the cache is full.
pub struct EvalCache {
    map: HashMap<u64, (f32, Box<[f32]>), BuildHasherDefault<KeyHasher>>,
    order: VecDeque<u64>,
    capacity: usize,
    /// Leaves looked up, and how many of them were found.
    pub lookups: u64,
    pub hits: u64,
}

/// A cache that one search after another, and a caller, can hold.
pub type SharedEvalCache = Arc<Mutex<EvalCache>>;

/// The keys are hashes already.
#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ u64::from(b);
        }
    }
    fn write_u64(&mut self, key: u64) {
        self.0 = key;
    }
}

impl EvalCache {
    /// Room for `capacity` positions.
    pub fn new(capacity: usize) -> Self {
        Self {
            map: HashMap::default(),
            order: VecDeque::new(),
            capacity,
            lookups: 0,
            hits: 0,
        }
    }

    pub fn shared(capacity: usize) -> SharedEvalCache {
        Arc::new(Mutex::new(Self::new(capacity)))
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }

    /// The value kept under `key`, with its logits copied to `row`, if they
    /// are for a position with `moves` legal moves. A position with another
    /// number of moves is another position with the same key.
    fn get(&mut self, key: u64, moves: usize, row: &mut Vec<f32>) -> Option<f32> {
        self.lookups += 1;
        let (value, logits) = self.map.get(&key)?;
        if logits.len() != moves {
            return None;
        }
        self.hits += 1;
        row.clear();
        row.extend_from_slice(logits);
        Some(*value)
    }

    fn insert(&mut self, key: u64, value: f32, logits: impl Iterator<Item = f32>) {
        if self.capacity == 0 || self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= self.capacity {
            match self.order.pop_front() {
                Some(old) => self.map.remove(&old),
                None => break,
            };
        }
        self.map.insert(key, (value, logits.collect()));
        self.order.push_back(key);
    }

    /// [`EvalCache::insert`] with the logits already in a row of their own.
    fn insert_row(&mut self, key: u64, value: f32, logits: Box<[f32]>) {
        if self.capacity == 0 || self.map.contains_key(&key) {
            return;
        }
        while self.map.len() >= self.capacity {
            match self.order.pop_front() {
                Some(old) => self.map.remove(&old),
                None => break,
            };
        }
        self.map.insert(key, (value, logits));
        self.order.push_back(key);
    }
}

struct Edge<G: Game> {
    mv: G::Move,
    logit: f32,
    /// Under PUCT, this move's share of `softmax(logits / temperature)` over
    /// its node's legal moves; set once when the node is expanded, since
    /// every step down the tree reads it. Zero and unread otherwise.
    prior: f32,
    child: u32,
    visits: u32,
    /// Simulations that passed through this edge and are waiting for the
    /// network. Counted as visits when selecting below the root, so a second
    /// simulation started before the first returns goes somewhere else.
    /// Always zero unless a subtree has several leaves in one batch.
    inflight: u32,
    /// Sum of backed-up values, from the *parent's* mover perspective.
    value_sum: f32,
    /// A result the rules guarantee, from the *parent's* mover perspective.
    ///
    /// `Some(Win)` means taking this move wins outright. This is not a statistic
    /// and must never be averaged with one -- see [`Search::solve`].
    proven: Option<Outcome>,
}

impl<G: Game> Edge<G> {
    #[inline]
    fn q(&self) -> Option<f32> {
        (self.visits > 0).then(|| self.value_sum / self.visits as f32)
    }
}

struct Node<G: Game> {
    pos: G,
    terminal: Option<Outcome>,
    expanded: bool,
    visits: u32,
    /// The network's value estimate here, from this node's mover perspective.
    value: f32,
    edges: Vec<Edge<G>>,
    /// Legal moves, generated when the node was created and held until the
    /// network comes back and they can be turned into edges.
    ///
    /// Creating a node already requires a full legal-move generation, to know
    /// whether the position is terminal. Regenerating that list in
    /// `expand_node` doubled the movegen bill for every leaf in the tree.
    moves: Vec<G::Move>,
    /// A result the rules guarantee for this node's mover, once enough of the
    /// subtree below it has been solved.
    proven: Option<Outcome>,
    /// Under PUCT: every edge a simulation has ever taken lies before this
    /// index. See [`Search::select_puct`].
    taken: u32,
    /// Under PUCT: this many edges at the front are in order of falling
    /// prior, and no edge after them has a higher prior than the last of
    /// them. Always at least `taken + 1`, or all of them.
    ordered: u32,
}

pub struct Search<G: Game> {
    cfg: Config,
    nodes: Vec<Node<G>>,

    /// Seed for this search's root Gumbel perturbation.
    ///
    /// The perturbation is a pure function of this seed and the policy index,
    /// so it is fixed for the whole search without being materialised. The
    /// dense version drew `POLICY_LEN` (4672 in chess) samples per move while
    /// only the ~35 legal root moves are ever read -- two logarithms each, and
    /// it was the single largest item in the self-play driver.
    gumbel_seed: u64,
    /// Root edges still in contention this phase.
    contenders: Vec<usize>,
    phases: u32,
    visits_each: u32,
    cursor: usize,
    visits_done: u32,
    sims_done: u32,

    /// Descent path awaiting backup: (node, edge taken).
    path: Vec<(u32, usize)>,
    pending: u32,
    finished: bool,

    /// Batched driving only: simulations that reached a leaf and are waiting
    /// for the network.
    flights: Vec<Flight>,
    /// Batched driving under PUCT only, while a batch is gathered: paths of
    /// simulations that ran into a leaf already waiting. They stay counted
    /// in flight until the batch is gathered, so the simulations after them
    /// go elsewhere, and no longer: see [`Search::close_batch`].
    phantoms: Vec<Phantom>,
    /// Batched driving under PUCT only: the leaves of batches handed out
    /// before the newest one whose results have not come back, oldest
    /// first. See [`Search::prepare_batch`].
    waiting: VecDeque<Vec<Flight>>,
    /// Batched driving under PUCT only: how many simulations of a batch may
    /// run into waiting leaves before it goes out as it is, as a percentage
    /// of the batch's size. See [`Search::set_collisions`].
    collisions: u32,
    /// In tests: how many did, in the batch gathered last.
    #[cfg(test)]
    collided: u32,
    /// Scratch for `expand_node` under PUCT: a prior and the raw logit, one
    /// per legal move.
    keys: Vec<(f32, f32)>,
    /// Path buffers that waiting simulations have finished with.
    spare_paths: Vec<Vec<(u32, usize)>>,
    /// Evaluations kept by position. Read under PUCT only, in batched driving.
    cache: Option<SharedEvalCache>,
    /// Scratch for a cached position's logits.
    cached: Vec<f32>,
    /// Batched driving only: visits each contender still has to start in the
    /// current phase, in `contenders` order.
    left: Vec<u32>,
    /// Whether `left` describes the current phase.
    left_ready: bool,
    /// Under PUCT, batched: gather a batch level by level instead of one
    /// simulation after another, on this many threads. See [`levels`].
    levels: Option<levels::Levels>,
}

/// How a simulation's walk down the tree ended.
enum Descent {
    /// At a leaf that needs the network.
    Leaf(u32),
    /// On a result the rules already give; it has been backed up.
    Settled,
    /// At a leaf another simulation is already waiting on.
    Collision(u32),
}

/// The network's policy for one position, as handed to `expand_node`.
#[derive(Clone, Copy)]
enum Logits<'a> {
    /// All `POLICY_LEN` of them; each move's is looked up by its index.
    Full(&'a [f32]),
    /// Only the legal moves', in the order `policy_indices_of` lists them,
    /// which is the node's own move order.
    Legal(&'a [f32]),
}

/// Visits that ran into a leaf already waiting: the path they took, and how
/// many of them. One simulation after another finds them one at a time.
struct Phantom {
    path: Vec<(u32, usize)>,
    visits: u32,
}

/// A simulation waiting for its leaf to be evaluated.
struct Flight {
    node: u32,
    /// Descent path awaiting backup, as [`Search::path`].
    path: Vec<(u32, usize)>,
    /// Where the evaluation is to be kept when it comes back.
    key: Option<u64>,
}

impl<G: Game> Search<G> {
    pub fn new(root: G, cfg: Config, rng: &mut Rng) -> Self {
        let mut root_moves = Vec::new();
        let terminal_root = root.expand(&mut root_moves);
        let mut s = Self {
            cfg,
            nodes: vec![Node {
                pos: root,
                terminal: terminal_root,
                expanded: false,
                visits: 0,
                value: 0.0,
                edges: Vec::new(),
                moves: root_moves,
                proven: terminal_root,
                taken: 0,
                ordered: 0,
            }],
            gumbel_seed: 0,
            contenders: Vec::new(),
            phases: 1,
            visits_each: 1,
            cursor: 0,
            visits_done: 0,
            sims_done: 0,
            path: Vec::new(),
            pending: 0,
            finished: false,
            flights: Vec::new(),
            phantoms: Vec::new(),
            waiting: VecDeque::new(),
            collisions: 25,
            #[cfg(test)]
            collided: 0,
            keys: Vec::new(),
            spare_paths: Vec::new(),
            cache: None,
            cached: Vec::new(),
            left: Vec::new(),
            left_ready: false,
            levels: None,
        };
        s.seed_gumbel(rng);
        s
    }

    /// Keep evaluations in `cache` and take from it what is already there.
    /// Call before the first batch. Only [`Search::prepare_batch`] under PUCT
    /// uses it; every other way of driving a search leaves it alone.
    pub fn set_cache(&mut self, cache: SharedEvalCache) {
        self.cache = Some(cache);
    }

    /// Expand `idx` from the cache if its evaluation is there. Returns the
    /// value on a hit, and the key to keep the evaluation under on a miss.
    fn expand_from_cache(&mut self, idx: u32) -> (Option<f32>, Option<u64>) {
        let Some(cache) = self.cache.clone() else {
            return (None, None);
        };
        let node = &self.nodes[idx as usize];
        let Some(key) = node.pos.eval_key() else {
            return (None, None);
        };
        let mut row = std::mem::take(&mut self.cached);
        let hit = cache.lock().unwrap().get(key, node.moves.len(), &mut row);
        if let Some(value) = hit {
            self.expand_node(idx, Logits::Legal(&row), value, None);
        }
        self.cached = row;
        (hit, Some(key))
    }

    /// Gumbel noise is drawn up front so the ordering is fixed for the whole
    /// search -- resampling per phase would break the top-k sampling argument.
    fn seed_gumbel(&mut self, rng: &mut Rng) {
        prof_time!("ns_seed_gumbel", {
            self.gumbel_seed = rng.next_u64();
        });
    }

    /// The Gumbel perturbation for one policy index.
    ///
    /// A counter-based hash rather than a stored table: the draws must be
    /// i.i.d. and fixed for the search, which this gives without touching the
    /// 4671 indices no legal move maps to.
    #[inline]
    fn gumbel_at(&self, index: usize) -> f32 {
        prof_count!("n_gumbel_draws", 1);
        if !self.cfg.root_noise {
            return 0.0;
        }
        // splitmix64 over (seed, index).
        let mut z = self
            .gumbel_seed
            .wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Same uniform construction as `Rng::next_f32`, so the distribution is
        // identical to the draws this replaces.
        let u = ((z >> 40) as f32 + 0.5) / (1u32 << 24) as f32;
        -(-u.ln()).ln()
    }

    /// The position awaiting evaluation.
    pub fn pending(&self) -> &G {
        &self.nodes[self.pending as usize].pos
    }

    /// Policy indices [`Search::apply`] will read for the pending position:
    /// its legal moves, or nothing for a terminal one. Appended to `out`.
    ///
    /// This is what lets a caller ship only these logits back from the
    /// network instead of all `POLICY_LEN` of them.
    pub fn pending_policy_indices(&self, out: &mut Vec<i32>) {
        self.policy_indices_of(self.pending, out);
    }

    /// The same for every position of [`Search::batch_positions`], in that
    /// order: the indices [`Search::apply_batch`] will read, appended to
    /// `out`, and how many each position has, appended to `lens`.
    pub fn batch_policy_indices(&self, out: &mut Vec<i32>, lens: &mut Vec<u16>) {
        for flight in &self.flights {
            let before = out.len();
            self.policy_indices_of(flight.node, out);
            lens.push((out.len() - before) as u16);
        }
    }

    fn policy_indices_of(&self, idx: u32, out: &mut Vec<i32>) {
        let node = &self.nodes[idx as usize];
        if node.terminal.is_some() {
            return;
        }
        let push = |out: &mut Vec<i32>, mv: &G::Move| out.push(node.pos.policy_index(*mv) as i32);
        if node.moves.is_empty() {
            // Mirrors `expand_node`, which regenerates a missing list.
            let mut moves = Vec::new();
            node.pos.expand(&mut moves);
            moves.iter().for_each(|mv| push(out, mv));
        } else {
            node.moves.iter().for_each(|mv| push(out, mv));
        }
    }

    pub fn is_complete(&self) -> bool {
        self.finished
    }

    /// Advance until a network evaluation is required, or the search is done.
    pub fn prepare(&mut self) -> Status {
        if self.finished {
            return Status::Complete;
        }

        // The root always needs its own evaluation first: without logits there
        // is nothing to perturb and nothing to halve.
        if !self.nodes[0].expanded {
            if self.nodes[0].terminal.is_some() {
                self.finished = true;
                return Status::Complete;
            }
            self.pending = 0;
            self.path.clear();
            return Status::NeedsEval;
        }

        loop {
            let Some(root_edge) = self.next_root_edge() else {
                self.finished = true;
                return Status::Complete;
            };

            self.sims_done += 1;
            // One simulation at a time never meets a leaf that is waiting.
            if let Descent::Leaf(leaf) | Descent::Collision(leaf) = self.descend(root_edge) {
                self.pending = leaf;
                return Status::NeedsEval;
            }
        }
    }

    /// Run one simulation down `root_edge` as far as it goes without the
    /// network, leaving its path in `self.path`.
    ///
    /// Nothing is backed up or counted for a leaf or a collision; a settled
    /// simulation has been backed up.
    fn descend(&mut self, root_edge: usize) -> Descent {
        self.path.clear();

        // The root step is dictated by sequential halving, every step below
        // it by the completed-Q improved policy -- or all of them by PUCT.
        let mut node = 0u32;
        let mut edge = root_edge;
        loop {
            self.path.push((node, edge));
            if edge as u32 >= self.nodes[node as usize].taken {
                self.nodes[node as usize].taken = edge as u32 + 1;
                self.order_edges(node);
            }
            let child = self.nodes[node as usize].edges[edge].child;

            if child == NO_CHILD {
                prof_count!("n_create_child", 1);
                let created = prof_time!("ns_create_child", self.create_child(node, edge));
                if let Some(o) = self.nodes[created as usize].terminal {
                    // Terminal leaves carry their own exact value; no
                    // network call needed.
                    self.backup(created, o.value());
                    return Descent::Settled;
                }
                // Depth of the simulation that is asking for an evaluation.
                // A depth-1 leaf is a direct child of the root, chosen before
                // any result came back, so it could have shared a batch with
                // every other depth-1 leaf of this move. Deeper leaves were
                // selected using earlier results and could not.
                prof_count!("n_leaf_depth_sum", self.path.len() as u64);
                match self.path.len() {
                    0 | 1 => prof_count!("n_leaf_d1", 1),
                    2 => prof_count!("n_leaf_d2", 1),
                    3 => prof_count!("n_leaf_d3", 1),
                    4 => prof_count!("n_leaf_d4", 1),
                    5 => prof_count!("n_leaf_d5", 1),
                    6 => prof_count!("n_leaf_d6", 1),
                    7 => prof_count!("n_leaf_d7", 1),
                    8 => prof_count!("n_leaf_d8", 1),
                    _ => prof_count!("n_leaf_d9p", 1),
                }
                return Descent::Leaf(created);
            }

            if !self.nodes[child as usize].expanded {
                // Created by a simulation that is still waiting for the
                // network.
                return Descent::Collision(child);
            }
            // A settled node has nothing left to teach. Back up the certainty
            // rather than spending a simulation inside it -- otherwise the
            // budget drains into lines whose result is already known.
            let settled = self.nodes[child as usize]
                .terminal
                .or(self.nodes[child as usize].proven);
            if let Some(o) = settled {
                self.backup(child, o.value());
                return Descent::Settled;
            }

            node = child;
            prof_count!("n_select_interior", 1);
            edge = prof_time!(
                "ns_select_interior",
                if self.cfg.puct.is_some() {
                    self.select_puct(node)
                } else {
                    self.select_interior(node)
                }
            );
        }
    }

    // --- many leaves per network call ---------------------------------------

    /// Advance until up to `max` leaves need the network, or the search is
    /// done. Returns how many are waiting; zero means call [`Search::result`].
    ///
    /// `per_contender` is how many simulations one root contender may have
    /// waiting at once. At 1 the search is the one [`Search::prepare`] runs,
    /// to the last bit: contenders own their subtrees, so simulations under
    /// different contenders cannot see each other. Above 1 it is a different
    /// search. A simulation started while others wait in the same subtree
    /// counts their edges as visited (see [`Edge::inflight`]) and so explores
    /// more widely than it would have with their results in hand.
    ///
    /// Use either this with [`Search::apply_batch`], or [`Search::prepare`]
    /// with [`Search::apply`], for the whole of one search -- not both.
    ///
    /// Under PUCT a batch may be asked for while earlier ones are still out,
    /// so the tree can be walked while the network works. The new batch
    /// counts every leaf still out as a visit in flight, as it does its own.
    /// [`Search::batch_positions`] is then the newest batch and
    /// [`Search::apply_batch`] takes results oldest batch first. Zero then
    /// means only that nothing can start before a result comes back; the
    /// search is done when zero comes back with nothing out
    /// ([`Search::is_complete`]). The halving search hands out one batch at a
    /// time: its phases wait on results.
    ///
    /// With a cache ([`Search::set_cache`]) zero may also come back with
    /// nothing out and the search not complete: every leaf the call reached
    /// was in the cache, and it stopped to give the caller a turn. Call
    /// again.
    pub fn prepare_batch(&mut self, max: usize, per_contender: usize) -> usize {
        if self.finished || max == 0 {
            return 0;
        }
        if !self.flights.is_empty() || !self.waiting.is_empty() {
            debug_assert!(self.cfg.puct.is_some(), "apply_batch the last batch first");
            // The root's own evaluation has to be in before anything starts.
            if self.cfg.puct.is_none() || !self.nodes[0].expanded {
                return 0;
            }
            if !self.flights.is_empty() {
                let batch = std::mem::take(&mut self.flights);
                self.waiting.push_back(batch);
            }
            return self.prepare_batch_puct(max);
        }
        if !self.nodes[0].expanded {
            if self.nodes[0].terminal.is_some() {
                self.finished = true;
                return 0;
            }
            let (hit, key) = match self.cfg.puct {
                Some(_) => self.expand_from_cache(0),
                None => (None, None),
            };
            if hit.is_none() {
                self.flights.push(Flight {
                    node: 0,
                    path: Vec::new(),
                    key,
                });
                return 1;
            }
            // As in `apply_batch_rows`: the root evaluation is not a simulation.
            self.start_root_phases();
            self.nodes[0].visits = 1;
            self.left_ready = false;
        }
        if self.cfg.puct.is_some() {
            return self.prepare_batch_puct(max);
        }

        loop {
            if !self.left_ready {
                if !self.open_phase() {
                    self.finished = true;
                    return 0;
                }
                self.left_ready = true;
            }

            // Deal the batch out in rounds, one simulation per contender in
            // each, so it is spread as evenly as the contenders allow. A
            // simulation that ends without the network is backed up on the
            // spot, and its contender starts the next one.
            let mut blocked = vec![false; self.contenders.len()];
            'deal: for _ in 0..per_contender.max(1) {
                let before = self.flights.len();
                // `slot` indexes `contenders`, `left` and `blocked` alike.
                #[allow(clippy::needless_range_loop)]
                for slot in 0..self.contenders.len() {
                    if self.flights.len() >= max {
                        break 'deal;
                    }
                    while self.left[slot] > 0 && !blocked[slot] {
                        self.left[slot] -= 1;
                        self.sims_done += 1;
                        match self.descend(self.contenders[slot]) {
                            Descent::Leaf(node) => {
                                for &(n, e) in &self.path {
                                    self.nodes[n as usize].edges[e].inflight += 1;
                                }
                                let path = self.keep_path();
                                self.flights.push(Flight { node, path, key: None });
                                break;
                            }
                            Descent::Settled => {}
                            Descent::Collision(_) => {
                                // The subtree has nowhere new to go until a
                                // result comes back. Hand the visit back.
                                self.left[slot] += 1;
                                self.sims_done -= 1;
                                blocked[slot] = true;
                            }
                        }
                    }
                }
                if self.flights.len() == before {
                    break;
                }
            }
            if !self.flights.is_empty() {
                return self.flights.len();
            }

            // Nothing in flight and nothing left to start: the phase is over.
            // The same test, in the same place, as `next_root_edge`.
            if self.sims_done >= self.cfg.sims || self.contenders.len() <= 1 {
                self.finished = true;
                return 0;
            }
            self.halve();
            self.left_ready = false;
        }
    }

    /// [`Search::prepare_batch`] under PUCT: simulations start from the root
    /// one after another, each counting the ones before it as visits in
    /// flight, until `max` of them wait on the network.
    ///
    /// A simulation that arrives at a leaf already waiting has found nothing
    /// to evaluate. Its path is kept in flight while the batch is gathered
    /// all the same, which is what sends the next one somewhere else. A
    /// batch made mostly of those would be a search of where the network is
    /// slow rather than of the position, so after a quarter of `max`
    /// ([`Search::set_collisions`]) the batch goes out as it is.
    fn prepare_batch_puct(&mut self, max: usize) -> usize {
        if self.levels.is_some() {
            return self.prepare_batch_levels(max);
        }
        let allowed = self.allowed(max);
        // Leaves found in the cache cost no call, so a walk through cached
        // ground could go on for a long time before `max` leaves need one.
        // After this many of them the call returns with the leaves it has,
        // which may be none, so that the caller, who may be watching a
        // clock, gets its turn.
        let patience = (32 * max).max(64);
        let mut from_cache = 0;
        let mut rested = false;
        while self.flights.len() < max {
            let Some(edge) = self.next_root_edge() else {
                break;
            };
            self.sims_done += 1;
            match self.descend(edge) {
                Descent::Leaf(node) => {
                    let (hit, key) = self.expand_from_cache(node);
                    if let Some(value) = hit {
                        self.backup(node, value);
                        from_cache += 1;
                        if from_cache >= patience {
                            rested = true;
                            break;
                        }
                        continue;
                    }
                    for &(n, e) in &self.path {
                        self.nodes[n as usize].edges[e].inflight += 1;
                    }
                    let path = self.keep_path();
                    self.flights.push(Flight { node, path, key });
                }
                Descent::Settled => {}
                Descent::Collision(_) => {
                    self.sims_done -= 1;
                    if self.phantoms.len() == allowed {
                        break;
                    }
                    for &(n, e) in &self.path {
                        self.nodes[n as usize].edges[e].inflight += 1;
                    }
                    let path = self.keep_path();
                    self.phantoms.push(Phantom { path, visits: 1 });
                }
            }
        }
        self.close_batch(rested)
    }

    /// The end of a PUCT batch's gathering, however it was gathered: stop
    /// counting the simulations that found nothing to evaluate, and with no
    /// leaf to send say whether the search is over. Returns the leaves
    /// waiting.
    ///
    /// The simulations that ran into waiting leaves were counted in flight
    /// to send the rest of the batch elsewhere. That is all they are for.
    /// Kept until the batch came back, as they were at first, they changed
    /// nothing as long as a batch was answered before the next was asked
    /// for; but a batch gathered while this one is out would have been
    /// steered away from where they went by visits that never bring a value
    /// back. Measured at 25,600 nodes with 256 leaves a call and one batch
    /// out, that put the root's visit shares 0.14 from the narrow search's
    /// in total variation, against 0.08 with them taken back here
    /// (`bench/results/2026-12-30-tree-threads`). The leaves themselves
    /// stay counted until their results arrive.
    fn close_batch(&mut self, rested: bool) -> usize {
        #[cfg(test)]
        {
            self.collided = self.phantoms.iter().map(|p| p.visits).sum();
        }
        let phantoms = std::mem::take(&mut self.phantoms);
        self.take_back(phantoms);
        if self.flights.is_empty() && self.waiting.is_empty() {
            // Out of budget, or the root is settled -- or resting, and then
            // the search is not over.
            self.finished = !rested;
        }
        self.flights.len()
    }

    /// How many simulations of a batch of `max` may run into waiting leaves
    /// before it goes out as it is.
    fn allowed(&self, max: usize) -> usize {
        (max * self.collisions as usize).div_ceil(100).max(1)
    }

    /// How many simulations of a batch may run into leaves that are waiting
    /// before the batch goes out as it is, as a percentage of the size
    /// asked for: 25 unless set, between 1 and 100. Under PUCT, batched;
    /// the halving search has no collisions.
    ///
    /// Each such simulation is counted in flight while the batch is
    /// gathered, so the more of them a batch may have, the fuller it gets
    /// and the further from the best lines its last leaves are chosen.
    pub fn set_collisions(&mut self, percent: u32) {
        self.collisions = percent.clamp(1, 100);
    }

    /// See [`Search::set_collisions`].
    pub fn collisions(&self) -> u32 {
        self.collisions
    }

    /// Stop counting `phantoms` as visits in flight.
    fn take_back(&mut self, phantoms: Vec<Phantom>) {
        for Phantom { path, visits } in phantoms {
            for &(n, e) in &path {
                self.nodes[n as usize].edges[e].inflight -= visits;
            }
            self.spare_paths.push(path);
        }
    }

    /// Share out the current phase's visits, exactly as `next_root_edge`
    /// would walk them: `visits_each` per contender in order, until the
    /// budget runs out. False when there is nothing to search.
    fn open_phase(&mut self) -> bool {
        if self.sims_done >= self.cfg.sims || self.contenders.len() <= 1 {
            return false;
        }
        let mut budget = self.cfg.sims - self.sims_done;
        let each = self.visits_each;
        self.left = self
            .contenders
            .iter()
            .map(|_| {
                let visits = each.min(budget);
                budget -= visits;
                visits
            })
            .collect();
        true
    }

    /// The positions waiting for the network, in the order
    /// [`Search::apply_batch`] expects their results.
    pub fn batch_positions(&self) -> impl Iterator<Item = &G> {
        self.flights.iter().map(|f| &self.nodes[f.node as usize].pos)
    }

    /// Feed back the evaluations for [`Search::batch_positions`]: `logits`
    /// holds one full policy vector per position, `values` one value each,
    /// from that position's mover perspective. With several batches out,
    /// these are the results of the oldest.
    pub fn apply_batch(&mut self, logits: &[f32], values: &[f32]) {
        debug_assert_eq!(logits.len(), values.len() * G::POLICY_LEN);
        self.apply_batch_rows(values, |k| Logits::Full(&logits[k * G::POLICY_LEN..(k + 1) * G::POLICY_LEN]));
    }

    /// [`Search::apply_batch`] given only what it reads: row k of `legal`,
    /// `width` to a row, holds position k's logits at the indices
    /// [`Search::batch_policy_indices`] listed for it, in that order. The
    /// rest of a row is padding.
    pub fn apply_batch_legal(&mut self, legal: &[f32], width: usize, values: &[f32]) {
        debug_assert_eq!(legal.len(), values.len() * width);
        self.apply_batch_rows(values, |k| Logits::Legal(&legal[k * width..(k + 1) * width]));
    }

    fn apply_batch_rows<'a>(&mut self, values: &[f32], row: impl Fn(usize) -> Logits<'a> + Sync) {
        if self.levels.is_some() && self.cfg.puct.is_some() {
            return self.apply_batch_levels(values, row);
        }
        let flights = match self.waiting.pop_front() {
            Some(batch) => batch,
            None => std::mem::take(&mut self.flights),
        };
        debug_assert_eq!(values.len(), flights.len());
        for (k, flight) in flights.into_iter().enumerate() {
            self.expand_node(flight.node, row(k), values[k], flight.key);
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
    }

    /// A copy of the path just walked, for a simulation that has to wait. The
    /// buffer comes from the ones earlier simulations have finished with.
    fn keep_path(&mut self) -> Vec<(u32, usize)> {
        let mut path = self.spare_paths.pop().unwrap_or_default();
        path.clear();
        path.extend_from_slice(&self.path);
        path
    }

    /// How many batches are out: handed out and not yet applied.
    pub fn batches_out(&self) -> usize {
        self.waiting.len() + usize::from(!self.flights.is_empty())
    }

    /// Feed back an evaluation for [`Search::pending`].
    ///
    /// `logits` is the full policy vector; only the legal entries are read.
    /// `value` is from the pending position's mover perspective, in [-1, 1].
    pub fn apply(&mut self, logits: &[f32], value: f32) {
        debug_assert_eq!(logits.len(), G::POLICY_LEN);
        self.apply_logits(Logits::Full(logits), value);
    }

    /// [`Search::apply`] given only the logits at the indices
    /// [`Search::pending_policy_indices`] listed, in that order.
    pub fn apply_legal(&mut self, legal: &[f32], value: f32) {
        self.apply_logits(Logits::Legal(legal), value);
    }

    fn apply_logits(&mut self, logits: Logits<'_>, value: f32) {
        let idx = self.pending;
        prof_time!("ns_expand_node", self.expand_node(idx, logits, value, None));

        if idx == 0 {
            self.start_root_phases();
            // The root evaluation is not a simulation; it does not count against
            // the budget and nothing is backed up through it.
            self.nodes[0].visits = 1;
            return;
        }
        prof_time!("ns_backup", self.backup(idx, value));
    }

    /// `keep` is the key to put this evaluation in the cache under, for one
    /// that came from the network.
    fn expand_node(&mut self, idx: u32, logits: Logits<'_>, value: f32, keep: Option<u64>) {
        let node = &mut self.nodes[idx as usize];
        node.value = value;
        node.expanded = true;

        if node.terminal.is_some() {
            return;
        }

        // The move list was generated when this node was created; only a node
        // that somehow has none regenerates it.
        let mut moves = std::mem::take(&mut self.nodes[idx as usize].moves);
        if moves.is_empty() {
            self.nodes[idx as usize].pos.expand(&mut moves);
        }
        // The buffer is kept from node to node.
        let mut keys = std::mem::take(&mut self.keys);
        let edges = Self::make_edges(self.cfg.puct, &self.nodes[idx as usize].pos, &moves, logits, &mut keys);
        if let (Some(_), Some(key), Some(cache)) = (self.cfg.puct, keep, &self.cache) {
            cache.lock().unwrap().insert(key, value, keys.iter().map(|k| k.1));
        }
        self.keys = keys;
        self.nodes[idx as usize].edges = edges;
        self.order_edges(idx);
    }

    /// The edges of a position with these legal moves, from the network's
    /// logits for it. Under PUCT `keys` is left holding a prior and the raw
    /// logit for every move, in the moves' order.
    fn make_edges(
        puct: Option<Puct>,
        pos: &G,
        moves: &[G::Move],
        logits: Logits<'_>,
        keys: &mut Vec<(f32, f32)>,
    ) -> Vec<Edge<G>> {
        let logit_of = |i: usize, mv: G::Move| match logits {
            Logits::Full(row) => row[pos.policy_index(mv)],
            Logits::Legal(row) => row[i],
        };
        let edge = |mv: G::Move, logit: f32, prior: f32| Edge {
            mv,
            logit,
            prior,
            child: NO_CHILD,
            visits: 0,
            inflight: 0,
            value_sum: 0.0,
            proven: None,
        };
        match puct {
            None => moves
                .iter()
                .enumerate()
                .map(|(i, &mv)| edge(mv, logit_of(i, mv), 0.0))
                .collect(),
            Some(p) => {
                // `softmax(logits / temperature)` over the legal moves.
                keys.clear();
                keys.extend(moves.iter().enumerate().map(|(i, &mv)| {
                    let raw = logit_of(i, mv);
                    (raw / p.policy_temperature, raw)
                }));
                let max = keys.iter().map(|k| k.0).fold(f32::NEG_INFINITY, f32::max);
                if max.is_finite() {
                    let mut sum = 0.0f32;
                    for k in keys.iter_mut() {
                        k.0 = (k.0 - max).exp();
                        sum += k.0;
                    }
                    if sum > 0.0 {
                        for k in keys.iter_mut() {
                            k.0 /= sum;
                        }
                    }
                } else {
                    let even = 1.0 / keys.len() as f32;
                    keys.iter_mut().for_each(|k| k.0 = even);
                }
                moves
                    .iter()
                    .zip(keys.iter())
                    .map(|(&mv, &(prior, raw))| edge(mv, raw, prior))
                    .collect()
            }
        }
    }

    /// Under PUCT, keep the front of a node's edges in order of falling
    /// prior, one edge further than simulations have taken them: that is as
    /// far as [`Search::select_puct`] reads. Each step brings the likeliest
    /// of the rest forward. Only edges no simulation has taken are moved, so
    /// no path or flight holds an index that changes.
    fn order_edges(&mut self, node: u32) {
        if self.cfg.puct.is_none() {
            return;
        }
        let n = &mut self.nodes[node as usize];
        order_front(&mut n.edges, n.taken, &mut n.ordered);
    }

    fn create_child(&mut self, node: u32, edge: usize) -> u32 {
        let mut pos = self.nodes[node as usize].pos.clone();
        pos.play(self.nodes[node as usize].edges[edge].mv);
        let mut moves = Vec::with_capacity(48); // one allocation for all but the fullest boards
        let terminal = pos.expand(&mut moves);
        let id = self.nodes.len() as u32;
        self.nodes.push(Node {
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
        });
        self.nodes[node as usize].edges[edge].child = id;
        // A terminal child settles this edge for good: the outcome is stated from
        // the child's mover's point of view, so it flips for the parent.
        if let Some(o) = terminal {
            self.nodes[node as usize].edges[edge].proven = Some(o.flip());
        }
        id
    }

    /// Propagate `value` (from `leaf`'s mover perspective) back to the root,
    /// flipping sign at each ply.
    fn backup(&mut self, leaf: u32, value: f32) {
        self.nodes[leaf as usize].visits += 1;
        let mut v = value;
        for i in (0..self.path.len()).rev() {
            let (node, edge) = self.path[i];
            v = -v; // now from `node`'s mover perspective
            let e = &mut self.nodes[node as usize].edges[edge];
            e.visits += 1;
            e.value_sum += v;
            self.nodes[node as usize].visits += 1;
        }
        self.propagate_proven();
    }

    /// Carry proven results up the path just walked.
    ///
    /// Runs after every backup and stops as soon as a node's status is unchanged,
    /// since nothing above it can change either.
    fn propagate_proven(&mut self) {
        for i in (0..self.path.len()).rev() {
            let (node, edge) = self.path[i];

            let child = self.nodes[node as usize].edges[edge].child;
            if child != NO_CHILD {
                if let Some(p) = self.nodes[child as usize].proven {
                    // The child states its result for its own mover; the parent
                    // sees the opposite.
                    self.nodes[node as usize].edges[edge].proven = Some(p.flip());
                }
            }
            // An edge's proof is only ever set on the path being backed up,
            // here or in `create_child`, and the node is solved again at
            // once. So if this edge is unproven, no edge of the node has
            // changed since it was last solved, and nothing above has either.
            if self.nodes[node as usize].edges[edge].proven.is_none() {
                return;
            }

            let solved = self.solve(node);
            if solved == self.nodes[node as usize].proven {
                return;
            }
            self.nodes[node as usize].proven = solved;
        }
    }

    /// What the rules guarantee at `node`, given what its edges have proven.
    ///
    /// One winning move is enough to prove a win. Proving a loss needs *every*
    /// move settled and losing -- a single unexplored move might save the game.
    fn solve(&self, node: u32) -> Option<Outcome> {
        let n = &self.nodes[node as usize];
        if n.edges.is_empty() {
            return n.terminal;
        }
        let mut all_settled = true;
        let mut can_draw = false;
        for e in &n.edges {
            match e.proven {
                Some(Outcome::Win) => return Some(Outcome::Win),
                Some(Outcome::Draw) => can_draw = true,
                Some(Outcome::Loss) => {}
                None => all_settled = false,
            }
        }
        if !all_settled {
            return None;
        }
        Some(if can_draw {
            Outcome::Draw
        } else {
            Outcome::Loss
        })
    }

    // --- root: Gumbel top-k then sequential halving -------------------------

    fn start_root_phases(&mut self) {
        let n_legal = self.nodes[0].edges.len();
        if self.cfg.puct.is_some() {
            // No sampling and no phases: every root move stays in play.
            self.contenders = (0..n_legal).collect();
            return;
        }
        let m = self.cfg.max_considered.min(n_legal).max(1);

        // Gumbel-top-k: sampling m actions without replacement from softmax(logits)
        // is exactly taking the top m of `logit + gumbel`.
        // Keyed up front, not recomputed inside the comparator: the comparator
        // runs O(n log n) times and each call costs two logarithms.
        let keys: Vec<f32> = (0..n_legal).map(|i| self.root_gumbel_score(i)).collect();
        let mut ranked: Vec<usize> = (0..n_legal).collect();
        ranked.sort_by(|&a, &b| {
            keys[b]
                .partial_cmp(&keys[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        ranked.truncate(m);
        self.contenders = ranked;

        self.phases = (usize::BITS - (m - 1).leading_zeros()).max(1);
        self.begin_phase();
    }

    /// `g(a) + logit(a)`, before any search information.
    #[inline]
    fn root_gumbel_score(&self, edge: usize) -> f32 {
        let e = &self.nodes[0].edges[edge];
        self.gumbel_at(self.nodes[0].pos.policy_index(e.mv)) + e.logit
    }

    /// `g(a) + logit(a) + sigma(q(a))` for every root edge, the ranking used for
    /// sequential halving and for the final choice.
    ///
    /// Computed for all edges at once because the sigma transform rescales
    /// across the node, so an edge's score is not a function of that edge alone.
    ///
    /// Under PUCT the ranking is the visit count, with the value to separate
    /// equal counts: the move the search kept coming back to, not the one
    /// whose few visits happened to go well.
    fn root_scores(&self) -> Vec<f32> {
        if self.cfg.puct.is_some() {
            return self.nodes[0]
                .edges
                .iter()
                .map(|e| {
                    let by_value = 0.25 * (e.q().unwrap_or(-1.0) + 1.0);
                    e.visits as f32 + by_value + match e.proven {
                        Some(Outcome::Win) => PROVEN,
                        Some(Outcome::Loss) => -PROVEN,
                        _ => 0.0,
                    }
                })
                .collect();
        }
        let sigma = self.sigma_completed(0);
        (0..self.nodes[0].edges.len())
            .map(|i| {
                let base = self.root_gumbel_score(i) + sigma[i];
                base + match self.nodes[0].edges[i].proven {
                    Some(Outcome::Win) => PROVEN,
                    Some(Outcome::Loss) => -PROVEN,
                    _ => 0.0,
                }
            })
            .collect()
    }

    fn begin_phase(&mut self) {
        let m = self.contenders.len() as u32;
        self.visits_each = (self.cfg.sims / (self.phases * m.max(1))).max(1);
        self.cursor = 0;
        self.visits_done = 0;
    }

    /// Which root edge the next simulation belongs to, or `None` when the
    /// budget is spent or a single action has won.
    fn next_root_edge(&mut self) -> Option<usize> {
        if self.cfg.puct.is_some() {
            // A root the rules have settled needs no more simulations.
            if self.sims_done >= self.cfg.sims || self.nodes[0].proven.is_some() {
                return None;
            }
            return Some(self.select_puct(0));
        }
        loop {
            if self.sims_done >= self.cfg.sims || self.contenders.len() <= 1 {
                return None;
            }
            if self.cursor >= self.contenders.len() {
                self.halve();
                continue;
            }
            let edge = self.contenders[self.cursor];
            self.visits_done += 1;
            if self.visits_done >= self.visits_each {
                self.cursor += 1;
                self.visits_done = 0;
            }
            return Some(edge);
        }
    }

    /// Drop the worse half of the contenders and start the next phase.
    fn halve(&mut self) {
        let scores = self.root_scores();
        let mut ranked = std::mem::take(&mut self.contenders);
        ranked.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let keep = ranked.len().div_ceil(2).max(1);
        ranked.truncate(keep);
        self.contenders = ranked;
        self.begin_phase();
    }

    // --- interior selection --------------------------------------------------

    /// `argmax_a [ pi'(a) - N(a) / (1 + sum_b N(b)) ]`.
    ///
    /// Picks whichever action the improved policy wants more of than it has
    /// already received -- a deterministic rule, with no exploration constant to
    /// tune.
    fn select_interior(&mut self, node: u32) -> usize {
        prof_count!("n_improved_policy", 1);
        let improved = prof_time!("ns_improved_policy", self.improved_policy(node));
        let n = &self.nodes[node as usize];
        // Simulations still waiting for the network count as visits here, and
        // nowhere else: the values and the improved policy use results only.
        let total: u32 = n.edges.iter().map(|e| e.visits + e.inflight).sum();
        let denom = 1.0 + total as f32;

        // Revisiting a settled move learns nothing, so spend the budget on moves
        // that are still open -- unless every move is settled.
        let all_settled = n.edges.iter().all(|e| e.proven.is_some());

        let mut best: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in n.edges.iter().enumerate() {
            if e.proven.is_some() && !all_settled {
                continue;
            }
            let score = improved[i] - (e.visits + e.inflight) as f32 / denom;
            if best.is_none() || score > best_score {
                best_score = score;
                best = Some(i);
            }
        }
        best.unwrap_or(0)
    }

    /// `argmax_a [ Q(a) + c * P(a) * sqrt(N) / (1 + N(a)) ]`, as Lc0 computes
    /// it, at the root and below.
    ///
    /// `Q` of a move not yet tried is the node's own value less the
    /// first-play reduction; of a settled move, its exact result. Simulations
    /// still waiting for the network count in `N(a)` and nowhere else.
    fn select_puct(&self, node: u32) -> usize {
        let p = self.cfg.puct.expect("PUCT selection without its constants");
        let n = &self.nodes[node as usize];
        // Every edge a simulation has taken lies before `taken`. The edge at
        // `taken` has never been tried, neither has any after it, and none of
        // those has a higher prior (`order_edges`): they all score the same
        // value for an untried move plus a share of exploration that falls
        // with the prior. So that one stands for all of them, and the scan
        // ends there instead of at the last legal move.
        let live = &n.edges[..(n.taken as usize + 1).min(n.edges.len())];

        let (mut visits, mut value_sum, mut tried) = (0u32, 0.0f32, 0.0f32);
        for e in live {
            if e.visits > 0 {
                visits += e.visits;
                value_sum += e.value_sum;
                tried += e.prior;
            }
        }
        // This node's value for its mover: its own evaluation and every
        // result backed up through it.
        let here = (n.value + value_sum) / (1.0 + visits as f32);
        let untried = here - p.fpu_reduction * tried.sqrt();
        let c = p.cpuct + p.cpuct_factor * ((n.visits as f32 + p.cpuct_base) / p.cpuct_base).ln();
        let explore = c * (visits.max(1) as f32).sqrt();

        let score = |e: &Edge<G>| {
            let q = match e.proven {
                Some(o) => o.value(),
                None => e.q().unwrap_or(untried),
            };
            q + explore * e.prior / (1.0 + (e.visits + e.inflight) as f32)
        };
        let mut best = 0;
        let mut best_score = f32::NEG_INFINITY;
        for (i, e) in live.iter().enumerate() {
            let s = score(e);
            if s > best_score {
                best_score = s;
                best = i;
            }
        }
        // In tests, hold the short scan to the full one at every step.
        #[cfg(test)]
        for (i, e) in n.edges.iter().enumerate().skip(live.len()) {
            assert!(e.visits == 0 && e.inflight == 0 && e.proven.is_none(), "edge {i} was taken");
            assert!(score(e) <= best_score, "edge {i} past the scan scores higher");
        }
        best
    }

    /// Each root move's share of the visits; the prior before any.
    fn visit_shares(&self) -> Vec<f32> {
        let total: u32 = self.nodes[0].edges.iter().map(|e| e.visits).sum();
        if total == 0 {
            return self.priors(0);
        }
        self.nodes[0]
            .edges
            .iter()
            .map(|e| e.visits as f32 / total as f32)
            .collect()
    }

    // --- the completed-Q machinery ------------------------------------------

    /// The sigma-transformed completed Q value for every edge of `node`.
    ///
    /// Three things happen here, and all three are load-bearing:
    ///
    /// 1. **Completion** -- edges the search never visited take `v_mix` rather
    ///    than the raw network value, so they are judged against what the search
    ///    has since learned.
    /// 2. **Rescaling** to [0, 1] across the node's edges. Without this the term
    ///    below dwarfs the logits and the improved policy degenerates to a
    ///    one-hot on argmax-Q.
    /// 3. **Visit scaling** -- `(c_visit + max_visits) * c_scale`, so the search
    ///    signal grows relative to the prior as evidence accumulates.
    fn sigma_completed(&self, node: u32) -> Vec<f32> {
        let priors = self.priors(node);
        let fallback = self.v_mix(node, &priors);
        let n = &self.nodes[node as usize];

        let mut q: Vec<f32> = n.edges.iter().map(|e| e.q().unwrap_or(fallback)).collect();
        rescale_unit(&mut q);

        let max_visits = n.edges.iter().map(|e| e.visits).max().unwrap_or(0);
        let scale = (self.cfg.c_visit + max_visits as f32) * self.cfg.c_scale;
        for v in &mut q {
            *v *= scale;
        }
        q
    }

    /// The value estimate used for actions the search never tried.
    ///
    /// Mixes the node's own network value with the visited children's Q,
    /// weighted by how much of the prior mass those children cover. Using the
    /// raw network value instead would systematically misrank unvisited actions
    /// once the search has learned something.
    fn v_mix(&self, node: u32, priors: &[f32]) -> f32 {
        let n = &self.nodes[node as usize];
        let total_visits: u32 = n.edges.iter().map(|e| e.visits).sum();
        if total_visits == 0 {
            return n.value;
        }

        let mut visited_prior = 0.0f32;
        let mut weighted_q = 0.0f32;
        for (i, e) in n.edges.iter().enumerate() {
            if let Some(q) = e.q() {
                visited_prior += priors[i];
                weighted_q += priors[i] * q;
            }
        }
        if visited_prior <= 0.0 {
            return n.value;
        }
        (n.value + total_visits as f32 * (weighted_q / visited_prior)) / (1.0 + total_visits as f32)
    }

    /// `pi' = softmax(logits + sigma(completedQ))`, with proven results honoured.
    ///
    /// When the search has proven a win, the training target says so outright.
    /// Softening it would teach the policy that a forced mate is merely a good
    /// idea.
    fn improved_policy(&self, node: u32) -> Vec<f32> {
        let n = &self.nodes[node as usize];

        let wins: Vec<usize> = n
            .edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.proven == Some(Outcome::Win))
            .map(|(i, _)| i)
            .collect();
        if !wins.is_empty() {
            let mut out = vec![0.0; n.edges.len()];
            let share = 1.0 / wins.len() as f32;
            for i in wins {
                out[i] = share;
            }
            return out;
        }

        let sigma = prof_time!("ns_sigma_completed", self.sigma_completed(node));
        let mut scored: Vec<f32> = n
            .edges
            .iter()
            .zip(&sigma)
            .map(|(e, &s)| e.logit + s)
            .collect();

        // Moves proven to lose get no mass -- unless every move loses, in which
        // case there is nothing left to prefer and the ordinary ranking stands.
        let losing: Vec<bool> = n
            .edges
            .iter()
            .map(|e| e.proven == Some(Outcome::Loss))
            .collect();
        if losing.iter().any(|&l| l) && !losing.iter().all(|&l| l) {
            for (i, &l) in losing.iter().enumerate() {
                if l {
                    scored[i] = f32::NEG_INFINITY;
                }
            }
        }
        softmax(&scored)
    }

    /// `softmax(logits)` over the legal moves at `node`.
    fn priors(&self, node: u32) -> Vec<f32> {
        let logits: Vec<f32> = self.nodes[node as usize]
            .edges
            .iter()
            .map(|e| e.logit)
            .collect();
        softmax(&logits)
    }

    // --- keeping the tree between moves --------------------------------------

    /// The position being searched.
    pub fn root(&self) -> &G {
        &self.nodes[0].pos
    }

    /// Make the position `moves` lead to from the root the new root, keep
    /// the tree below it with everything the search learned there, drop the
    /// rest, and search on to a budget of `sims`. PUCT only. With no moves
    /// the whole tree is kept and only the budget changes.
    ///
    /// A node below the root and the root keep the same books -- one visit
    /// for the node's own evaluation and one for each simulation through it
    /// -- and PUCT selects at both by the same rule, so the node becomes the
    /// root as it is. One leaf at a time, the search from here is the one a
    /// new search of that position would be after as many simulations as
    /// the node has behind it; `advancing_is_the_search_of_the_new_root`
    /// holds it to that, bit for bit.
    ///
    /// The budget counts the simulations kept, as a node limit does in Lc0:
    /// [`Search::simulations`] starts at the visits of the new root's moves
    /// and the search ends when it reaches `sims`. A tree that already has
    /// that many gives its answer without another simulation.
    ///
    /// Returns false, with the search as it was, when there is nothing to
    /// keep or the tree is not at rest: under the halving search, when a
    /// move is not legal or was never tried, when the position reached has
    /// not been evaluated or ends the game, and while any simulation is
    /// waiting for the network.
    pub fn advance(&mut self, moves: &[G::Move], sims: u32) -> bool {
        if self.cfg.puct.is_none()
            || !self.flights.is_empty()
            || !self.phantoms.is_empty()
            || !self.waiting.is_empty()
            // One leaf at a time keeps no list of what is out: between
            // `prepare` and `apply` the leaf is `pending`, not yet expanded.
            || !self.nodes[self.pending as usize].expanded
        {
            return false;
        }
        let mut target = 0u32;
        for &mv in moves {
            match self.nodes[target as usize].edges.iter().find(|e| e.mv == mv) {
                Some(e) if e.child != NO_CHILD => target = e.child,
                _ => return false,
            }
        }
        let root = &self.nodes[target as usize];
        if !root.expanded || root.terminal.is_some() {
            return false;
        }

        // The index each kept node moves to; `NO_CHILD` for the rest. A
        // child is created after its parent, so one pass in arena order
        // comes to every kept node after its parent has marked it, and
        // numbering them in that order puts the new root first.
        let mut index = vec![NO_CHILD; self.nodes.len()];
        index[target as usize] = 0;
        let mut kept = 0u32;
        for i in target as usize..self.nodes.len() {
            if index[i] == NO_CHILD {
                continue;
            }
            index[i] = kept;
            kept += 1;
            for e in &self.nodes[i].edges {
                if e.inflight != 0 {
                    return false;
                }
                if e.child != NO_CHILD {
                    index[e.child as usize] = 0; // marked; numbered when the pass gets there
                }
            }
        }

        // Close the gaps in place: a node is about a kilobyte, and the room
        // the dropped ones leave is where the search to come grows.
        let mut at = 0;
        self.nodes.retain_mut(|node| {
            let keep = index[at] != NO_CHILD;
            at += 1;
            if keep {
                for e in node.edges.iter_mut().filter(|e| e.child != NO_CHILD) {
                    e.child = index[e.child as usize];
                }
            }
            keep
        });

        self.cfg.sims = sims;
        // What `sims_done` is at any root: every simulation ends in one
        // visit to one of its moves.
        self.sims_done = self.nodes[0].edges.iter().map(|e| e.visits).sum();
        self.finished = false;
        self.pending = 0;
        self.path.clear();
        self.start_root_phases();
        true
    }

    // --- results -------------------------------------------------------------

    /// The chosen move and the improved-policy training target.
    ///
    /// The target is a full-length policy vector with zeros off the legal moves,
    /// ready to be a cross-entropy target against the network's masked output.
    pub fn result(&self) -> (G::Move, Vec<f32>) {
        let root = &self.nodes[0];
        assert!(root.expanded, "search never ran");

        let scores = self.root_scores();
        let best = *self
            .contenders
            .iter()
            .max_by(|&&a, &&b| {
                scores[a]
                    .partial_cmp(&scores[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("root has at least one legal move");

        let improved = self.root_policy();
        let mut target = vec![0.0f32; G::POLICY_LEN];
        for (i, e) in root.edges.iter().enumerate() {
            target[root.pos.policy_index(e.mv)] = improved[i];
        }
        (root.edges[best].mv, target)
    }

    /// What the search concluded about the root moves, as a distribution: the
    /// improved policy, or under PUCT the share of visits.
    fn root_policy(&self) -> Vec<f32> {
        if self.cfg.puct.is_some() {
            self.visit_shares()
        } else {
            self.improved_policy(0)
        }
    }

    /// Root value estimate after search, from the root mover's perspective.
    pub fn root_value(&self) -> f32 {
        let priors = self.priors(0);
        self.v_mix(0, &priors)
    }

    /// Simulations behind the root's statistics: the ones this search ran
    /// and, after [`Search::advance`], the ones it kept.
    pub fn simulations(&self) -> u32 {
        self.sims_done
    }

    pub fn nodes_allocated(&self) -> usize {
        self.nodes.len()
    }

    /// A result the rules guarantee at the root, if the search has found one.
    pub fn proven(&self) -> Option<Outcome> {
        self.nodes[0].proven
    }

    /// Per-root-move detail, ordered best first.
    ///
    /// Returns `(move, improved policy, visits, Q, proven)` for every legal root
    /// move. This is what a GUI needs for `info multipv`: it turns the search's
    /// opinion of *each* move into something a person can look at, rather than
    /// only the one it settled on.
    pub fn root_detail(&self) -> Vec<RootMove<G>> {
        let improved = self.root_policy();
        let scores = self.root_scores();
        let mut rows: Vec<(usize, f32)> = (0..self.nodes[0].edges.len())
            .map(|i| (i, scores[i]))
            .collect();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let priors = self.priors(0);
        rows.into_iter()
            .map(|(i, _)| {
                let e = &self.nodes[0].edges[i];
                (e.mv, improved[i], priors[i], e.visits, e.q(), e.proven)
            })
            .collect()
    }
}

/// [`Search::order_edges`] on the edges themselves: bring the likeliest of
/// the rest forward until `ordered` of them are in order, one more than
/// `taken`.
fn order_front<G: Game>(edges: &mut [Edge<G>], taken: u32, ordered: &mut u32) {
    let want = (taken as usize + 1).min(edges.len());
    while (*ordered as usize) < want {
        let from = *ordered as usize;
        let mut best = from;
        for i in from + 1..edges.len() {
            if edges[i].prior > edges[best].prior {
                best = i;
            }
        }
        edges.swap(from, best);
        *ordered += 1;
    }
}

/// Min-max rescale to [0, 1] in place.
///
/// When every value is equal there is no preference to express, so the result is
/// flat zeros rather than an arbitrary spread.
fn rescale_unit(xs: &mut [f32]) {
    let min = xs.iter().copied().fold(f32::INFINITY, f32::min);
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = max - min;
    if range > 1e-8 {
        for x in xs.iter_mut() {
            *x = (*x - min) / range;
        }
    } else {
        xs.fill(0.0);
    }
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![1.0 / xs.len() as f32; xs.len()];
    }
    let mut out: Vec<f32> = xs.iter().map(|&x| (x - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    if sum > 0.0 {
        for v in &mut out {
            *v /= sum;
        }
    }
    out
}

/// xorshift64*, seeded explicitly so self-play runs are reproducible.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in (0, 1).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // 24 bits of mantissa, shifted off zero so the logs below stay finite.
        let bits = (self.next_u64() >> 40) as f32;
        (bits + 0.5) / (1u32 << 24) as f32
    }

    /// A standard Gumbel(0, 1) draw.
    #[inline]
    pub fn gumbel(&mut self) -> f32 {
        -(-self.next_f32().ln()).ln()
    }

    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::connect4::Connect4;

    /// A stand-in network: uniform policy, and a value read straight off the
    /// board so tests exercise search rather than learning.
    fn flat_eval<G: Game>(_pos: &G) -> (Vec<f32>, f32) {
        (vec![0.0; G::POLICY_LEN], 0.0)
    }

    fn run<G: Game>(
        root: G,
        cfg: Config,
        seed: u64,
        eval: impl Fn(&G) -> (Vec<f32>, f32),
    ) -> Search<G> {
        let mut rng = Rng::new(seed);
        let mut s = Search::new(root, cfg, &mut rng);
        while s.prepare() == Status::NeedsEval {
            let (logits, value) = eval(s.pending());
            s.apply(&logits, value);
        }
        s
    }

    /// A deterministic stand-in network: logits and value are a hash of the
    /// observation, so two searches meet the same "network" whatever order
    /// they ask in.
    fn hashed_eval<G: Game>(pos: &G) -> (Vec<f32>, f32) {
        let mut obs = vec![0.0f32; crate::game::obs_len::<G>()];
        pos.encode(&mut obs);
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, &x) in obs.iter().enumerate() {
            if x != 0.0 {
                h = (h ^ (i as u64) ^ ((x.to_bits() as u64) << 32)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        let mut next = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h >> 40) as f32 / (1u32 << 24) as f32
        };
        let logits = (0..G::POLICY_LEN).map(|_| 4.0 * next() - 2.0).collect();
        (logits, 1.6 * next() - 0.8)
    }

    fn run_batched<G: Game>(
        root: G,
        cfg: Config,
        seed: u64,
        max: usize,
        eval: impl Fn(&G) -> (Vec<f32>, f32),
    ) -> (Search<G>, Vec<usize>) {
        run_wide(root, cfg, seed, max, 1, eval)
    }

    /// As `run_batched`, with up to `per` leaves waiting under one contender.
    fn run_wide<G: Game>(
        root: G,
        cfg: Config,
        seed: u64,
        max: usize,
        per: usize,
        eval: impl Fn(&G) -> (Vec<f32>, f32),
    ) -> (Search<G>, Vec<usize>) {
        let mut rng = Rng::new(seed);
        let mut s = Search::new(root, cfg, &mut rng);
        let mut sizes = Vec::new();
        loop {
            let n = s.prepare_batch(max, per);
            if n == 0 {
                break;
            }
            // No leaf is asked for twice in one call.
            let mut seen: Vec<u32> = s.flights.iter().map(|f| f.node).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), n, "a leaf appears twice in a batch");
            sizes.push(n);
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = eval(pos);
                logits.extend(l);
                values.push(v);
            }
            assert_eq!(values.len(), n);
            s.apply_batch(&logits, &values);
        }
        (s, sizes)
    }

    /// Everything a caller can read from a finished search.
    fn outcome_of<G: Game>(s: &Search<G>) -> (G::Move, Vec<f32>, Vec<RootMove<G>>, u32, Option<Outcome>, f32)
    where
        G::Move: PartialEq + std::fmt::Debug,
    {
        let (mv, target) = s.result();
        (mv, target, s.root_detail(), s.simulations(), s.proven(), s.root_value())
    }

    fn assert_batching_changes_nothing<G: Game>(root: G, sims: &[u32], considered: &[usize])
    where
        G::Move: PartialEq + std::fmt::Debug,
    {
        for &sims in sims {
            for &max_considered in considered {
                for root_noise in [false, true] {
                    for seed in 0..3 {
                        let cfg = Config {
                            sims,
                            max_considered,
                            root_noise,
                            ..Config::default()
                        };
                        let one = outcome_of(&run(root.clone(), cfg, seed, hashed_eval));
                        for max in [1usize, 2, 3, 5, 64] {
                            let (s, sizes) = run_batched(root.clone(), cfg, seed, max, hashed_eval);
                            assert!(sizes.iter().all(|&n| n <= max), "a batch exceeded {max}");
                            assert_eq!(
                                outcome_of(&s),
                                one,
                                "sims {sims} considered {max_considered} noise {root_noise} seed {seed} max {max}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Handing out several leaves at once reorders simulations between root
    /// contenders and must change nothing else: same move, same training
    /// target, same visits and values on every root move, to the last bit.
    #[test]
    fn batched_search_is_the_same_search() {
        let sims = [1, 2, 5, 7, 16, 32, 33, 64, 200, 1000];
        for moves in [&[][..], &[3, 3], &[3, 0, 3, 1, 3], &[3, 0, 3, 1, 3, 2], &[0, 1, 2, 4, 5, 6]] {
            let pos = Connect4::from_moves(moves).unwrap();
            assert_batching_changes_nothing(pos, &sims, &[2, 7, 16]);
        }
    }

    #[test]
    fn batched_chess_search_is_the_same_search() {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(99);
        let mut pos = ChessPos::new();
        let mut moves = Vec::new();
        for ply in 0..40 {
            if ply % 8 == 0 {
                assert_batching_changes_nothing(pos.clone(), &[1, 20, 31, 64, 128, 196, 500], &[8, 32]);
            }
            if pos.expand(&mut moves).is_some() {
                break;
            }
            pos.play(moves[rng.below(moves.len())]);
        }
    }

    /// The indices handed out for a batch are all that `apply_batch` reads: a
    /// search fed NaN at every other index is the same search. This is what
    /// lets the play engine bring back only the legal moves' logits.
    #[test]
    fn batch_policy_indices_are_all_that_is_read() {
        use crate::chess::ChessPos;
        for puct in [None, Some(Puct::default())] {
            let cfg = Config {
                sims: 300,
                max_considered: 16,
                root_noise: false,
                puct,
                ..Config::default()
            };
            let dense = outcome_of(&run_wide(ChessPos::new(), cfg, 7, 32, 4, hashed_eval).0);
            let mut rng = Rng::new(7);
            let mut s = Search::new(ChessPos::new(), cfg, &mut rng);
            loop {
                let n = s.prepare_batch(32, 4);
                if n == 0 {
                    break;
                }
                let (mut idx, mut lens) = (Vec::new(), Vec::new());
                s.batch_policy_indices(&mut idx, &mut lens);
                assert_eq!(lens.len(), n);
                let (mut logits, mut values) = (Vec::new(), Vec::new());
                let mut at = 0;
                for (pos, &len) in s.batch_positions().zip(&lens) {
                    let (full, v) = hashed_eval(pos);
                    let mut row = vec![f32::NAN; full.len()];
                    for &i in &idx[at..at + len as usize] {
                        row[i as usize] = full[i as usize];
                    }
                    at += len as usize;
                    logits.extend(row);
                    values.push(v);
                }
                assert_eq!(at, idx.len());
                s.apply_batch(&logits, &values);
            }
            assert_eq!(outcome_of(&s), dense);

            // And handed over as nothing but those logits, in that order.
            let mut rng = Rng::new(7);
            let mut s = Search::new(ChessPos::new(), cfg, &mut rng);
            loop {
                let n = s.prepare_batch(32, 4);
                if n == 0 {
                    break;
                }
                let (mut idx, mut lens) = (Vec::new(), Vec::new());
                s.batch_policy_indices(&mut idx, &mut lens);
                let width = *lens.iter().max().unwrap() as usize + 3;
                let (mut legal, mut values) = (vec![f32::NAN; n * width], Vec::new());
                let mut at = 0;
                for (k, (pos, &len)) in s.batch_positions().zip(&lens).enumerate() {
                    let (full, v) = hashed_eval(pos);
                    for j in 0..len as usize {
                        legal[k * width + j] = full[idx[at + j] as usize];
                    }
                    at += len as usize;
                    values.push(v);
                }
                s.apply_batch_legal(&legal, width, &values);
            }
            assert_eq!(outcome_of(&s), dense);
        }
    }

    /// The point of it: the first halving phase visits every contender once
    /// and nothing in it depends on a result, so it is one network call.
    #[test]
    fn the_first_phase_is_one_batch() {
        use crate::chess::ChessPos;
        let cfg = Config {
            sims: 128,
            max_considered: 32,
            root_noise: false,
            ..Config::default()
        };
        let (s, sizes) = run_batched(ChessPos::new(), cfg, 1, 64, hashed_eval);
        // The root alone, then all 20 legal moves of the start position.
        assert_eq!(&sizes[..2], &[1, 20]);
        let calls = sizes.len() as u32;
        assert!(calls * 3 < s.simulations(), "{calls} calls for {} simulations", s.simulations());
    }

    /// Several leaves under one contender: a different search, held to what
    /// must survive. It spends the budget the exact search spends, gives
    /// every first-phase contender the same visits, leaves nothing marked as
    /// waiting, and needs far fewer calls.
    #[test]
    fn wide_batches_keep_the_books() {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(5);
        let mut pos = ChessPos::new();
        let mut moves = Vec::new();
        for ply in 0..24 {
            if ply % 6 == 0 {
                for (sims, per) in [(64u32, 2usize), (320, 4), (800, 16), (800, 64)] {
                    let cfg = Config {
                        sims,
                        max_considered: 32,
                        root_noise: false,
                        ..Config::default()
                    };
                    let exact = run(pos.clone(), cfg, 3, hashed_eval);
                    let (narrow, narrow_sizes) = run_batched(pos.clone(), cfg, 3, 32, hashed_eval);
                    let (wide, sizes) = run_wide(pos.clone(), cfg, 3, 32, per, hashed_eval);
                    assert_eq!(wide.simulations(), exact.simulations(), "sims {sims} per {per}");
                    assert!(sizes.iter().all(|&n| n <= 32));
                    assert!(
                        wide.nodes.iter().all(|n| n.edges.iter().all(|e| e.inflight == 0)),
                        "a simulation is still marked as waiting"
                    );
                    let visits: u32 = wide.nodes[0].edges.iter().map(|e| e.visits).sum();
                    assert_eq!(visits, wide.simulations());
                    // Root visits are set by the halving schedule; only which
                    // contenders survive may differ.
                    let sorted = |s: &Search<ChessPos>| {
                        let mut v: Vec<u32> = s.nodes[0].edges.iter().map(|e| e.visits).collect();
                        v.sort_unstable();
                        v
                    };
                    assert_eq!(sorted(&wide), sorted(&exact), "sims {sims} per {per}");
                    assert_eq!(narrow.simulations(), exact.simulations());
                    if sims >= 320 {
                        assert!(
                            sizes.len() * 3 < narrow_sizes.len() * 2,
                            "{} calls wide, {} narrow",
                            sizes.len(),
                            narrow_sizes.len()
                        );
                    }
                }
            }
            if pos.expand(&mut moves).is_some() {
                break;
            }
            pos.play(moves[rng.below(moves.len())]);
        }
    }

    /// The tactical tests again, with a full subtree's worth of leaves
    /// waiting at once: a win in one is still found, a threat still blocked.
    #[test]
    fn wide_batches_still_see_tactics() {
        let win = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        let threat = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
        for per in [2usize, 4, 16] {
            let mut blocked = 0;
            for seed in 0..20 {
                let cfg = Config { sims: 64, max_considered: 7, ..Config::default() };
                let (s, _) = run_wide(win, cfg, seed, 32, per, flat_eval);
                assert_eq!(s.result().0, 3, "per {per} seed {seed} missed the winning move");
                let cfg = Config { sims: 128, ..cfg };
                let (s, _) = run_wide(threat, cfg, seed, 32, per, flat_eval);
                blocked += (s.result().0 == 3) as u32;
            }
            assert!(blocked >= 18, "per {per}: only blocked {blocked}/20 times");
        }
    }

    #[test]
    fn respects_the_simulation_budget() {
        for sims in [2u32, 8, 32, 64, 200] {
            let cfg = Config {
                sims,
                ..Config::default()
            };
            let s = run(Connect4::new(), cfg, 7, flat_eval);
            assert!(
                s.simulations() <= sims,
                "used {} of {sims}",
                s.simulations()
            );
        }
    }

    #[test]
    fn produces_a_normalised_policy_target() {
        let s = run(Connect4::new(), Config::default(), 11, flat_eval);
        let (mv, target) = s.result();
        assert!(mv < 7);
        assert_eq!(target.len(), Connect4::POLICY_LEN);
        let sum: f32 = target.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "target sums to {sum}");
        assert!(target.iter().all(|&p| p >= 0.0));
    }

    #[test]
    fn target_is_zero_on_illegal_moves() {
        // Fill column 0 so it is not playable.
        let mut pos = Connect4::new();
        for _ in 0..6 {
            pos.play(0);
        }
        let s = run(pos, Config::default(), 3, flat_eval);
        let (_, target) = s.result();
        assert_eq!(target[0], 0.0, "illegal column carries probability");
        let sum: f32 = target.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    /// The sharpest correctness check available without a trained network: with
    /// a *uniform* policy and no value signal, search alone must still find a
    /// move that wins on the spot.
    /// Without root noise the search is a function of the position alone:
    /// every seed picks the same move and gives the same target. With noise a
    /// flat prior lets the seed decide, so the switch must actually bite.
    #[test]
    fn without_root_noise_the_seed_does_not_matter() {
        let pos = Connect4::from_moves(&[3, 3]).unwrap();
        let quiet = Config { sims: 32, max_considered: 7, root_noise: false, ..Config::default() };
        let (mv0, t0) = run(pos, quiet, 0, flat_eval).result();
        for seed in 1..20 {
            let (mv, t) = run(pos, quiet, seed, flat_eval).result();
            assert_eq!(mv, mv0, "seed {seed} changed the move");
            assert_eq!(t, t0, "seed {seed} changed the target");
        }
        let noisy = Config { root_noise: true, ..quiet };
        let moves: std::collections::HashSet<_> =
            (0..20).map(|seed| run(pos, noisy, seed, flat_eval).result().0).collect();
        assert!(moves.len() > 1, "root noise had no effect");
    }

    #[test]
    fn finds_an_immediate_win() {
        // First player has three in column 3 with the fourth available.
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        assert!(pos.is_winning_move(3), "test position is wrong");

        let cfg = Config {
            sims: 64,
            max_considered: 7,
            ..Config::default()
        };
        for seed in 0..20 {
            let s = run(pos, cfg, seed, flat_eval);
            let (mv, _) = s.result();
            assert_eq!(mv, 3, "seed {seed} missed the winning move");
        }
    }

    /// Symmetrically: it must see the opponent's threat and block it.
    #[test]
    fn blocks_an_immediate_threat() {
        // Second player to move; first player threatens to complete column 3.
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
        let cfg = Config {
            sims: 128,
            max_considered: 7,
            ..Config::default()
        };
        let mut blocked = 0;
        for seed in 0..20 {
            let s = run(pos, cfg, seed, flat_eval);
            let (mv, _) = s.result();
            if mv == 3 {
                blocked += 1;
            }
        }
        assert!(blocked >= 18, "only blocked {blocked}/20 times");
    }

    #[test]
    fn a_forced_position_returns_its_only_move() {
        // Every column full except one.
        let mut pos = Connect4::new();
        for col in 0..6 {
            for _ in 0..6 {
                if pos.outcome().is_some() {
                    break;
                }
                pos.play(col as u8);
            }
        }
        if pos.outcome().is_none() {
            let mut legal = Vec::new();
            pos.legal_moves(&mut legal);
            if legal.len() == 1 {
                let s = run(pos, Config::default(), 5, flat_eval);
                let (mv, _) = s.result();
                assert_eq!(mv, legal[0]);
            }
        }
    }

    /// Search must exploit a value signal even when the policy is uniform.
    #[test]
    fn follows_the_value_signal() {
        // Reward the mover for holding the centre column.
        fn centre_eval(pos: &Connect4) -> (Vec<f32>, f32) {
            let mut v: f32 = 0.0;
            for row in 0..6 {
                match pos.cell(row, 3) {
                    'x' => v += 0.2,
                    'o' => v -= 0.2,
                    _ => {}
                }
            }
            (vec![0.0; 7], v.clamp(-1.0, 1.0))
        }

        let cfg = Config {
            sims: 64,
            max_considered: 7,
            ..Config::default()
        };
        let mut centre = 0;
        for seed in 0..20 {
            let s = run(Connect4::new(), cfg, seed, centre_eval);
            if s.result().0 == 3 {
                centre += 1;
            }
        }
        assert!(centre >= 15, "took the centre only {centre}/20 times");
    }

    #[test]
    fn gumbel_draws_look_like_gumbel() {
        let mut rng = Rng::new(42);
        let n = 200_000;
        let mut sum = 0.0f64;
        for _ in 0..n {
            let g = rng.gumbel();
            assert!(g.is_finite(), "gumbel produced {g}");
            sum += g as f64;
        }
        // Mean of Gumbel(0,1) is Euler-Mascheroni, ~0.5772.
        let mean = sum / n as f64;
        assert!((mean - 0.5772).abs() < 0.02, "mean was {mean}");
    }

    #[test]
    fn rescale_maps_to_the_unit_interval() {
        let mut v = vec![-1.0, 0.0, 1.0];
        rescale_unit(&mut v);
        assert_eq!(v, vec![0.0, 0.5, 1.0]);

        // All equal means no preference to express, not an arbitrary spread.
        let mut flat = vec![0.7, 0.7, 0.7];
        rescale_unit(&mut flat);
        assert_eq!(flat, vec![0.0, 0.0, 0.0]);

        let mut one = vec![3.0];
        rescale_unit(&mut one);
        assert_eq!(one, vec![0.0]);
    }

    /// When search has learned nothing, the improved policy must be the prior.
    ///
    /// This is the invariant that the sigma transform broke: with raw Q values
    /// and a unit scale, the term reached ~60 against O(1) logits and the target
    /// collapsed onto argmax-Q, discarding the network's policy entirely.
    #[test]
    fn an_uninformative_search_returns_the_prior() {
        // Strongly peaked prior on column 5, and a value function that says
        // nothing at all.
        fn peaked(_pos: &Connect4) -> (Vec<f32>, f32) {
            let mut logits = vec![0.0; 7];
            logits[5] = 3.0;
            (logits, 0.0)
        }

        let cfg = Config {
            sims: 32,
            max_considered: 7,
            ..Config::default()
        };
        let s = run(Connect4::new(), cfg, 4, peaked);
        let (_, target) = s.result();

        // softmax([0,0,0,0,0,3,0]) puts ~0.71 on column 5.
        let expected = 3.0f32.exp() / (3.0f32.exp() + 6.0);
        assert!(
            (target[5] - expected).abs() < 0.05,
            "prior was distorted: {:.3} vs expected {:.3}",
            target[5],
            expected
        );
    }

    /// With a uniform prior and a wide spread of Q values, the target should be
    /// peaked but not degenerate -- the sigma term is bounded by construction.
    #[test]
    fn the_target_stays_a_distribution_not_a_one_hot() {
        // Values that differ sharply by position, so Q spans a wide range.
        fn spread(pos: &Connect4) -> (Vec<f32>, f32) {
            let v = if pos.plies().is_multiple_of(2) {
                0.9
            } else {
                -0.9
            };
            (vec![0.0; 7], v)
        }

        let cfg = Config {
            sims: 32,
            max_considered: 7,
            ..Config::default()
        };
        let s = run(Connect4::new(), cfg, 9, spread);
        let (_, target) = s.result();
        let max = target.iter().copied().fold(0.0f32, f32::max);
        assert!(
            max < 0.999,
            "target collapsed to a one-hot ({max:.4}); sigma is unbounded again"
        );
        let sum: f32 = target.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }

    /// The test the whole change exists for: a certain win must beat a confident
    /// wrong opinion. The network here is adversarial -- it puts a large logit on
    /// a losing move and none on the winning one.
    #[test]
    fn a_proven_win_beats_a_confidently_wrong_network() {
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        assert!(pos.is_winning_move(3), "test position is wrong");

        fn adversarial(p: &Connect4) -> (Vec<f32>, f32) {
            let mut logits = vec![0.0; 7];
            logits[3] = -8.0; // hates the winning move
            logits[6] = 8.0; // loves a pointless one
                             // ...and is confidently wrong about the value, too
            (
                logits,
                if p.plies().is_multiple_of(2) {
                    0.95
                } else {
                    -0.95
                },
            )
        }

        let cfg = Config {
            sims: 32,
            max_considered: 7,
            ..Config::default()
        };
        for seed in 0..25 {
            let s = run(pos, cfg, seed, adversarial);
            assert_eq!(
                s.result().0,
                3,
                "seed {seed} was talked out of a forced win"
            );
            assert_eq!(s.proven(), Some(Outcome::Win));
        }
    }

    /// The training target should state the proven result, not hedge it.
    #[test]
    fn a_proven_win_becomes_the_policy_target() {
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        let cfg = Config {
            sims: 32,
            max_considered: 7,
            ..Config::default()
        };
        let s = run(pos, cfg, 3, flat_eval);
        let (_, target) = s.result();
        assert!(
            target[3] > 0.99,
            "target hedged a forced win: {:.3}",
            target[3]
        );
    }

    /// The mirror: a move that hands the opponent an immediate win must be
    /// avoided.
    ///
    /// Proving a *loss* is strictly harder than proving a win. A winning move is
    /// itself terminal, so one visit settles it. A losing move is not: the search
    /// has to descend into it, expand it, and reach the opponent's winning reply
    /// before the edge is settled -- and it must do that for *every* alternative
    /// before the position is solved.
    ///
    /// So it is budget-dependent, and sharply so. Measured over 100 seeds on this
    /// position: 16 sims blocks 18% of the time, 32 sims 40%, 64 sims 62%, and
    /// 128 sims 100% with the target fully settled. The threshold below is that
    /// measurement, not a guess.
    #[test]
    fn a_proven_loss_is_avoided() {
        // Second player to move; first player threatens to complete column 3.
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
        let cfg = Config {
            sims: 128,
            max_considered: 7,
            ..Config::default()
        };
        for seed in 0..40 {
            let s = run(pos, cfg, seed, flat_eval);
            let (mv, target) = s.result();
            assert_eq!(mv, 3, "seed {seed} allowed a forced loss");
            assert!(
                target[3] > 0.9,
                "seed {seed}: target hedged a solved position ({:.3})",
                target[3]
            );
        }
    }

    /// A position where every move loses must still return a legal move rather
    /// than falling over.
    #[test]
    fn a_lost_position_still_returns_a_move() {
        // Column 3 has three in a row for the opponent and two ways to finish.
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 6]).unwrap();
        let cfg = Config {
            sims: 32,
            max_considered: 7,
            ..Config::default()
        };
        let s = run(pos, cfg, 1, flat_eval);
        let (mv, target) = s.result();
        let mut legal = Vec::new();
        pos.legal_moves(&mut legal);
        assert!(legal.contains(&mv));
        let sum: f32 = target.iter().sum();
        assert!((sum - 1.0).abs() < 1e-3, "target sums to {sum}");
    }

    #[test]
    fn terminal_root_completes_without_evaluation() {
        let pos = Connect4::from_moves(&[3, 4, 3, 4, 3, 4, 3]).unwrap();
        assert!(pos.outcome().is_some());
        let mut rng = Rng::new(1);
        let mut s = Search::new(pos, Config::default(), &mut rng);
        assert_eq!(s.prepare(), Status::Complete);
    }

    // --- the PUCT rule -------------------------------------------------------

    fn puct(sims: u32) -> Config {
        Config {
            sims,
            puct: Some(Puct::default()),
            ..Config::default()
        }
    }

    #[test]
    fn puct_spends_the_whole_budget() {
        use crate::chess::ChessPos;
        for sims in [1u32, 2, 8, 64, 200, 801] {
            let s = run(ChessPos::new(), puct(sims), 7, hashed_eval);
            assert_eq!(s.simulations(), sims);
            let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
            assert_eq!(visits, sims, "root visits and simulations disagree");
        }
    }

    #[test]
    fn puct_plays_the_most_visited_move() {
        use crate::chess::ChessPos;
        for sims in [16u32, 100, 800] {
            let s = run(ChessPos::new(), puct(sims), 0, hashed_eval);
            let (mv, target) = s.result();
            let most = s.nodes[0].edges.iter().max_by_key(|e| e.visits).unwrap();
            let played = s.nodes[0].edges.iter().find(|e| e.mv == mv).unwrap();
            assert_eq!(played.visits, most.visits, "sims {sims}");
            // The target is the share of visits.
            let root = &s.nodes[0];
            let share = target[root.pos.policy_index(mv)];
            assert!((share - played.visits as f32 / sims as f32).abs() < 1e-6);
            assert!((target.iter().sum::<f32>() - 1.0).abs() < 1e-4);
            // The first row a GUI sees is the move played.
            assert_eq!(s.root_detail()[0].0, mv);
        }
    }

    #[test]
    fn puct_does_not_read_the_seed_or_the_root_noise() {
        use crate::chess::ChessPos;
        let a = outcome_of(&run(ChessPos::new(), puct(200), 1, hashed_eval));
        let noisy = Config { root_noise: false, max_considered: 2, ..puct(200) };
        let b = outcome_of(&run(ChessPos::new(), noisy, 99, hashed_eval));
        assert_eq!(a, b);
    }

    #[test]
    fn puct_one_leaf_at_a_time_is_the_same_search_either_way() {
        use crate::chess::ChessPos;
        for sims in [1u32, 33, 400] {
            let one = outcome_of(&run(ChessPos::new(), puct(sims), 0, hashed_eval));
            let (s, sizes) = run_batched(ChessPos::new(), puct(sims), 0, 1, hashed_eval);
            assert!(sizes.iter().all(|&n| n == 1));
            assert_eq!(outcome_of(&s), one, "sims {sims}");
        }
        let one = outcome_of(&run(Connect4::new(), puct(300), 0, hashed_eval));
        let (s, _) = run_batched(Connect4::new(), puct(300), 0, 1, hashed_eval);
        assert_eq!(outcome_of(&s), one);
    }

    #[test]
    fn puct_batches_keep_the_books() {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(5);
        let mut pos = ChessPos::new();
        let mut moves = Vec::new();
        for ply in 0..24 {
            if ply % 6 == 0 {
                for (sims, max) in [(64u32, 8usize), (800, 32), (800, 128)] {
                    let (s, sizes) = run_batched(pos.clone(), puct(sims), 3, max, hashed_eval);
                    assert_eq!(s.simulations(), sims, "sims {sims} max {max}");
                    assert!(sizes.iter().all(|&n| n <= max));
                    assert!(
                        s.nodes.iter().all(|n| n.edges.iter().all(|e| e.inflight == 0)),
                        "a simulation is still marked as waiting"
                    );
                    assert!(s.phantoms.is_empty());
                    let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
                    assert_eq!(visits, sims);
                    // The point of batching: far fewer calls than simulations.
                    if sims == 800 {
                        assert!(sizes.len() < 200, "{} calls for 800 simulations", sizes.len());
                    }
                }
            }
            if pos.expand(&mut moves).is_some() {
                break;
            }
            pos.play(moves[rng.below(moves.len())]);
        }
    }

    /// A "network" that reads the cache key and nothing else, as the cache
    /// takes it to: the same position by another road gets the same answer.
    fn keyed_eval<G: Game>(pos: &G) -> (Vec<f32>, f32) {
        let mut h = pos.eval_key().expect("a game with keys") | 1;
        let mut next = move || {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            (h >> 40) as f32 / (1u32 << 24) as f32
        };
        let logits = (0..G::POLICY_LEN).map(|_| 4.0 * next() - 2.0).collect();
        (logits, 1.6 * next() - 0.8)
    }

    /// A PUCT search driven in batches of up to `max`, with or without a
    /// cache. Returns the search and how many positions went to the network.
    fn run_cached<G: Game>(
        root: G,
        sims: u32,
        max: usize,
        cache: Option<&SharedEvalCache>,
    ) -> (Search<G>, usize) {
        let mut s = Search::new(root, puct(sims), &mut Rng::new(1));
        if let Some(c) = cache {
            s.set_cache(c.clone());
        }
        let mut asked = 0;
        while !s.is_complete() {
            if s.prepare_batch(max, 1) == 0 {
                continue; // done, or a rest in cached ground
            }
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = keyed_eval(pos);
                logits.extend(l);
                values.push(v);
            }
            asked += values.len();
            s.apply_batch(&logits, &values);
        }
        (s, asked)
    }

    fn midgame() -> crate::chess::ChessPos {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(8);
        let mut pos = ChessPos::new();
        let mut moves = Vec::new();
        for _ in 0..12 {
            assert!(pos.expand(&mut moves).is_none());
            pos.play(moves[rng.below(moves.len())]);
        }
        pos
    }

    #[test]
    fn one_leaf_at_a_time_the_cache_changes_nothing_but_the_calls() {
        // A leaf found in the cache is expanded and backed up where the
        // network's answer would have been, so the search is the same search.
        for root in [crate::chess::ChessPos::new(), midgame()] {
            let (plain, asked_plain) = run_cached(root.clone(), 3000, 1, None);
            let cache = EvalCache::shared(1 << 20);
            let (kept, asked_kept) = run_cached(root, 3000, 1, Some(&cache));
            assert_eq!(outcome_of(&kept), outcome_of(&plain));
            assert_eq!(asked_plain, 3001); // the root and every simulation
            let c = cache.lock().unwrap();
            // Transpositions: the same position by another order of moves.
            assert!(c.hits > 0, "3000 simulations met no position twice");
            assert_eq!(asked_kept as u64 + c.hits, 3001);
            assert_eq!(c.len(), asked_kept);
        }
    }

    #[test]
    fn a_search_repeated_asks_the_network_nothing() {
        let cache = EvalCache::shared(1 << 20);
        let (first, asked) = run_cached(midgame(), 800, 1, Some(&cache));
        assert!(asked > 700);
        let (again, asked) = run_cached(midgame(), 800, 1, Some(&cache));
        assert_eq!(asked, 0, "the root and every leaf were in the cache");
        assert_eq!(outcome_of(&again), outcome_of(&first));
        // Wider calls choose other leaves, most of them known all the same.
        let (wide, asked) = run_cached(midgame(), 800, 32, Some(&cache));
        assert_eq!(wide.simulations(), 800);
        assert!(asked < 400, "{asked} positions asked for with the tree in the cache");
    }

    #[test]
    fn the_next_move_starts_from_what_the_last_search_learned() {
        // Play the move the search chose and a reply it looked at: most of
        // the new search's first leaves were evaluated by the old one.
        let cache = EvalCache::shared(1 << 20);
        let root = midgame();
        let (first, _) = run_cached(root.clone(), 2000, 16, Some(&cache));
        let (mv, _) = first.result();
        let mut pos = root;
        pos.play(mv);
        let (reply, _) = run_cached(pos.clone(), 2000, 16, Some(&cache));
        pos.play(reply.result().0);
        let before = cache.lock().unwrap().hits;
        let (_, asked) = run_cached(pos, 400, 16, Some(&cache));
        let hits = cache.lock().unwrap().hits - before;
        assert!(hits > 100, "{hits} of 400 simulations found their leaf, {asked} asked for");
    }

    #[test]
    fn cached_wide_batches_keep_the_books() {
        let cache = EvalCache::shared(1 << 20);
        for (sims, max) in [(64u32, 8usize), (800, 32), (800, 128), (800, 32)] {
            let (s, asked) = run_cached(midgame(), sims, max, Some(&cache));
            assert_eq!(s.simulations(), sims, "sims {sims} max {max}");
            assert!(asked <= sims as usize + 1);
            assert!(
                s.nodes.iter().all(|n| n.edges.iter().all(|e| e.inflight == 0)),
                "a simulation is still marked as waiting"
            );
            assert!(s.phantoms.is_empty() && s.flights.is_empty());
            let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
            assert_eq!(visits, sims);
        }
    }

    #[test]
    fn the_caller_gets_a_turn_while_cached_ground_is_walked() {
        // A warm cache and a narrow call: the walk comes back to the caller
        // every so often, not at the end of what the cache knows. The second
        // search is the first one again and then 5,000 simulations more.
        let cache = EvalCache::shared(1 << 20);
        run_cached(midgame(), 20_000, 1, Some(&cache));
        let mut s = Search::new(midgame(), puct(25_000), &mut Rng::new(1));
        s.set_cache(cache.clone());
        let (mut most, mut rests, mut asked) = (0, 0, 0);
        while !s.is_complete() {
            let before = s.simulations();
            let n = s.prepare_batch(1, 1);
            most = most.max(s.simulations() - before);
            if n == 0 {
                rests += usize::from(!s.is_complete());
                continue;
            }
            asked += n;
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = keyed_eval(pos);
                logits.extend(l);
                values.push(v);
            }
            s.apply_batch(&logits, &values);
        }
        assert_eq!(s.simulations(), 25_000);
        assert!(most <= 64 + 1, "{most} simulations in one call of one leaf");
        assert!(rests >= 20_000 / 64, "{rests} rests in 20,000 cached simulations");
        assert!(asked > 0 && asked <= 5000, "{asked} leaves asked for past the old tree");
    }

    #[test]
    fn a_full_cache_drops_its_oldest() {
        let mut c = EvalCache::new(2);
        let mut row = Vec::new();
        c.insert(1, 0.1, [1.0f32, 2.0].into_iter());
        c.insert(2, 0.2, [3.0f32].into_iter());
        c.insert(1, 0.9, [9.0f32, 9.0].into_iter()); // already there: kept as it was
        assert_eq!(c.get(1, 2, &mut row), Some(0.1));
        assert_eq!(row, [1.0, 2.0]);
        c.insert(3, 0.3, [4.0f32].into_iter());
        assert_eq!(c.len(), 2);
        assert_eq!(c.get(1, 2, &mut row), None);
        assert_eq!(c.get(2, 1, &mut row), Some(0.2));
        assert_eq!(c.get(3, 1, &mut row), Some(0.3));
        // Another number of legal moves is another position.
        assert_eq!(c.get(3, 2, &mut row), None);
        assert_eq!((c.lookups, c.hits), (5, 3));
        c.clear();
        assert!(c.is_empty() && c.get(2, 1, &mut row).is_none());
        let mut none = EvalCache::new(0);
        none.insert(1, 0.1, [1.0f32].into_iter());
        assert!(none.is_empty());
    }

    #[test]
    fn a_position_seen_before_has_its_own_key() {
        use crate::chess::ChessPos;
        let mut pos = ChessPos::new();
        let first = pos.eval_key();
        let mut moves = Vec::new();
        for uci in ["g1f3", "g8f6", "f3g1", "f6g8"] {
            pos.expand(&mut moves);
            let mv = *moves.iter().find(|m| m.to_uci(shakmaty::CastlingMode::Standard).to_string() == uci).unwrap();
            pos.play(mv);
        }
        assert!(first.is_some());
        assert_ne!(pos.eval_key(), first, "the start position, the second time");
        assert_eq!(ChessPos::new().eval_key(), first);
    }

    /// Drive a PUCT search with up to `depth` batches out at once: a batch
    /// is asked for before the oldest one's results are fed back, as an
    /// engine does that walks the tree while the network works. Returns the
    /// search and the size of every batch.
    fn run_overlapped<G: Game>(
        root: G,
        cfg: Config,
        max: usize,
        depth: usize,
        eval: impl Fn(&G) -> (Vec<f32>, f32),
    ) -> (Search<G>, Vec<usize>) {
        let mut rng = Rng::new(0);
        let mut s = Search::new(root, cfg, &mut rng);
        let sizes = finish_overlapped(&mut s, max, depth, eval);
        (s, sizes)
    }

    /// Run a search that is under way to its end as `run_overlapped` drives
    /// one. Returns the size of every batch.
    fn finish_overlapped<G: Game>(
        s: &mut Search<G>,
        max: usize,
        depth: usize,
        eval: impl Fn(&G) -> (Vec<f32>, f32),
    ) -> Vec<usize> {
        let mut out: VecDeque<(Vec<f32>, Vec<f32>)> = VecDeque::new();
        let mut sizes = Vec::new();
        loop {
            let n = if out.len() < depth { s.prepare_batch(max, 1) } else { 0 };
            if n > 0 {
                sizes.push(n);
                let (mut logits, mut values) = (Vec::new(), Vec::new());
                for pos in s.batch_positions() {
                    let (l, v) = eval(pos);
                    logits.extend(l);
                    values.push(v);
                }
                assert_eq!(values.len(), n);
                out.push_back((logits, values));
                assert_eq!(s.batches_out(), out.len());
                if out.len() < depth {
                    continue;
                }
            }
            let Some((logits, values)) = out.pop_front() else {
                break;
            };
            s.apply_batch(&logits, &values);
        }
        assert!(s.is_complete());
        sizes
    }

    /// Asking for a batch while others are out must keep every count right:
    /// the whole budget spent, nothing left marked as waiting, and the root's
    /// visits adding up.
    #[test]
    fn overlapped_puct_batches_keep_the_books() {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(5);
        let mut pos = ChessPos::new();
        let mut moves = Vec::new();
        for ply in 0..24 {
            if ply % 6 == 0 {
                for (sims, max, depth) in [(64u32, 8usize, 2usize), (800, 32, 2), (800, 128, 2), (800, 16, 4)] {
                    let (s, sizes) = run_overlapped(pos.clone(), puct(sims), max, depth, hashed_eval);
                    assert_eq!(s.simulations(), sims, "sims {sims} max {max} depth {depth}");
                    assert!(sizes.iter().all(|&n| n <= max));
                    assert!(
                        s.nodes.iter().all(|n| n.edges.iter().all(|e| e.inflight == 0)),
                        "a simulation is still marked as waiting"
                    );
                    assert!(s.phantoms.is_empty() && s.flights.is_empty() && s.waiting.is_empty());
                    let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
                    assert_eq!(visits, sims);
                }
            }
            if pos.expand(&mut moves).is_some() {
                break;
            }
            pos.play(moves[rng.below(moves.len())]);
        }
    }

    /// One batch out at a time through the overlapping driver is the plain
    /// batched search, to the last bit.
    #[test]
    fn overlap_of_one_is_the_batched_search() {
        use crate::chess::ChessPos;
        for max in [1usize, 8, 64] {
            let plain = run_batched(ChessPos::new(), puct(500), 0, max, hashed_eval).0;
            let (s, _) = run_overlapped(ChessPos::new(), puct(500), max, 1, hashed_eval);
            assert_eq!(outcome_of(&s), outcome_of(&plain), "max {max}");
        }
    }

    /// Nothing starts before the root's own evaluation is in, and the halving
    /// search never has two batches out.
    #[test]
    fn a_second_batch_waits_for_the_root() {
        use crate::chess::ChessPos;
        let mut rng = Rng::new(0);
        let mut s = Search::new(ChessPos::new(), puct(100), &mut rng);
        assert_eq!(s.prepare_batch(8, 1), 1);
        assert_eq!(s.prepare_batch(8, 1), 0);
        assert!(!s.is_complete());
        assert_eq!(s.batches_out(), 1);
        let (logits, value) = flat_eval(&ChessPos::new());
        s.apply_batch(&logits, &[value]);
        // Twenty moves at the root: eight leaves go out, and eight more can.
        assert_eq!(s.prepare_batch(8, 1), 8);
        assert_eq!(s.prepare_batch(8, 1), 8, "a second batch may start under PUCT");
        assert_eq!(s.batches_out(), 2);
        // Four moves are left; the third batch takes them and no more, since
        // everything else it reaches is a leaf already out.
        assert_eq!(s.prepare_batch(8, 1), 4);
        assert_eq!(s.prepare_batch(8, 1), 0);
        assert!(!s.is_complete());
        assert!(s.phantoms.is_empty(), "paths with no batch to carry them were not taken back");
    }

    /// Overlapped batches still find a forced win and still refuse to be
    /// talked out of it.
    #[test]
    fn overlapped_puct_takes_a_win() {
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        for (max, depth) in [(8usize, 2usize), (32, 2), (8, 4)] {
            let (s, _) = run_overlapped(pos, puct(400), max, depth, flat_eval);
            assert_eq!(s.result().0, 3, "max {max} depth {depth} missed the winning move");
            assert_eq!(s.proven(), Some(Outcome::Win));
        }
    }

    #[test]
    fn puct_takes_a_win_and_stops_looking() {
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        // A network that dislikes the winning move and is wrong about the
        // value. Dislikes, not rules out: see the module notes.
        fn adversarial(p: &Connect4) -> (Vec<f32>, f32) {
            let mut logits = vec![0.0; 7];
            logits[3] = -2.0;
            logits[6] = 2.0;
            (logits, if p.plies().is_multiple_of(2) { 0.95 } else { -0.95 })
        }
        for max in [1usize, 8, 32] {
            let (s, _) = run_batched(pos, puct(400), 0, max, flat_eval);
            assert_eq!(s.result().0, 3, "max {max} missed the winning move");
            assert_eq!(s.proven(), Some(Outcome::Win));
            assert!(s.simulations() < 400, "kept searching a won position");

            let (s, _) = run_batched(pos, puct(400), 0, max, adversarial);
            assert_eq!(s.result().0, 3, "max {max} was talked out of a forced win");
        }
    }

    #[test]
    fn puct_blocks_an_immediate_threat() {
        // Second player to move; first player threatens to complete column 3.
        let pos = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
        for max in [1usize, 8, 32] {
            let (s, _) = run_batched(pos, puct(128), 0, max, flat_eval);
            assert_eq!(s.result().0, 3, "max {max} allowed a forced loss");
        }
    }

    #[test]
    fn puct_follows_the_value_signal() {
        // Reward the mover for holding the centre column.
        fn centre_eval(pos: &Connect4) -> (Vec<f32>, f32) {
            let mut v: f32 = 0.0;
            for row in 0..6 {
                match pos.cell(row, 3) {
                    'x' => v += 0.2,
                    'o' => v -= 0.2,
                    _ => {}
                }
            }
            (vec![0.0; 7], v.clamp(-1.0, 1.0))
        }
        let s = run(Connect4::new(), puct(64), 0, centre_eval);
        assert_eq!(s.result().0, 3);

        // What sequential halving cannot do: with a clear best move, most of
        // a large budget goes into it. Halving's two finalists share under
        // half between them.
        let s = run(Connect4::new(), puct(1600), 0, centre_eval);
        let top = s.nodes[0].edges.iter().map(|e| e.visits).max().unwrap();
        assert!(top > 800, "the most visited move has {top} of 1600");
    }

    // --- keeping the tree between moves --------------------------------------

    /// The books a PUCT tree keeps while nothing waits for the network, held
    /// at every node: a visit for the node's own evaluation and one for each
    /// simulation through it, an edge as often visited as the node it leads
    /// to, proofs that agree across an edge, every node hanging from exactly
    /// one earlier node, and the root's count of simulations.
    fn assert_books<G: Game>(s: &Search<G>) {
        assert!(s.flights.is_empty() && s.phantoms.is_empty() && s.waiting.is_empty());
        let mut parents = vec![0u32; s.nodes.len()];
        for (i, n) in s.nodes.iter().enumerate() {
            assert!(n.expanded, "node {i} was never evaluated");
            let through: u32 = n.edges.iter().map(|e| e.visits).sum();
            if n.terminal.is_some() {
                assert!(n.edges.is_empty() && n.visits >= 1, "node {i}");
                assert_eq!(n.proven, n.terminal, "node {i}");
            } else {
                // A settled node is not searched again: a simulation that
                // comes to it is one more visit and none to its moves.
                assert!(n.visits > through, "node {i}: {} visits, {through} through", n.visits);
                assert!(n.proven.is_some() || n.visits == 1 + through, "node {i}");
                assert_eq!(n.proven, s.solve(i as u32), "node {i}");
            }
            let front = (n.taken as usize + 1).min(n.edges.len());
            assert!(n.ordered as usize >= front, "node {i}");
            for (k, e) in n.edges.iter().enumerate() {
                assert_eq!(e.inflight, 0, "node {i} edge {k} is marked as waiting");
                if e.child == NO_CHILD {
                    assert!(e.visits == 0 && e.proven.is_none(), "node {i} edge {k}");
                    continue;
                }
                assert!(k < n.taken as usize, "node {i} edge {k} was taken past `taken`");
                let c = e.child as usize;
                assert!(i < c && c < s.nodes.len(), "node {i} edge {k} leads to {c}");
                parents[c] += 1;
                assert_eq!(e.visits, s.nodes[c].visits, "node {i} edge {k}");
                assert_eq!(e.proven, s.nodes[c].proven.map(Outcome::flip), "node {i} edge {k}");
            }
        }
        assert_eq!(parents[0], 0);
        assert!(parents[1..].iter().all(|&p| p == 1), "a node hangs from no node or from two");
        let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
        assert_eq!(s.simulations(), visits);
    }

    /// The tree under `node` written out, every statistic to the bit, in the
    /// order a walk down the edges meets it, and how many nodes it has. Two
    /// trees that read the same are the same tree, wherever their nodes sit
    /// in the arena.
    fn subtree<G: Game>(s: &Search<G>, node: u32) -> (usize, String) {
        use std::fmt::Write;
        let (mut count, mut text, mut stack) = (0, String::new(), vec![(node, 0usize)]);
        while let Some((idx, depth)) = stack.pop() {
            let n = &s.nodes[idx as usize];
            count += 1;
            writeln!(
                text,
                "{depth} n{} v{:08x} {:?} {:?} x{} t{} o{} m{}",
                n.visits, n.value.to_bits(), n.terminal, n.proven, n.expanded, n.taken, n.ordered, n.moves.len()
            )
            .unwrap();
            for e in &n.edges {
                writeln!(
                    text,
                    " {:?} l{:08x} p{:08x} n{} w{:08x} {:?} {}",
                    e.mv, e.logit.to_bits(), e.prior.to_bits(), e.visits, e.value_sum.to_bits(), e.proven,
                    e.child != NO_CHILD
                )
                .unwrap();
            }
            stack.extend(n.edges.iter().rev().filter(|e| e.child != NO_CHILD).map(|e| (e.child, depth + 1)));
        }
        (count, text)
    }

    /// The most visited move at `node` and the node it leads to.
    fn most_visited<G: Game>(s: &Search<G>, node: u32) -> (G::Move, u32) {
        let e = s.nodes[node as usize].edges.iter().max_by_key(|e| e.visits).unwrap();
        (e.mv, e.child)
    }

    /// Run a search that is under way to its end, one leaf at a time.
    fn finish<G: Game>(s: &mut Search<G>, eval: impl Fn(&G) -> (Vec<f32>, f32)) {
        while s.prepare() == Status::NeedsEval {
            let (logits, value) = eval(s.pending());
            s.apply(&logits, value);
        }
    }

    /// The same in batches of up to `max`, with or without a cache.
    fn finish_batched<G: Game>(s: &mut Search<G>, max: usize, eval: impl Fn(&G) -> (Vec<f32>, f32)) {
        while !s.is_complete() {
            if s.prepare_batch(max, 1) == 0 {
                continue; // done, or a rest in cached ground
            }
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = eval(pos);
                logits.extend(l);
                values.push(v);
            }
            s.apply_batch(&logits, &values);
        }
    }

    /// Search `root` for `sims`, play the most visited move and the most
    /// visited reply, and hold the tree kept under them to everything it
    /// must be: the subtree as it was and nothing else, and from there the
    /// search a new one of that position is, to the last bit, both where it
    /// stands and after `more` simulations. One leaf at a time, since that
    /// is where a search does not depend on what else was waiting.
    fn assert_advancing_is_the_search_of_the_new_root<G: Game>(root: G, sims: u32, more: u32, batched: bool)
    where
        G::Move: PartialEq + std::fmt::Debug,
    {
        let search = |pos: G, sims: u32| {
            if batched {
                run_batched(pos, puct(sims), 0, 1, hashed_eval).0
            } else {
                run(pos, puct(sims), 0, hashed_eval)
            }
        };
        let go_on = |s: &mut Search<G>| {
            if batched {
                finish_batched(s, 1, hashed_eval)
            } else {
                finish(s, hashed_eval)
            }
        };
        for more in [0, more] {
            let mut s = search(root.clone(), sims);
            assert_books(&s);
            let (ours, child) = most_visited(&s, 0);
            let (theirs, target) = most_visited(&s, child);
            let node = &s.nodes[target as usize];
            assert!(node.proven.is_none(), "pick a position whose reply is not settled");
            let kept: u32 = node.edges.iter().map(|e| e.visits).sum();
            assert!(kept > sims / 50, "only {kept} of {sims} simulations to keep");
            let (visits, value) = (node.visits, node.value);
            let (size, before) = subtree(&s, target);
            assert!(size < s.nodes_allocated());

            assert!(s.advance(&[ours, theirs], kept + more));
            assert!(!s.is_complete());
            assert_eq!(s.simulations(), kept);
            assert_eq!(s.nodes_allocated(), size);
            assert_eq!((s.nodes[0].visits, s.nodes[0].value), (visits, value));
            assert_eq!(subtree(&s, 0), (size, before));
            assert_books(&s);

            go_on(&mut s);
            assert!(s.is_complete());
            // The whole budget, unless the search settled the root first.
            assert!(s.simulations() == kept + more || s.proven().is_some());
            assert_books(&s);

            let mut pos = root.clone();
            pos.play(ours);
            pos.play(theirs);
            // The root is that position, history and all: the network sees the same.
            assert_eq!(hashed_eval(s.root()), hashed_eval(&pos));
            let fresh = search(pos, kept + more);
            assert_eq!(subtree(&s, 0), subtree(&fresh, 0), "sims {sims} more {more}");
            assert_eq!(outcome_of(&s), outcome_of(&fresh), "sims {sims} more {more}");
        }
    }

    #[test]
    fn advancing_is_the_search_of_the_new_root() {
        for moves in [&[][..], &[3, 3], &[0, 1, 2, 4, 5, 6]] {
            let pos = Connect4::from_moves(moves).unwrap();
            for batched in [false, true] {
                assert_advancing_is_the_search_of_the_new_root(pos, 300, 500, batched);
                assert_advancing_is_the_search_of_the_new_root(pos, 2000, 150, batched);
            }
        }
    }

    /// King and queen against king, the kings close: mates and stalemates a
    /// few moves down every line.
    fn queen_ending() -> crate::chess::ChessPos {
        crate::chess::ChessPos::from_fen("7k/8/5K2/8/8/8/8/1Q6 w - - 0 1").unwrap()
    }

    /// Nodes under `node`, itself included, that end the game, and others
    /// the search has settled.
    fn settled_under<G: Game>(s: &Search<G>, node: u32) -> (usize, usize) {
        let (mut ended, mut proven, mut stack) = (0, 0, vec![node]);
        while let Some(i) = stack.pop() {
            let n = &s.nodes[i as usize];
            ended += usize::from(n.terminal.is_some());
            proven += usize::from(n.terminal.is_none() && n.proven.is_some());
            stack.extend(n.edges.iter().filter(|e| e.child != NO_CHILD).map(|e| e.child));
        }
        (ended, proven)
    }

    #[test]
    fn advancing_is_the_chess_search_of_the_new_root() {
        for root in [crate::chess::ChessPos::new(), midgame(), queen_ending()] {
            for batched in [false, true] {
                assert_advancing_is_the_search_of_the_new_root(root.clone(), 400, 800, batched);
                assert_advancing_is_the_search_of_the_new_root(root.clone(), 3000, 300, batched);
            }
        }
    }

    /// Finished games and proofs inside the kept tree come along as they
    /// are, and a kept root that is itself settled is the end of the search.
    #[test]
    fn a_kept_tree_keeps_its_proofs() {
        let s = run(queen_ending(), puct(4000), 0, hashed_eval);
        assert!(s.proven().is_none());
        let (_, child) = most_visited(&s, 0);
        let (_, target) = most_visited(&s, child);
        let (ended, proven) = settled_under(&s, target);
        assert!(ended >= 5 && proven >= 5, "{ended} finished games and {proven} proofs to keep");
        // That tree, held to the search of its root and searched on.
        assert_advancing_is_the_search_of_the_new_root(queen_ending(), 4000, 2000, false);
        assert_advancing_is_the_search_of_the_new_root(queen_ending(), 4000, 2000, true);

        // A position the search has settled without it ending the game,
        // and came back to afterwards, so that it has more visits than its
        // moves account for: there is nothing left to search, and the proof
        // is the answer.
        let mut s = run(queen_ending(), puct(4000), 0, hashed_eval);
        let mut stack = vec![(0u32, Vec::new())];
        let (target, line) = loop {
            let (i, line) = stack.pop().expect("no settled position that was visited again");
            let n = &s.nodes[i as usize];
            let through: u32 = n.edges.iter().map(|e| e.visits).sum();
            if i != 0 && n.terminal.is_none() && n.proven.is_some() && n.visits > 1 + through {
                break (i, line);
            }
            for e in n.edges.iter().filter(|e| e.child != NO_CHILD) {
                stack.push((e.child, [&line[..], &[e.mv]].concat()));
            }
        };
        let proof = s.nodes[target as usize].proven;
        let (size, before) = subtree(&s, target);
        assert!(s.advance(&line, 100_000));
        assert_eq!(subtree(&s, 0), (size, before));
        assert_books(&s);
        let kept = s.simulations();
        finish_batched(&mut s, 8, hashed_eval);
        assert_eq!((s.simulations(), s.nodes_allocated(), s.proven()), (kept, size, proof));
        // A new search of that position stops at the same proof, with the
        // same to say about every move.
        let mut pos = queen_ending();
        line.iter().for_each(|&mv| pos.play(mv));
        let fresh = run(pos, puct(100_000), 0, hashed_eval);
        assert_eq!(outcome_of(&s), outcome_of(&fresh));
        if proof == Some(Outcome::Win) {
            let won = s.nodes[0].edges.iter().find(|e| e.mv == s.result().0).unwrap();
            assert_eq!(won.proven, Some(Outcome::Win));
        }

        // A position that is lost, kept before the search knew it: the
        // search goes on, proves it and stops short of its budget. A longer
        // search says which reply wins.
        let lost = crate::chess::ChessPos::from_fen("8/8/8/8/4k3/8/4q3/7K w - - 0 1").unwrap();
        let long = run(lost.clone(), puct(4000), 0, hashed_eval);
        assert_eq!(long.proven(), Some(Outcome::Loss));
        let (ours, child) = most_visited(&long, 0);
        let replies = &long.nodes[child as usize].edges;
        let theirs = replies.iter().find(|e| e.proven == Some(Outcome::Win)).unwrap().mv;
        let mut s = run(lost, puct(400), 0, hashed_eval);
        assert!(s.proven().is_none());
        assert!(s.advance(&[ours, theirs], 50_000));
        assert!(s.proven().is_none() && settled_under(&s, 0).0 > 0);
        assert_books(&s);
        finish_batched(&mut s, 4, hashed_eval);
        assert_eq!(s.proven(), Some(Outcome::Loss));
        assert!(s.simulations() < 50_000);
        assert_books(&s);
    }

    /// A game played the way an engine plays one: wide batches, a cache, the
    /// tree kept from move to move. Leaves chosen while others wait make
    /// another search than the exact one, so this holds what must survive:
    /// the subtree is kept as it was, the books balance at every node before
    /// and after, the budget is the budget, and a search starts with some of
    /// it in hand -- not much of it here, where the network is a hash and
    /// the visits are spread thin.
    #[test]
    fn a_game_with_the_tree_kept_keeps_the_books() {
        let ways: [(&str, fn(&mut Search<crate::chess::ChessPos>)); 2] = [
            ("wide", |s| finish_batched(s, 32, keyed_eval)),
            ("overlapped", |s| drop(finish_overlapped(s, 16, 3, keyed_eval))),
        ];
        for (way, go_on) in ways {
            let sims = 800;
            let mut s = Search::new(crate::chess::ChessPos::new(), puct(sims), &mut Rng::new(0));
            s.set_cache(EvalCache::shared(1 << 20));
            go_on(&mut s);
            let mut carried = 0;
            for ply in 0..16 {
                assert_eq!(s.simulations(), sims, "{way} ply {ply}");
                assert_books(&s);
                let (ours, child) = most_visited(&s, 0);
                let (theirs, target) = most_visited(&s, child);
                let (size, before) = subtree(&s, target);
                assert!(s.advance(&[ours, theirs], sims), "{way} ply {ply}");
                assert_eq!(subtree(&s, 0), (size, before), "{way} ply {ply}");
                assert_eq!(s.nodes_allocated(), size);
                assert_books(&s);
                carried += s.simulations();
                go_on(&mut s);
                assert!(s.nodes_allocated() > size, "{way} ply {ply}: nothing was searched");
            }
            assert!(carried > 16 * sims / 50, "{way}: {carried} simulations kept over 16 moves");
        }
    }

    #[test]
    fn the_kept_simulations_count_against_the_budget() {
        let mut s = run(midgame(), puct(1000), 0, hashed_eval);
        let (ours, child) = most_visited(&s, 0);
        let (theirs, _) = most_visited(&s, child);
        // A budget the kept tree already holds: its answer, as it stands.
        assert!(s.advance(&[ours, theirs], 10));
        let kept = s.simulations();
        assert!(kept > 10);
        let nodes = s.nodes_allocated();
        let best = most_visited(&s, 0).0;
        assert_eq!(s.prepare_batch(8, 1), 0);
        assert!(s.is_complete());
        assert_eq!((s.simulations(), s.nodes_allocated(), s.result().0), (kept, nodes, best));
        // No moves: the same position, searched on to a larger budget.
        let before = subtree(&s, 0);
        assert!(s.advance(&[], kept + 100));
        assert_eq!(subtree(&s, 0), before);
        assert!(!s.is_complete());
        finish_batched(&mut s, 8, hashed_eval);
        assert_eq!(s.simulations(), kept + 100);
        assert_books(&s);
    }

    #[test]
    fn advance_refuses_what_it_cannot_keep() {
        use crate::chess::ChessPos;
        let eval_all = |s: &Search<ChessPos>| {
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = hashed_eval(pos);
                logits.extend(l);
                values.push(v);
            }
            (logits, values)
        };
        let undisturbed = outcome_of(&run_batched(ChessPos::new(), puct(100), 0, 8, hashed_eval).0);

        // Batches: nothing while the root is out, nothing while leaves are.
        let mut s = Search::new(ChessPos::new(), puct(100), &mut Rng::new(0));
        assert!(!s.advance(&[], 100), "nothing has been evaluated");
        assert_eq!(s.prepare_batch(8, 1), 1);
        assert!(!s.advance(&[], 100), "the root is waiting");
        let (logits, values) = eval_all(&s);
        s.apply_batch(&logits, &values);
        assert_eq!(s.prepare_batch(8, 1), 8);
        let tried = s.nodes[0].edges[0].mv;
        let before = subtree(&s, 0);
        assert!(!s.advance(&[], 100) && !s.advance(&[tried], 100), "eight leaves are waiting");
        assert_eq!(subtree(&s, 0), before, "a refusal changed the tree");
        let (logits, values) = eval_all(&s);
        s.apply_batch(&logits, &values);
        assert_books(&s);
        // Nor under a move none of the waiting leaves is under: their
        // results still have to come back to this tree.
        assert!(s.prepare_batch(8, 1) > 0);
        let clear = |s: &Search<ChessPos>| {
            let quiet = |e: &&Edge<ChessPos>| e.child != NO_CHILD && e.inflight == 0;
            s.nodes[0].edges.iter().find(quiet).map(|e| e.mv)
        };
        let aside = clear(&s).expect("every move tried has a leaf waiting under it");
        assert!(!s.advance(&[aside], 100), "leaves are waiting elsewhere in the tree");
        let (logits, values) = eval_all(&s);
        s.apply_batch(&logits, &values);
        assert_books(&s);

        // At rest: not a move never tried, not a move that is not one here.
        let before = subtree(&s, 0);
        let untried = s.nodes[0].edges.iter().find(|e| e.child == NO_CHILD).unwrap().mv;
        assert!(!s.advance(&[untried], 100));
        let reply = s.nodes[s.nodes[0].edges[0].child as usize].edges[0].mv;
        assert!(!s.advance(&[reply], 100) && !s.advance(&[tried, reply], 100));
        assert_eq!(subtree(&s, 0), before, "a refusal changed the tree");
        // Refused, the search is the one it was.
        finish_batched(&mut s, 8, hashed_eval);
        assert_eq!(outcome_of(&s), undisturbed);
        assert!(s.advance(&[tried], 100));
        assert_books(&s);

        // One leaf at a time: not between `prepare` and `apply`.
        let mut s = Search::new(ChessPos::new(), puct(50), &mut Rng::new(0));
        for waiting in ["the root", "a leaf"] {
            assert_eq!(s.prepare(), Status::NeedsEval);
            assert!(!s.advance(&[], 50), "{waiting} is waiting");
            let (logits, value) = hashed_eval(s.pending());
            s.apply(&logits, value);
        }
        // Nor under another move than the one the waiting leaf is under.
        assert_eq!(s.prepare(), Status::NeedsEval);
        let under = s.path[0].1;
        let aside = s.nodes[0].edges.iter().enumerate().find(|&(k, e)| k != under && e.child != NO_CHILD).unwrap().1.mv;
        assert!(!s.advance(&[aside], 50), "a leaf is waiting elsewhere in the tree");
        let (logits, value) = hashed_eval(s.pending());
        s.apply(&logits, value);
        assert!(s.advance(&[], 50));
        finish(&mut s, hashed_eval);
        assert_eq!(outcome_of(&s), outcome_of(&run(ChessPos::new(), puct(50), 0, hashed_eval)));
        assert!(s.advance(&[aside], 50));

        // Not a position that ends the game, and not under the halving search.
        let win = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
        let mut s = run(win, puct(400), 0, flat_eval);
        assert_eq!(s.proven(), Some(Outcome::Win));
        assert!(!s.advance(&[3], 400));
        assert!(s.advance(&[], 400), "a settled root is still a root");
        let mut s = run(Connect4::new(), Config { sims: 64, ..Config::default() }, 0, flat_eval);
        assert!(!s.advance(&[], 64) && !s.advance(&[3], 64));
    }

    mod collisions;
    mod levels;
}
