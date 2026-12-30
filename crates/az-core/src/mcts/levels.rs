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
//! for node and bit for bit, and so does this walk on the calling thread
//! alone, which is the test that holds it there.
//!
//! What a visit comes to:
//!
//! * **A move never tried** whose position needs the network: one leaf to
//!   send. Further visits handed to the same move have nothing to evaluate;
//!   they stay counted in flight until the batch is gathered, as the
//!   collisions of the one-at-a-time walk do ([`Phantom`]).
//! * **A leaf already waiting**: counted in flight in the same way.
//! * **A position that ends the game, or one the search has settled**: every
//!   visit is a simulation with that result, backed up at the commit.
//! * **A position found in the cache**: one simulation, expanded and backed
//!   up at the commit. Further visits handed to it are not spent: the next
//!   pass has them, and by then the node has its edges.
//!
//! The passes of one call go on until the batch is full, the budget is
//! spent, or as many visits as a batch is allowed
//! ([`Search::set_collisions`], a quarter of its size unless set) have run
//! into waiting leaves, which is where the one-at-a-time walk sends a batch
//! out too.
//!
//! **Turns, and where a pass stops.** Every visit that runs into a waiting
//! leaf pushes the ones after it away from where the search would have
//! gone, which is why a batch may have only so many. One simulation after
//! another stops at the first one too many. A pass hands out all the visits
//! the batch still wants at once and learns afterwards how many collided,
//! and a pass that simply kept them all chose its leaves far from where the
//! one-at-a-time walk does: 0.18 against 0.06 in total variation of the
//! root's visit shares, at 25,600 nodes and 256 leaves a call, with a third
//! of each batch colliding.
//!
//! So every visit of a pass carries its turn: its place in the order in
//! which one simulation after another would have started them. That is
//! the order of the choices at the root, and at every node the order its
//! visits arrive and choose in, so a visit's way down depends only on the
//! visits with earlier turns. When a pass has collided more often than the
//! batch still may, it is cut at the turn of the first collision too many.
//! The commit does what the notes say for the visits before that turn,
//! which is to the bit what a pass of that many visits would have written
//! down (`a_pass_cut_short_is_the_shorter_pass`), and the batch goes out,
//! as it would have one simulation at a time. What the walk did for the
//! later turns is thrown away: about an eighth of the visits walked at 128
//! leaves a call and a fifth at 256 with the stand-in network of
//! `walkcost`. Handing a pass no more visits than may still collide throws
//! nothing away and stops in the same place, but it takes seven or eight
//! small passes a call where this takes two, and small passes are what
//! threads are no help with: 1.5 against 1.2 us a node on three threads.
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
    team: Option<Arc<Team>>,
    /// A node handed at least this many visits leaves its children's shares
    /// for other threads to take, in runs of at least `grain` visits. The
    /// result does not depend on either; the speed does.
    fork: u32,
    grain: u32,
    /// In tests: hold threads up at random, to shuffle who finishes first,
    /// and share every piece of work with every helper, asleep or not.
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

/// The threads that share a batch's work with the thread that asks for it.
///
/// A batch is a fraction of a millisecond of work, in a few pieces, and
/// comes round once for every network call. Waking a sleeping thread costs
/// tens of microseconds, which is a good part of the work itself, so three
/// things are done about it:
///
/// * The threads are made once and kept for the life of the process.
/// * The calling thread does its share of every piece, and never sleeps
///   waiting for the others.
/// * After a piece of work the others keep looking for more, awake, for a
///   while ([`set_tree_awake`]) before they go to sleep. A piece is shared
///   only with those that are looking: one that is asleep is woken for the
///   next piece and this one goes on without it. So where the network
///   answers within that while the helpers are awake for the whole search,
///   and where it is slower they are of little use, and the tree is not
///   what the time goes to.
///
/// The threads are rayon's and the borrowing is rayon's scope; what they do
/// in a piece of work is up to the piece ([`Team::all_hands`]).
#[cfg(feature = "parallel")]
struct Team {
    /// One thread fewer than the team: the caller is the other.
    pool: rayon::ThreadPool,
    helpers: usize,
    awake: Arc<Awake>,
}

/// How long a helper looks for work after the team's last piece of it, in
/// nanoseconds.
static AWAKE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(3_000_000);

/// How long the tree threads stay awake, looking for work, after a batch:
/// 3 ms unless set. While they look they each keep a processor busy. It
/// should be longer than a network call takes, or they are asleep when the
/// next batch is asked for and no help with it. It changes the speed only:
/// the search is the same search. For every search in the process.
pub fn set_tree_awake(awake: std::time::Duration) {
    AWAKE.store(awake.as_nanos().min(u128::from(u64::MAX)) as u64, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(feature = "parallel")]
struct Awake {
    /// Helpers that are looking for work now.
    looking: std::sync::atomic::AtomicUsize,
    /// When the team last worked, in nanoseconds on [`now`]'s clock.
    last: std::sync::atomic::AtomicU64,
}

/// In tests: pieces of work helpers took part in.
#[cfg(all(test, feature = "parallel"))]
pub(super) static HELPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Nanoseconds since the first call.
#[cfg(feature = "parallel")]
fn now() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

#[cfg(feature = "parallel")]
impl Team {
    /// The team of `threads` threads, the caller's included.
    fn of(threads: usize) -> Arc<Team> {
        static TEAMS: Mutex<Vec<Arc<Team>>> = Mutex::new(Vec::new());
        let helpers = threads - 1;
        let mut teams = TEAMS.lock().unwrap();
        if let Some(team) = teams.iter().find(|t| t.helpers == helpers) {
            return team.clone();
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(helpers)
            .thread_name(|i| format!("tree-{}", i + 1))
            .build()
            .expect("threads for the tree walk");
        let awake = Awake { looking: Default::default(), last: Default::default() };
        let team = Arc::new(Team { pool, helpers, awake: Arc::new(awake) });
        teams.push(team.clone());
        team
    }

    /// Run `work` on the calling thread and, at the same time, on every
    /// helper that is looking for work, and come back when all of them
    /// have. `work` is to share out among its callers whatever there is to
    /// do and to return when none is left; it must come to the same
    /// whether one thread runs it or many. With `all`, helpers that are
    /// asleep are waited for too.
    fn all_hands(&self, all: bool, work: &(impl Fn() + Sync)) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Those asleep are woken now, for the next piece.
        self.stay_awake();
        let hands = match all {
            true => self.helpers,
            false => self.awake.looking.load(Ordering::Relaxed).min(self.helpers),
        };
        if hands == 0 {
            return work();
        }
        let out = AtomicUsize::new(hands);
        self.pool.in_place_scope(|scope| {
            for _ in 0..hands {
                scope.spawn(|_| {
                    #[cfg(test)]
                    HELPED.fetch_add(1, Ordering::Relaxed);
                    work();
                    out.fetch_sub(1, Ordering::Release);
                });
            }
            work();
            // The helpers are a moment behind. Wait for them awake: the
            // scope's own wait is a sleep, and waking from one costs more
            // than the work did. One that went to sleep just now, with its
            // share not begun, is left to that wait.
            let started = now();
            while out.load(Ordering::Acquire) > 0 && now() - started < 50_000 {
                std::hint::spin_loop();
            }
        });
        self.awake.last.store(now(), Ordering::Relaxed);
    }

    /// Keep the helpers looking for work for a while from now, and wake
    /// those that are not.
    fn stay_awake(&self) {
        use std::sync::atomic::Ordering;
        self.awake.last.store(now(), Ordering::Relaxed);
        if self.awake.looking.load(Ordering::Relaxed) < self.helpers {
            let awake = self.awake.clone();
            self.pool.spawn_broadcast(move |_| awake.look_for_work());
        }
    }
}

#[cfg(feature = "parallel")]
impl Awake {
    /// On a helper: take the pool's work as it comes, without sleeping,
    /// until the team has had none for as long as [`set_tree_awake`] says.
    fn look_for_work(&self) {
        use std::cell::Cell;
        use std::sync::atomic::Ordering;
        thread_local! {
            static LOOKING: Cell<bool> = const { Cell::new(false) };
        }
        // Asked twice, a thread that is looking already goes on as it was.
        if LOOKING.replace(true) {
            return;
        }
        self.looking.fetch_add(1, Ordering::Relaxed);
        let mut idle = 0u32;
        loop {
            if let Some(rayon::Yield::Executed) = rayon::yield_now() {
                idle = 0;
                continue;
            }
            std::hint::spin_loop();
            idle += 1;
            let rested = || now().saturating_sub(self.last.load(Ordering::Relaxed));
            if idle & 63 == 0 && rested() > AWAKE.load(Ordering::Relaxed) {
                break;
            }
        }
        self.looking.fetch_sub(1, Ordering::Relaxed);
        LOOKING.set(false);
    }
}

/// A lock that is held for a fraction of a microsecond at a time, by threads
/// that have nothing better to do than try again: a thread put to sleep over
/// it would take longer to wake than the lock is ever held.
fn grab<T>(lock: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    for _ in 0..2000 {
        if let Ok(guard) = lock.try_lock() {
            return guard;
        }
        std::hint::spin_loop();
    }
    lock.lock().unwrap()
}

/// Where the threads of one walk leave work for each other and put what
/// they found.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
struct Board<G: Game> {
    waiting: Mutex<VecDeque<Task>>,
    /// How many are waiting, for a thread to see without taking the lock.
    queued: std::sync::atomic::AtomicUsize,
    /// Tasks not finished, the walk from the root among them. The walk is
    /// over when there are none.
    open: std::sync::atomic::AtomicUsize,
    /// Tasks made so far; a task's number is its place in the order.
    made: std::sync::atomic::AtomicU32,
    done: Mutex<Vec<(u32, Chunk<G>)>>,
}

/// Shares of one node's visits for another thread to follow.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
struct Task {
    id: u32,
    node: u32,
    shares: Vec<Share>,
    /// The shares' turns, one share after another.
    turns: Vec<u32>,
    /// The way from the root to the node.
    path: Vec<(u32, usize)>,
}

/// What one thread's walk found, in the order a walk down the edges meets
/// it. The steps say what; their paths, turns, takes, swaps and new nodes
/// lie in the other lists in the same order.
pub(super) struct Chunk<G: Game> {
    steps: Vec<Step>,
    paths: Vec<(u32, usize)>,
    /// The turns of the visits a step stands for, rising.
    turns: Vec<u32>,
    takes: Vec<Take>,
    swaps: Vec<(u32, u32)>,
    /// A node to add, and for a leaf the key its evaluation is to be kept
    /// under.
    news: Vec<(Node<G>, Option<u64>)>,
    /// The turns of the visits that found a leaf waiting: at a leaf that
    /// was waiting before, or behind the first at a new one.
    collided: Vec<u32>,
}

/// A visit that took an edge of its node no simulation had taken.
#[derive(Clone, Copy)]
struct Take {
    turn: u32,
    /// With it, this many of the node's edges are in order,
    ordered: u32,
    /// after this many of its step's swaps.
    swaps: u32,
}

impl<G: Game> Chunk<G> {
    fn new() -> Self {
        Self {
            steps: Vec::new(),
            paths: Vec::new(),
            turns: Vec::new(),
            takes: Vec::new(),
            swaps: Vec::new(),
            news: Vec::new(),
            collided: Vec::new(),
        }
    }
}

/// One thing for the commit to do. `depth` is the length of the step's path:
/// its next entries in [`Chunk::paths`]. An edge index in a path is the
/// edge's place after its node's [`Step::Order`], which comes first. A step
/// for `visits` visits has their turns as its next entries in
/// [`Chunk::turns`]; the commit does it for those whose turn came before
/// the pass was cut short.
#[derive(Clone, Copy)]
enum Step {
    /// Visits took edges of `node` no simulation had, one after another:
    /// the next `takes` of [`Chunk::takes`]. The next `swaps` swaps bring
    /// forward the edges [`Search::order_edges`] would.
    Order { node: u32, takes: u32, swaps: u32 },
    /// A new position for the network, handed `visits` visits: one flight
    /// and the rest in flight behind it.
    Leaf { depth: u32, visits: u32 },
    /// A new position whose evaluation was in the cache, with its edges.
    /// One turn, the first visit's.
    Hit { depth: u32, value: f32 },
    /// A new position that ends the game, `visits` times.
    Ended { depth: u32, visits: u32 },
    /// `visits` visits to a leaf that is waiting.
    Collision { depth: u32, visits: u32 },
    /// `visits` visits to a node whose result is known.
    Settled { depth: u32, child: u32, visits: u32, value: f32 },
    /// Here go the notes of the `count` tasks from number `first`, in their
    /// order.
    Fork { first: u32, count: u32 },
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
    /// Where the turn of its next visit goes, when the turns are dealt.
    next: u32,
}

/// Visits handed to one edge of a node.
#[derive(Clone, Copy)]
struct Share {
    /// The edge's place once the node's edges are in order.
    place: u32,
    /// Where it is now.
    at: u32,
    visits: u32,
    /// Where the visits' turns begin in the walk's list of them.
    turns: u32,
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
    /// The turns of the visits of the nodes on the way down, a node's own
    /// first and then its shares' in the shares' order, the deepest last.
    turns: Vec<u32>,
    /// Which edge each of a node's visits chose, in the visits' order.
    picks: Vec<u32>,
    row: Vec<f32>,
    keys: Vec<(f32, f32)>,
}

impl Scratch {
    fn new() -> Self {
        Self {
            path: Vec::new(),
            live: Vec::new(),
            tail: Vec::new(),
            shares: Vec::new(),
            turns: Vec::new(),
            picks: Vec::new(),
            row: Vec::new(),
            keys: Vec::new(),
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
    /// module's source) on that many threads, the caller's among them; which
    /// number makes no difference to the result. The halving search does
    /// not read this.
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
    /// the calling thread with no others, which is what to compare a thread
    /// count against.
    pub fn set_level_walk(&mut self, threads: usize) {
        let threads = threads.max(1);
        self.levels = Some(Levels {
            threads,
            #[cfg(feature = "parallel")]
            team: (threads > 1).then(|| Team::of(threads)),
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
        let mut s = Scratch::new();
        s.turns.extend(0..visits);
        self.share_out(node, visits, 0, &mut s, &mut Chunk::new());
        let edges = &self.nodes[node as usize].edges;
        s.shares.iter().map(|share| (edges[share.at as usize].mv, share.visits)).collect()
    }

    /// In tests: one pass of `visits` visits, cut short at the turn `cut`,
    /// and the batch closed. Returns how many of the visits ran into
    /// waiting leaves before the cut.
    #[cfg(test)]
    pub(super) fn pass_cut_at(&mut self, visits: u32, cut: u32) -> u32 {
        let mut tally = Tally::default();
        let (chunk, mut tasks) = self.walk_from_root(visits);
        self.commit(chunk, &mut tasks, cut, &mut tally);
        self.close_batch(false);
        tally.collided
    }

    #[cfg(feature = "parallel")]
    fn team(&self) -> Option<&Team> {
        self.levels.as_ref()?.team.as_deref()
    }

    /// Whether a piece of work waits for helpers that are asleep. In tests
    /// that shuffle the threads, so that every piece is shared.
    #[cfg(feature = "parallel")]
    fn all(&self) -> bool {
        #[cfg(test)]
        return self.levels.as_ref().is_some_and(|l| l.jitter);
        #[cfg(not(test))]
        false
    }

    /// `work` on every item, each on whichever of the team's threads asks
    /// for the next one first; on the calling thread where there is no team
    /// or `shared` is false.
    fn share_work<I: Iterator + Send>(&self, shared: bool, items: I, work: impl Fn(I::Item) + Sync) {
        #[cfg(feature = "parallel")]
        if let Some(team) = self.team().filter(|_| shared) {
            let items = Mutex::new(items);
            team.all_hands(self.all(), &|| loop {
                let item = grab(&items).next();
                match item {
                    Some(item) => work(item),
                    None => break,
                }
            });
            return;
        }
        let _ = shared;
        items.for_each(work);
    }

    // --- gathering -------------------------------------------------------------

    /// [`Search::prepare_batch`] under PUCT by the level walk: passes of a
    /// walk and a commit until `max` leaves wait on the network, the budget
    /// is spent, or too many visits ran into leaves that are waiting.
    pub(super) fn prepare_batch_levels(&mut self, max: usize) -> usize {
        // As one simulation after another: a batch with this many visits
        // gone to waiting leaves goes out as it is.
        let allowed = self.allowed(max) as u32;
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
            let (chunk, mut tasks) = self.walk_from_root(want);
            // And it stops where the batch has collided as often as it may.
            let cut = Self::cut(&chunk, &tasks, allowed - tally.collided);
            self.commit(chunk, &mut tasks, cut, &mut tally);
            if tally.collided >= allowed {
                break;
            }
            if tally.cached >= patience {
                rested = true;
                break;
            }
        }
        debug_assert!(tally.collided <= allowed);
        self.close_batch(rested)
    }

    /// Hand `visits` visits down from the root. Reads the tree only.
    /// Returns the walk's notes, and those of the tasks other threads took
    /// from it, by task number.
    fn walk_from_root(&self, visits: u32) -> (Chunk<G>, Vec<Option<Chunk<G>>>) {
        #[cfg(feature = "parallel")]
        if let (Some(team), Some(levels)) = (self.team(), &self.levels) {
            // A few visits are less work than sharing them.
            if visits >= levels.fork {
                use std::sync::atomic::{AtomicBool, Ordering};
                let board = Board {
                    waiting: Mutex::new(VecDeque::new()),
                    queued: 0.into(),
                    open: 1.into(),
                    made: 0.into(),
                    done: Mutex::new(Vec::new()),
                };
                let root = Mutex::new(None);
                let unclaimed = AtomicBool::new(true);
                team.all_hands(self.all(), &|| {
                    let mut s = Scratch::new();
                    // Whoever comes first starts from the root; everyone
                    // takes the tasks that walk and its tasks leave.
                    if unclaimed.swap(false, Ordering::AcqRel) {
                        let mut out = Chunk::new();
                        s.turns.extend(0..visits);
                        self.walk(0, visits, 0, &mut s, &mut out, Some(&board));
                        *root.lock().unwrap() = Some(out);
                        board.open.fetch_sub(1, Ordering::AcqRel);
                    }
                    s.turns.clear();
                    self.work_off(&board, &mut s);
                });
                let made = board.made.into_inner() as usize;
                let mut tasks: Vec<Option<Chunk<G>>> = (0..made).map(|_| None).collect();
                for (id, chunk) in board.done.into_inner().unwrap() {
                    tasks[id as usize] = Some(chunk);
                }
                let root = root.into_inner().unwrap().expect("the walk from the root");
                return (root, tasks);
            }
        }
        let (mut s, mut out) = (Scratch::new(), Chunk::new());
        s.turns.extend(0..visits);
        self.walk(0, visits, 0, &mut s, &mut out, None);
        (out, Vec::new())
    }

    /// Take tasks off the board until the walk is over.
    #[cfg(feature = "parallel")]
    fn work_off(&self, board: &Board<G>, s: &mut Scratch) {
        use std::sync::atomic::Ordering;
        loop {
            let task = match board.queued.load(Ordering::Acquire) {
                0 => None,
                _ => grab(&board.waiting).pop_front(),
            };
            let Some(task) = task else {
                if board.open.load(Ordering::Acquire) == 0 {
                    return;
                }
                // Someone is still walking and may leave more.
                std::hint::spin_loop();
                continue;
            };
            board.queued.fetch_sub(1, Ordering::AcqRel);
            #[cfg(test)]
            if self.levels.as_ref().is_some_and(|l| l.jitter) {
                jitter();
            }
            let mut out = Chunk::new();
            s.path.clear();
            s.path.extend_from_slice(&task.path);
            s.turns.clear();
            s.turns.extend_from_slice(&task.turns);
            for &share in &task.shares {
                self.follow(task.node, share, s, &mut out, Some(board));
            }
            grab(&board.done).push((task.id, out));
            board.open.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Share `visits` out among the moves of `node`, which has been
    /// evaluated and is not settled, and follow each share down.
    ///
    /// The visits' turns are the `visits` entries of `s.turns` from `turns`:
    /// the place of each in the order in which one simulation after another
    /// would have started them, which is the order they choose in here.
    fn walk(
        &self,
        node: u32,
        visits: u32,
        turns: usize,
        s: &mut Scratch,
        out: &mut Chunk<G>,
        board: Option<&Board<G>>,
    ) {
        let (base, dealt) = (s.shares.len(), s.turns.len());
        self.share_out(node, visits, turns, s, out);
        // Shares left on the board are someone else's to follow. Their
        // notes go after this thread's own, as the shares do.
        let (kept, left) = self.fork(node, visits, base, s, board);
        for i in base..base + kept {
            let share = s.shares[i];
            self.follow(node, share, s, out, board);
        }
        out.steps.extend(left);
        s.shares.truncate(base);
        s.turns.truncate(dealt);
    }

    /// Leave shares of `node` past `base` on the board for other threads,
    /// in runs of at least `grain` visits. Returns how many of the first
    /// are left for the caller to follow, and the step that stands for the
    /// rest: all of them and none where there is no board or the visits are
    /// too few to be worth sharing.
    ///
    /// The runs are of neighbouring shares and the caller's comes first, so
    /// its notes followed by the tasks' in their order read as one walk's
    /// would.
    fn fork(
        &self,
        node: u32,
        visits: u32,
        base: usize,
        s: &Scratch,
        board: Option<&Board<G>>,
    ) -> (usize, Option<Step>) {
        use std::sync::atomic::Ordering;
        let shares = &s.shares[base..];
        let (Some(board), Some(levels)) = (board, &self.levels) else {
            return (shares.len(), None);
        };
        if visits < levels.fork {
            return (shares.len(), None);
        }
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
            return (shares.len(), None);
        }
        let count = runs.len() as u32 - 1;
        let first = board.made.fetch_add(count, Ordering::AcqRel);
        board.open.fetch_add(count as usize, Ordering::AcqRel);
        let tasks = runs[1..].iter().enumerate().map(|(k, &(from, to))| {
            // The task's turns in a list of its own.
            let mut task = Task { id: first + k as u32, node, shares: Vec::new(), turns: Vec::new(), path: s.path.clone() };
            for share in &shares[from..to] {
                let at = share.turns as usize;
                task.shares.push(Share { turns: task.turns.len() as u32, ..*share });
                task.turns.extend_from_slice(&s.turns[at..at + share.visits as usize]);
            }
            task
        });
        // Counted before they are there: a thread that looks too soon finds
        // nothing and looks again.
        board.queued.fetch_add(count as usize, Ordering::AcqRel);
        grab(&board.waiting).extend(tasks);
        (runs[0].1, Some(Step::Fork { first, count }))
    }

    /// PUCT's choice at `node`, `visits` times over, each choice counted in
    /// flight for the next: [`Search::select_puct`] as often, with the edges
    /// it would bring forward on the way ([`Search::order_edges`]). The
    /// shares are left on `s.shares`, in the edges' order.
    fn share_out(&self, node: u32, visits: u32, turns: usize, s: &mut Scratch, out: &mut Chunk<G>) {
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
            Live { q, prior: e.prior, started, given: 0, at: i as u32, score: score(q, e.prior, started), next: 0 }
        }));
        s.tail.clear();
        s.picks.clear();
        let (takes, swaps) = (out.takes.len(), out.swaps.len());

        for k in 0..visits as usize {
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
            s.picks.push(best as u32);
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
            out.takes.push(Take {
                turn: s.turns[turns + k],
                ordered: ordered as u32,
                swaps: (out.swaps.len() - swaps) as u32,
            });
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
                s.live.push(Live { q: untried, prior, started: 0, given: 0, at, score: score(untried, prior, 0), next: 0 });
            }
        }

        if out.takes.len() > takes {
            out.steps.push(Step::Order {
                node,
                takes: (out.takes.len() - takes) as u32,
                swaps: (out.swaps.len() - swaps) as u32,
            });
        }
        // Deal the visits' turns to the edges they chose, each edge's in a
        // run of its own after the rest of the list, in the visits' order.
        let mut next = s.turns.len() as u32;
        for (i, l) in s.live.iter_mut().enumerate().filter(|(_, l)| l.given > 0) {
            s.shares.push(Share { place: i as u32, at: l.at, visits: l.given, turns: next });
            l.next = next;
            next += l.given;
        }
        s.turns.resize(next as usize, 0);
        for k in 0..visits as usize {
            let l = &mut s.live[s.picks[k] as usize];
            s.turns[l.next as usize] = s.turns[turns + k];
            l.next += 1;
        }
    }

    /// Take one move's share of `node`'s visits where it leads.
    fn follow(&self, node: u32, share: Share, s: &mut Scratch, out: &mut Chunk<G>, board: Option<&Board<G>>) {
        let n = &self.nodes[node as usize];
        let e = &n.edges[share.at as usize];
        s.path.push((node, share.place as usize));
        let depth = s.path.len() as u32;
        let visits = share.visits;
        let turns = share.turns as usize..(share.turns + visits) as usize;
        if e.child == NO_CHILD {
            out.paths.extend_from_slice(&s.path);
            self.create(n, e.mv, depth, turns, s, out);
        } else {
            let child = &self.nodes[e.child as usize];
            if !child.expanded {
                // Created by a simulation that is still waiting for the
                // network.
                out.paths.extend_from_slice(&s.path);
                out.turns.extend_from_slice(&s.turns[turns.clone()]);
                out.collided.extend_from_slice(&s.turns[turns]);
                out.steps.push(Step::Collision { depth, visits });
            } else if let Some(o) = child.terminal.or(child.proven) {
                // A settled node has nothing left to teach.
                out.paths.extend_from_slice(&s.path);
                out.turns.extend_from_slice(&s.turns[turns]);
                out.steps.push(Step::Settled { depth, child: e.child, visits, value: o.value() });
            } else {
                self.walk(e.child, visits, turns.start, s, out, board);
            }
        }
        s.path.pop();
    }

    /// The node `mv` leads to from `parent`, made as [`Search::create_child`]
    /// makes it, and looked up in the cache as
    /// [`Search::expand_from_cache`] looks it up.
    fn create(
        &self,
        parent: &Node<G>,
        mv: G::Move,
        depth: u32,
        turns: std::ops::Range<usize>,
        s: &mut Scratch,
        out: &mut Chunk<G>,
    ) {
        let visits = turns.len() as u32;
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
            out.turns.extend_from_slice(&s.turns[turns]);
            out.steps.push(Step::Ended { depth, visits });
            out.news.push((node, None));
            return;
        }
        let key = self.cache.as_ref().and_then(|_| node.pos.eval_key());
        if let (Some(key), Some(cache)) = (key, &self.cache) {
            let hit = grab(cache).get(key, node.moves.len(), &mut s.row);
            if let Some(value) = hit {
                let moves = std::mem::take(&mut node.moves);
                node.edges = Self::make_edges(self.cfg.puct, &node.pos, &moves, Logits::Legal(&s.row), &mut s.keys);
                order_front(&mut node.edges, 0, &mut node.ordered);
                node.value = value;
                node.expanded = true;
                out.turns.push(s.turns[turns.start]);
                out.steps.push(Step::Hit { depth, value });
                out.news.push((node, None));
                return;
            }
        }
        out.turns.extend_from_slice(&s.turns[turns.clone()]);
        out.collided.extend_from_slice(&s.turns[turns.start + 1..turns.end]);
        out.steps.push(Step::Leaf { depth, visits });
        out.news.push((node, key));
    }

    /// The turn at which a pass is cut short: that of the visit that ran
    /// into a waiting leaf when `room` visits had done so before it, which
    /// is where one simulation after another would have sent the batch out.
    /// `u32::MAX` for a pass that has room for all its collisions.
    fn cut(chunk: &Chunk<G>, tasks: &[Option<Chunk<G>>], room: u32) -> u32 {
        let chunks = || std::iter::once(chunk).chain(tasks.iter().flatten());
        let collided: usize = chunks().map(|c| c.collided.len()).sum();
        if collided <= room as usize {
            return u32::MAX;
        }
        let mut turns = Vec::with_capacity(collided);
        chunks().for_each(|c| turns.extend_from_slice(&c.collided));
        *turns.select_nth_unstable(room as usize).1
    }

    /// Do what a walk wrote down, in its order, for the visits whose turn
    /// came before `cut`. `tasks` are the notes of the tasks left for other
    /// threads, by number.
    ///
    /// A visit's turn is its place in the order one simulation after
    /// another would have run the pass in, and what a visit does depends
    /// only on the visits before it. So what is done here for the turns
    /// before `cut` is what a pass of `cut` visits would have written down,
    /// and the work the walk did for the rest is thrown away.
    fn commit(&mut self, chunk: Chunk<G>, tasks: &mut [Option<Chunk<G>>], cut: u32, tally: &mut Tally) {
        let Chunk { steps, paths, turns, takes, swaps, news, .. } = chunk;
        let (mut path_at, mut turn_at, mut take_at, mut swap_at) = (0, 0, 0, 0);
        let mut news = news.into_iter();
        let mut next_path = |depth: u32| {
            let path = &paths[path_at..path_at + depth as usize];
            path_at += depth as usize;
            path
        };
        // How many of a step's visits had their turn before the cut.
        let mut in_time = |visits: u32| {
            let turns = &turns[turn_at..turn_at + visits as usize];
            turn_at += visits as usize;
            turns.partition_point(|&turn| turn < cut) as u32
        };
        for step in steps {
            match step {
                Step::Order { node, takes: count, swaps: swapped } => {
                    let took = &takes[take_at..take_at + count as usize];
                    let kept = took.partition_point(|take| take.turn < cut);
                    if let Some(last) = kept.checked_sub(1).map(|k| took[k]) {
                        let n = &mut self.nodes[node as usize];
                        for &(a, b) in &swaps[swap_at..swap_at + last.swaps as usize] {
                            n.edges.swap(a as usize, b as usize);
                        }
                        n.taken += kept as u32;
                        n.ordered = last.ordered;
                        // In tests: the order is the one `order_edges` keeps.
                        #[cfg(test)]
                        {
                            let front = n.ordered as usize;
                            assert!(front >= (n.taken as usize + 1).min(n.edges.len()));
                            assert!(n.edges[..front].windows(2).all(|w| w[0].prior >= w[1].prior));
                            let last = n.edges[front - 1].prior;
                            assert!(n.edges[front..].iter().all(|e| e.prior <= last));
                        }
                    }
                    take_at += count as usize;
                    swap_at += swapped as usize;
                }
                Step::Fork { first, count } => {
                    for id in first..first + count {
                        let chunk = tasks[id as usize].take().expect("a task without its notes");
                        self.commit(chunk, tasks, cut, tally);
                    }
                }
                Step::Leaf { depth, visits } => {
                    let path = next_path(depth);
                    let (node, key) = news.next().expect("a leaf without its node");
                    let visits = in_time(visits);
                    if visits == 0 {
                        continue;
                    }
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
                    if in_time(1) == 0 {
                        continue;
                    }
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
                    let visits = in_time(visits);
                    if visits == 0 {
                        continue;
                    }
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
                    let visits = in_time(visits);
                    if visits == 0 {
                        continue;
                    }
                    for &(n, e) in path {
                        self.nodes[n as usize].edges[e].inflight += visits;
                    }
                    let path = self.spare_path(path);
                    self.phantoms.push(Phantom { path, visits });
                    tally.collided += visits;
                }
                Step::Settled { depth, child, visits, value } => {
                    let path = next_path(depth);
                    let visits = in_time(visits);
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
        let flights = match self.waiting.pop_front() {
            Some(batch) => batch,
            None => std::mem::take(&mut self.flights),
        };
        debug_assert_eq!(values.len(), flights.len());
        const ROWS: usize = 16;
        let puct = self.cfg.puct;
        let keeping = self.cache.is_some();
        let nodes = &self.nodes;
        let grow = |keys: &mut Vec<(f32, f32)>, k: usize, flight: &Flight| {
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
        };
        // A few leaves at a time to whichever thread is free; put back in
        // the batch's order afterwards.
        let parts = Mutex::new(Vec::new());
        self.share_work(flights.len() > ROWS, flights.chunks(ROWS).enumerate(), |(i, some)| {
            let mut keys = Vec::new();
            let grown: Vec<Grown<G>> =
                some.iter().enumerate().map(|(j, flight)| grow(&mut keys, i * ROWS + j, flight)).collect();
            grab(&parts).push((i, grown));
        });
        let mut parts = parts.into_inner().unwrap();
        parts.sort_unstable_by_key(|part| part.0);
        let grown = parts.into_iter().flat_map(|part| part.1);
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
    }

    // --- the batch, for the network ----------------------------------------------

    /// The newest batch's positions as [`Game::encode_packed`] writes them,
    /// one row of `OBS_SHAPE.0` planes each in `bits` and `scale`, and what
    /// [`Search::batch_policy_indices`] appends to `out` and `lens`. With
    /// tree threads the rows are written on them.
    pub fn batch_packed(&self, bits: &mut [u64], scale: &mut [f32], out: &mut Vec<i32>, lens: &mut Vec<u16>) {
        // Rows to a thread at a time.
        const ROWS: usize = 16;
        let planes = G::OBS_SHAPE.0;
        debug_assert_eq!(bits.len(), self.flights.len() * planes);
        debug_assert_eq!(scale.len(), self.flights.len() * planes);
        let rows = self
            .flights
            .chunks(ROWS)
            .zip(bits.chunks_mut(ROWS * planes))
            .zip(scale.chunks_mut(ROWS * planes))
            .enumerate();
        let parts = Mutex::new(Vec::new());
        self.share_work(self.flights.len() > ROWS, rows, |(i, ((flights, bits), scale))| {
            let (mut indices, mut lens) = (Vec::new(), Vec::new());
            for (j, flight) in flights.iter().enumerate() {
                let row = j * planes..(j + 1) * planes;
                let node = &self.nodes[flight.node as usize];
                node.pos.encode_packed(&mut bits[row.clone()], &mut scale[row]);
                let before = indices.len();
                self.policy_indices_of(flight.node, &mut indices);
                lens.push((indices.len() - before) as u16);
            }
            grab(&parts).push((i, indices, lens));
        });
        let mut parts = parts.into_inner().unwrap();
        parts.sort_unstable_by_key(|part| part.0);
        for (_, indices, part_lens) in parts {
            out.extend(indices);
            lens.extend(part_lens);
        }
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
        for flights in self.waiting.iter().chain([&self.flights]) {
            add(flights.len() as u64);
            for f in flights {
                add(u64::from(f.node));
                add(f.key.map_or(1, |k| k.wrapping_mul(3)));
                f.path.iter().for_each(|&(n, e)| add(u64::from(n) << 32 | e as u64));
            }
        }
        h
    }
}
