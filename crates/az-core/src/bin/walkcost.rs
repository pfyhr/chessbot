//! What gathering a PUCT batch and taking in its results costs per node, by
//! tree threads, with no network and no Python in the way.
//!
//! A stand-in network answers at once: a prior peaked on a few moves and a
//! value read off the material, so the tree is deep and narrow as a real
//! search's is rather than flat. Only the three things the bridge asks of the
//! core are timed: `prepare_batch`, `batch_packed` (the planes and the legal
//! indices) and `apply_batch_legal`. `bench/tree_cost.py` measures the same
//! through the bridge with a real network; this is for telling the walks
//! apart quickly.
//!
//! `--pause` sleeps that many microseconds between a batch and its results,
//! as a network call would, so the pool's threads are asleep when the next
//! call comes. Without it they are still spinning, which no engine sees.
//!
//! Usage: walkcost [--nodes 102400] [--leaves 128] [--walks 1,L1,2,4]
//!                 [--pause 0] [--cache 1000000] [--repeat 3]

use az_core::chess::ChessPos;
use az_core::mcts::{Config, EvalCache, Puct, Rng, Search};
use az_core::Game;
use shakmaty::{Color, Position, Role};
use std::time::{Duration, Instant};

const FENS: [&str; 3] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r2q1rk1/1b2bppp/p1np1n2/1p2p3/4P3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 2 13",
    "r4rk1/pp2ppbp/2n3p1/3p4/3P1B2/2P1PN2/P4PPP/R4RK1 w - - 0 15",
];

/// The stand-in network: logits for the legal moves in their order, and a
/// value for the side to move.
fn eval(pos: &ChessPos, legal: &[i32], row: &mut [f32]) -> f32 {
    let board = pos.inner().board();
    let us = pos.inner().turn();
    let count = |color: Color| {
        let side = board.by_color(color);
        let of = |role: Role| (board.by_role(role) & side).count() as f32;
        of(Role::Pawn) + 3.0 * (of(Role::Knight) + of(Role::Bishop)) + 5.0 * of(Role::Rook) + 9.0 * of(Role::Queen)
    };
    let mut h = pos.eval_key().unwrap_or(1) | 1;
    let mut next = move || {
        h ^= h << 13;
        h ^= h >> 7;
        h ^= h << 17;
        (h >> 40) as f32 / (1u32 << 24) as f32
    };
    for (i, &index) in legal.iter().enumerate() {
        // A few moves stand out; which ones depends on the move, so that a
        // transposition agrees with itself.
        let u = next() + (index % 7) as f32 * 0.01;
        row[i] = 6.0 * u * u * u;
    }
    (0.25 * (count(us) - count(!us)) + 0.2 * (next() - 0.5)).tanh()
}

struct Cost {
    gather: Duration,
    pack: Duration,
    apply: Duration,
    nodes: usize,
    calls: usize,
    rows: usize,
}

fn search(fen: &str, nodes: u32, leaves: usize, walk: &str, cache: usize, pause: u64, cost: &mut Cost) {
    let cfg = Config { sims: nodes, puct: Some(Puct::default()), ..Config::default() };
    let mut s = Search::new(ChessPos::from_fen(fen).unwrap(), cfg, &mut Rng::new(1));
    if cache > 0 {
        s.set_cache(EvalCache::shared(cache));
    }
    match walk.strip_prefix('L') {
        Some(threads) => s.set_level_walk(threads.parse().expect("L<threads>")),
        None => s.set_tree_threads(walk.parse().expect("a thread count")),
    }
    let planes = <ChessPos as Game>::OBS_SHAPE.0;
    let (mut bits, mut scale) = (Vec::new(), Vec::new());
    let (mut flat, mut lens) = (Vec::new(), Vec::new());
    let (mut rows, mut values) = (Vec::new(), Vec::new());
    while !s.is_complete() {
        let t = Instant::now();
        let n = s.prepare_batch(leaves, 1);
        cost.gather += t.elapsed();
        if n == 0 {
            continue;
        }
        let t = Instant::now();
        bits.clear();
        bits.resize(n * planes, 0u64);
        scale.clear();
        scale.resize(n * planes, 0f32);
        flat.clear();
        lens.clear();
        s.batch_packed(&mut bits, &mut scale, &mut flat, &mut lens);
        cost.pack += t.elapsed();

        let width = lens.iter().copied().max().unwrap_or(1) as usize;
        rows.clear();
        rows.resize(n * width, 0f32);
        values.clear();
        let mut at = 0;
        for (k, pos) in s.batch_positions().enumerate() {
            let len = lens[k] as usize;
            values.push(eval(pos, &flat[at..at + len], &mut rows[k * width..k * width + len]));
            at += len;
        }
        if pause > 0 {
            std::thread::sleep(Duration::from_micros(pause));
        }
        let t = Instant::now();
        s.apply_batch_legal(&rows, width, &values);
        cost.apply += t.elapsed();
        cost.calls += 1;
        cost.rows += n;
    }
    cost.nodes += s.nodes_allocated();
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, default: &str| {
        let at = args.iter().position(|a| a == name);
        at.and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| default.to_string())
    };
    let nodes: u32 = arg("--nodes", "102400").parse().unwrap();
    let cache: usize = arg("--cache", "1000000").parse().unwrap();
    let pause: u64 = arg("--pause", "0").parse().unwrap();
    let repeat: usize = arg("--repeat", "3").parse().unwrap();
    println!("{nodes} nodes a search, {} positions, cache {cache}, pause {pause} us, best of {repeat}", FENS.len());
    println!("leaves walk  rows/call   gather     pack    apply    total  (us a node)");
    for leaves in arg("--leaves", "128").split(',') {
        let leaves: usize = leaves.parse().unwrap();
        for walk in arg("--walks", "1,L1,2,4").split(',') {
            let mut best: Option<Cost> = None;
            for _ in 0..repeat {
                let zero = Duration::ZERO;
                let mut cost = Cost { gather: zero, pack: zero, apply: zero, nodes: 0, calls: 0, rows: 0 };
                for fen in FENS {
                    search(fen, nodes, leaves, walk, cache, pause, &mut cost);
                }
                let total = |c: &Cost| c.gather + c.pack + c.apply;
                if best.as_ref().map_or(true, |b| total(&cost) < total(b)) {
                    best = Some(cost);
                }
            }
            let c = best.unwrap();
            let per = |d: Duration| 1e6 * d.as_secs_f64() / c.nodes as f64;
            println!(
                "{leaves:6} {walk:>4} {:10.1} {:8.3} {:8.3} {:8.3} {:8.3}",
                c.rows as f64 / c.calls as f64,
                per(c.gather),
                per(c.pack),
                per(c.apply),
                per(c.gather + c.pack + c.apply)
            );
        }
    }
}
