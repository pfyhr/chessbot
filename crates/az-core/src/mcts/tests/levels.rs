//! The level walk (`mcts/levels.rs`): whatever the threads, the same tree.

use super::*;
use crate::chess::ChessPos;

/// How a search gathers its batches.
#[derive(Clone, Copy, Debug)]
enum Walk {
    /// One simulation after another.
    Old,
    /// Level by level on `threads` threads, forking from `fork` visits at a
    /// node in runs of `grain`, with threads held up at random or not.
    Levels { threads: usize, fork: u32, grain: u32, jitter: bool },
}

/// The level walk on one thread with no pool, which the rest are held to.
const ALONE: Walk = Walk::Levels { threads: 1, fork: 16, grain: 8, jitter: false };

/// Thread counts, and ways of cutting the work up that send every share to
/// another thread, or few, with the threads finishing in a shuffled order.
const WALKS: [Walk; 6] = [
    Walk::Levels { threads: 2, fork: 16, grain: 8, jitter: false },
    Walk::Levels { threads: 3, fork: 1, grain: 1, jitter: true },
    Walk::Levels { threads: 8, fork: 16, grain: 8, jitter: false },
    Walk::Levels { threads: 8, fork: 1, grain: 1, jitter: true },
    Walk::Levels { threads: 4, fork: 4, grain: 3, jitter: true },
    Walk::Levels { threads: 2, fork: 2, grain: 50, jitter: false },
];

fn set_walk<G: Game>(s: &mut Search<G>, walk: Walk) {
    match walk {
        Walk::Old => s.set_tree_threads(1),
        Walk::Levels { threads, fork, grain, jitter } => {
            s.set_level_walk(threads);
            s.set_forking(fork, grain, jitter);
            assert_eq!(s.tree_threads(), threads);
        }
    }
    assert_eq!(s.level_walk(), !matches!(walk, Walk::Old));
}

/// The whole tree written out in the arena's order, with the visits in
/// flight, the leaves out and the paths waiting behind them.
fn whole<G: Game>(s: &Search<G>) -> String {
    use std::fmt::Write;
    let mut text = format!("{} nodes, {} simulations, done {}\n", s.nodes.len(), s.sims_done, s.finished);
    for (i, n) in s.nodes.iter().enumerate() {
        writeln!(
            text,
            "{i}: n{} v{:08x} {:?} {:?} x{} t{} o{} m{}",
            n.visits, n.value.to_bits(), n.terminal, n.proven, n.expanded, n.taken, n.ordered, n.moves.len()
        )
        .unwrap();
        for e in &n.edges {
            writeln!(
                text,
                " {:?} l{:08x} p{:08x} c{} n{} f{} w{:08x} {:?}",
                e.mv, e.logit.to_bits(), e.prior.to_bits(), e.child as i32, e.visits, e.inflight,
                e.value_sum.to_bits(), e.proven
            )
            .unwrap();
        }
    }
    assert!(s.phantoms.is_empty(), "visits counted in flight after their batch was gathered");
    for flights in s.waiting.iter().chain([&s.flights]) {
        writeln!(text, "batch of {}", flights.len()).unwrap();
        for f in flights {
            writeln!(text, " leaf {} key {:?} by {:?}", f.node, f.key, f.path).unwrap();
        }
    }
    text
}

/// Drive a search to its end with up to `depth` batches out at a time, and
/// write down the tree after every call, so that two searches with the same
/// record asked for the same leaves and held the same counts all the way.
fn drive<G: Game>(
    s: &mut Search<G>,
    max: usize,
    depth: usize,
    eval: impl Fn(&G) -> (Vec<f32>, f32),
    record: &mut Vec<u64>,
) {
    let mut out: VecDeque<(Vec<f32>, Vec<f32>)> = VecDeque::new();
    loop {
        let n = if out.len() < depth { s.prepare_batch(max, 1) } else { 0 };
        record.push(s.tree_digest());
        if n > 0 {
            assert!(n <= max);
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
        match out.pop_front() {
            Some((logits, values)) => {
                s.apply_batch(&logits, &values);
                record.push(s.tree_digest());
            }
            // Done, or a rest in cached ground.
            None if s.is_complete() => break,
            None => {}
        }
    }
    assert_eq!(s.batches_out(), 0);
}

/// Run `scene` under the level walk on one thread and under every other way
/// of running it, and hold each to the first: the same record call by call
/// and the same tree at the end, to the bit.
fn assert_threads_change_nothing(what: &str, scene: impl Fn(Walk) -> (Vec<u64>, String)) {
    let (record, tree) = scene(ALONE);
    assert!(record.len() > 1, "{what}: nothing happened");
    // Twice the same way first: the scene itself must not vary.
    let (again, _) = scene(ALONE);
    assert_eq!(again, record, "{what}: the scene differs from itself");
    for walk in WALKS {
        let (r, t) = scene(walk);
        let at = r.iter().zip(&record).position(|(a, b)| a != b);
        assert_eq!(at, None, "{what}: {walk:?} parts from one thread at call {at:?} of {}", record.len());
        assert_eq!(r.len(), record.len(), "{what}: {walk:?}");
        if t != tree {
            let line = t.lines().zip(tree.lines()).position(|(a, b)| a != b);
            panic!("{what}: {walk:?} ends with another tree, from line {line:?}");
        }
    }
}

fn positions() -> Vec<(&'static str, ChessPos)> {
    vec![("start", ChessPos::new()), ("midgame", midgame()), ("queen ending", queen_ending())]
}

/// The requirement itself, on plain searches: batches narrow and wide,
/// budgets that end inside a batch, positions with mates and stalemates a
/// few moves down.
#[test]
fn threads_change_nothing() {
    for (name, pos) in positions() {
        for (sims, max) in [(1u32, 8usize), (7, 8), (100, 1), (300, 3), (800, 32), (1000, 128), (3000, 256), (257, 256)] {
            let what = format!("{name}, {sims} simulations, {max} leaves");
            assert_threads_change_nothing(&what, |walk| {
                let mut s = Search::new(pos.clone(), puct(sims), &mut Rng::new(0));
                set_walk(&mut s, walk);
                let mut record = Vec::new();
                drive(&mut s, max, 1, hashed_eval, &mut record);
                assert!(s.simulations() == sims || s.proven().is_some(), "{what}: {}", s.simulations());
                assert_books(&s);
                (record, whole(&s))
            });
        }
    }
    // And the threads did take part.
    #[cfg(feature = "parallel")]
    assert!(crate::mcts::levels::HELPED.load(std::sync::atomic::Ordering::Relaxed) > 1000);
    // A game with a result on nearly every line.
    for moves in [&[][..], &[3, 3], &[3, 0, 3, 1, 3], &[0, 1, 2, 4, 5, 6]] {
        let pos = Connect4::from_moves(moves).unwrap();
        for (sims, max) in [(60u32, 4usize), (500, 16), (2000, 64)] {
            let what = format!("connect four after {moves:?}, {sims} simulations, {max} leaves");
            assert_threads_change_nothing(&what, |walk| {
                let mut s = Search::new(pos, puct(sims), &mut Rng::new(0));
                set_walk(&mut s, walk);
                let mut record = Vec::new();
                drive(&mut s, max, 1, hashed_eval, &mut record);
                assert_books(&s);
                (record, whole(&s))
            });
        }
    }
}

/// With the cache: a first search that fills it, the same search again,
/// which the cache answers whole, and the search of the position two moves
/// on, which walks back into what the first one saw. The cache ends the
/// same too, with the same counts.
#[test]
fn threads_change_nothing_with_a_cache() {
    for (name, pos) in positions() {
        for (sims, max) in [(600u32, 1usize), (800, 32), (2000, 128)] {
            let what = format!("{name}, {sims} simulations, {max} leaves, cached");
            assert_threads_change_nothing(&what, |walk| {
                let cache = EvalCache::shared(1 << 20);
                let mut record = Vec::new();
                let mut text = String::new();
                let search = |pos: ChessPos, record: &mut Vec<u64>| {
                    let mut s = Search::new(pos, puct(sims), &mut Rng::new(0));
                    s.set_cache(cache.clone());
                    set_walk(&mut s, walk);
                    drive(&mut s, max, 1, keyed_eval, record);
                    assert!(s.simulations() == sims || s.proven().is_some());
                    assert_books(&s);
                    s
                };
                let first = search(pos.clone(), &mut record);
                text += &whole(&first);
                let asked = cache.lock().unwrap().len();
                let again = search(pos.clone(), &mut record);
                // One leaf to a call, the second search is the first and
                // asks nothing. Wider, a cached leaf is backed up a pass
                // earlier than the network's answer was, so it is another
                // search, over ground mostly known.
                let more = cache.lock().unwrap().len() - asked;
                assert!(if max == 1 { more == 0 } else { more < 3 * asked / 4 }, "{what}: {more} more of {asked}");
                text += &whole(&again);
                if first.proven().is_none() {
                    let (ours, child) = most_visited(&first, 0);
                    let (theirs, _) = most_visited(&first, child);
                    let mut next = pos.clone();
                    next.play(ours);
                    next.play(theirs);
                    if next.outcome().is_none() {
                        text += &whole(&search(next, &mut record));
                    }
                }
                let c = cache.lock().unwrap();
                record.extend([c.lookups, c.hits, c.len() as u64]);
                (record, text)
            });
        }
    }
}

/// A game with the tree kept from move to move, the way an engine plays
/// one, with a cache and without, one batch out at a time and several.
#[test]
fn threads_change_nothing_in_a_game_with_the_tree_kept() {
    for (cached, max, depth) in [(false, 32usize, 1usize), (true, 32, 1), (true, 16, 3), (false, 64, 2)] {
        let what = format!("a game, cache {cached}, {max} leaves, {depth} batches out");
        assert_threads_change_nothing(&what, |walk| {
            let sims = 600;
            let mut s = Search::new(ChessPos::new(), puct(sims), &mut Rng::new(0));
            if cached {
                s.set_cache(EvalCache::shared(1 << 20));
            }
            set_walk(&mut s, walk);
            let mut record = Vec::new();
            drive(&mut s, max, depth, keyed_eval, &mut record);
            let mut carried = 0;
            for ply in 0..10 {
                assert_eq!(s.simulations(), sims, "{what}, ply {ply}");
                assert_books(&s);
                let (ours, child) = most_visited(&s, 0);
                let (theirs, target) = most_visited(&s, child);
                let (size, before) = subtree(&s, target);
                assert!(s.advance(&[ours, theirs], sims), "{what}, ply {ply}");
                assert_eq!(subtree(&s, 0), (size, before), "{what}, ply {ply}");
                assert_books(&s);
                carried += s.simulations();
                record.push(s.tree_digest());
                drive(&mut s, max, depth, keyed_eval, &mut record);
            }
            assert!(carried > 0, "{what}: no simulation was ever kept");
            (record, whole(&s))
        });
    }
}

/// Batches asked for while others are out: the visits in flight of every
/// batch still out steer the next, and all of it is the same whatever the
/// threads.
#[test]
fn threads_change_nothing_with_batches_waiting() {
    for (name, pos) in positions() {
        for (sims, max, depth) in [(64u32, 8usize, 2usize), (800, 32, 2), (1500, 128, 2), (800, 16, 4), (500, 256, 3)] {
            let what = format!("{name}, {sims} simulations, {max} leaves, {depth} out");
            assert_threads_change_nothing(&what, |walk| {
                let mut s = Search::new(pos.clone(), puct(sims), &mut Rng::new(0));
                set_walk(&mut s, walk);
                let mut record = Vec::new();
                drive(&mut s, max, depth, hashed_eval, &mut record);
                assert!(s.simulations() == sims || s.proven().is_some(), "{what}: {}", s.simulations());
                assert_books(&s);
                (record, whole(&s))
            });
        }
    }
}

/// Whatever share of a batch may collide, and the level walk has to hold
/// itself to it in the middle of handing visits out, the threads change
/// nothing.
#[test]
fn threads_change_nothing_whatever_collisions_are_allowed() {
    for (percent, max, depth) in [(1u32, 64usize, 1usize), (5, 256, 1), (10, 128, 2), (100, 64, 2), (60, 32, 3)] {
        let what = format!("{percent} % of {max} leaves, {depth} out");
        assert_threads_change_nothing(&what, |walk| {
            let mut s = Search::new(midgame(), puct(1500), &mut Rng::new(0));
            s.set_cache(EvalCache::shared(1 << 20));
            set_walk(&mut s, walk);
            s.set_collisions(percent);
            let mut record = Vec::new();
            drive(&mut s, max, depth, keyed_eval, &mut record);
            assert_eq!(s.simulations(), 1500, "{what}");
            assert_books(&s);
            (record, whole(&s))
        });
    }
}

/// With one leaf to a call there is nothing to share out, and the level
/// walk is the one-at-a-time walk to the last bit: the same choices, the
/// same edges brought forward, the same nodes in the same places, with a
/// cache and with the tree kept.
#[test]
fn one_leaf_to_a_call_the_level_walk_is_the_old_walk() {
    for (name, pos) in positions() {
        for cached in [false, true] {
            let scene = |walk: Walk| {
                let cache = EvalCache::shared(1 << 20);
                let mut record = Vec::new();
                let mut s = Search::new(pos.clone(), puct(1500), &mut Rng::new(0));
                if cached {
                    s.set_cache(cache.clone());
                }
                set_walk(&mut s, walk);
                drive(&mut s, 1, 1, keyed_eval, &mut record);
                let mut text = whole(&s);
                // Again from the cache, where every leaf is a rest away.
                let mut again = Search::new(pos.clone(), puct(1500), &mut Rng::new(0));
                if cached {
                    again.set_cache(cache.clone());
                }
                set_walk(&mut again, walk);
                drive(&mut again, 1, 1, keyed_eval, &mut record);
                text += &whole(&again);
                if s.proven().is_none() {
                    let (ours, child) = most_visited(&s, 0);
                    let (theirs, _) = most_visited(&s, child);
                    if s.advance(&[ours, theirs], 1500) {
                        drive(&mut s, 1, 1, keyed_eval, &mut record);
                        text += &whole(&s);
                    }
                }
                let c = cache.lock().unwrap();
                record.extend([c.lookups, c.hits, c.len() as u64]);
                (record, text)
            };
            let old = scene(Walk::Old);
            for walk in [ALONE, WALKS[0], WALKS[3]] {
                assert!(scene(walk) == old, "{name}, cache {cached}: {walk:?} is not the old walk");
            }
        }
    }
    let pos = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
    let scene = |walk: Walk| {
        let mut s = Search::new(pos, puct(3000), &mut Rng::new(0));
        set_walk(&mut s, walk);
        let mut record = Vec::new();
        drive(&mut s, 1, 1, hashed_eval, &mut record);
        (record, whole(&s))
    };
    assert!(scene(ALONE) == scene(Walk::Old) && scene(WALKS[3]) == scene(Walk::Old));
}

/// Sharing a node's visits out is PUCT's choice made that many times, each
/// choice counted in flight for the next: at every node of a tree, with
/// leaves waiting in it, it gives every move what `select_puct` gives it
/// asked as often.
#[test]
fn a_share_is_the_choice_made_that_many_times() {
    for (name, pos) in positions() {
        let mut s = Search::new(pos, puct(100_000), &mut Rng::new(0));
        let mut out = VecDeque::new();
        // A tree of a few thousand nodes, left with leaves out.
        for round in 0..80 {
            let n = s.prepare_batch(64, 1);
            if n > 0 {
                let (mut logits, mut values) = (Vec::new(), Vec::new());
                for pos in s.batch_positions() {
                    let (l, v) = hashed_eval(pos);
                    logits.extend(l);
                    values.push(v);
                }
                out.push_back((logits, values));
            }
            if (n == 0 || out.len() > 2) && round < 79 {
                let (logits, values) = out.pop_front().unwrap();
                s.apply_batch(&logits, &values);
            }
        }
        assert!(s.batches_out() > 0 && s.nodes.len() > 500, "{} nodes", s.nodes.len());
        let mut checked = 0;
        for node in 0..s.nodes.len() as u32 {
            let n = &s.nodes[node as usize];
            if !n.expanded || n.terminal.is_some() || n.proven.is_some() || (node != 0 && n.visits < 2) {
                continue;
            }
            for visits in [1u32, 2, 5, 33, 300] {
                let shares = s.shares_at(node, visits);
                assert_eq!(shares.iter().map(|x| x.1).sum::<u32>(), visits);
                // The choice, made and counted `visits` times, on the tree
                // itself; then the counts are taken back.
                let before: Vec<u32> = s.nodes[node as usize].edges.iter().map(|e| e.inflight).collect();
                let mut chosen: Vec<(<ChessPos as Game>::Move, u32)> = Vec::new();
                for _ in 0..visits {
                    let e = s.select_puct(node);
                    if e as u32 >= s.nodes[node as usize].taken {
                        s.nodes[node as usize].taken = e as u32 + 1;
                        s.order_edges(node);
                    }
                    let edge = &mut s.nodes[node as usize].edges[e];
                    edge.inflight += 1;
                    match chosen.iter_mut().find(|c| c.0 == edge.mv) {
                        Some(c) => c.1 += 1,
                        None => chosen.push((edge.mv, 1)),
                    }
                }
                let sort = |mut v: Vec<(<ChessPos as Game>::Move, u32)>| {
                    v.sort_by_key(|x| format!("{:?}", x.0));
                    v
                };
                assert_eq!(sort(shares), sort(chosen), "{name}: node {node}, {visits} visits");
                // Edges brought forward stay in order; the counts go back
                // to where they were, which the order did not move: only
                // edges nothing had taken changed places.
                let n = &mut s.nodes[node as usize];
                for (e, &f) in n.edges.iter_mut().zip(&before) {
                    e.inflight = f;
                }
                checked += 1;
            }
        }
        assert!(checked > 50, "{name}: only {checked} shares were checked");
    }
}

/// A pass cut short at a turn is the pass of that many visits: the same
/// leaves, the same edges taken and brought forward, the same counts and
/// values, in a tree with leaves waiting, cached positions and finished
/// games in reach. That is what lets a call be handed its visits at once
/// and stop where it has collided as often as it may.
#[test]
fn a_pass_cut_short_is_the_shorter_pass() {
    for (name, pos) in positions() {
        // The same search twice, left with a batch out.
        let grow = |walk: Walk| {
            let cache = EvalCache::shared(1 << 20);
            run_cached(pos.clone(), 1500, 8, Some(&cache));
            let mut s = Search::new(pos.clone(), puct(1_000_000), &mut Rng::new(0));
            s.set_cache(cache);
            set_walk(&mut s, walk);
            // A tree of a few hundred nodes, left with a batch out.
            loop {
                let n = s.prepare_batch(48, 1);
                if n == 0 {
                    assert!(!s.is_complete(), "{name}: the search ended before the tree had grown");
                    continue;
                }
                if s.nodes.len() > 250 {
                    break;
                }
                let (mut logits, mut values) = (Vec::new(), Vec::new());
                for pos in s.batch_positions() {
                    let (l, v) = keyed_eval(pos);
                    logits.extend(l);
                    values.push(v);
                }
                s.apply_batch(&logits, &values);
            }
            assert_eq!(s.batches_out(), 1, "{name}");
            // The next pass belongs to a batch of its own.
            let out = std::mem::take(&mut s.flights);
            s.waiting.push_back(out);
            s
        };
        let mut collided = 0;
        for (visits, cut) in [(1u32, 0u32), (40, 1), (40, 17), (40, 39), (200, 3), (200, 77), (200, 150), (500, 499), (500, 211)] {
            for walk in [ALONE, WALKS[1], WALKS[3]] {
                let (mut long, mut short) = (grow(walk), grow(ALONE));
                assert!(whole(&long) == whole(&short), "{name}: the same search, grown twice, differs");
                let a = long.pass_cut_at(visits, cut);
                let b = short.pass_cut_at(cut, u32::MAX);
                assert_eq!(a, b, "{name}: {visits} visits cut at {cut}, {walk:?}: collisions");
                collided += a;
                if whole(&long) != whole(&short) {
                    let (l, s) = (whole(&long), whole(&short));
                    let line = l.lines().zip(s.lines()).position(|(a, b)| a != b);
                    panic!("{name}: {visits} visits cut at {cut}, {walk:?}: another tree from line {line:?}");
                }
                assert_eq!(long.tree_digest(), short.tree_digest());
            }
        }
        assert!(collided > 0, "{name}: no visit ran into a waiting leaf");
    }
}

/// The node budget is the budget: every simulation is counted once, whether
/// it went to the network, came from the cache, or ended on a result, and
/// the search stops on the last one, in the middle of a batch if need be.
#[test]
fn the_level_walk_spends_the_budget_and_no_more() {
    for walk in [ALONE, WALKS[0], WALKS[3]] {
        for (sims, max) in [(1u32, 32usize), (2, 32), (31, 32), (33, 32), (100, 256), (801, 128), (4097, 256)] {
            for cached in [false, true] {
                let mut s = Search::new(midgame(), puct(sims), &mut Rng::new(0));
                if cached {
                    let cache = EvalCache::shared(1 << 20);
                    run_cached(midgame(), 3000, 16, Some(&cache));
                    s.set_cache(cache);
                }
                set_walk(&mut s, walk);
                let mut seen = 0;
                while !s.is_complete() {
                    let n = s.prepare_batch(max, 1);
                    assert!(s.simulations() <= sims, "{walk:?}: {} of {sims}", s.simulations());
                    if n == 0 {
                        continue;
                    }
                    seen += n;
                    let (mut logits, mut values) = (Vec::new(), Vec::new());
                    for pos in s.batch_positions() {
                        let (l, v) = keyed_eval(pos);
                        logits.extend(l);
                        values.push(v);
                    }
                    s.apply_batch(&logits, &values);
                }
                assert_eq!(s.simulations(), sims, "{walk:?}, {max} leaves, cache {cached}");
                assert!(seen <= sims as usize + 1);
                let visits: u32 = s.nodes[0].edges.iter().map(|e| e.visits).sum();
                assert_eq!(visits, sims);
                assert_books(&s);
            }
        }
    }
}

/// A call through cached ground comes back to the caller, as it does one
/// simulation at a time: after `32 * max` cached simulations, give or take
/// one pass.
#[test]
fn the_level_walk_rests_in_cached_ground() {
    for (walk, max) in [(ALONE, 1usize), (WALKS[0], 1), (WALKS[0], 8), (WALKS[2], 8)] {
        let cache = EvalCache::shared(1 << 20);
        let patience = (32 * max).max(64) as u32;
        // The search, and then the same search over what it left in the
        // cache.
        for warm in [false, true] {
            let mut s = Search::new(midgame(), puct(12_000), &mut Rng::new(1));
            s.set_cache(cache.clone());
            set_walk(&mut s, walk);
            let (mut most, mut rests, mut asked) = (0, 0, 0);
            while !s.is_complete() {
                let before = s.simulations();
                let n = s.prepare_batch(max, 1);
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
            assert_eq!(s.simulations(), 12_000);
            assert!(most < patience + 2 * max as u32, "{walk:?}: {most} simulations in one call of {max}");
            // One leaf to a call the second search is the first, all of it
            // in the cache. Wider, it soon leaves the ground the first one
            // covered (the stand-in network spreads visits thin), and a
            // call that finds a leaf to send has no reason to rest.
            if warm && max == 1 {
                assert_eq!(asked, 0, "{walk:?}: leaves asked for over known ground");
                assert!(rests >= 12_000 / 64 - 1, "{walk:?}: {rests} rests");
            }
        }
    }
}

/// The level walk still plays chess: it takes a win, stops looking once the
/// root is settled, and refuses a move that loses at once.
#[test]
fn the_level_walk_still_sees_tactics() {
    for walk in [ALONE, WALKS[0], WALKS[3]] {
        for (max, depth) in [(8usize, 1usize), (32, 1), (32, 2)] {
            let win = Connect4::from_moves(&[3, 0, 3, 1, 3, 2]).unwrap();
            let mut s = Search::new(win, puct(400), &mut Rng::new(0));
            set_walk(&mut s, walk);
            drive(&mut s, max, depth, flat_eval, &mut Vec::new());
            assert_eq!(s.proven(), Some(Outcome::Win), "{walk:?} {max} {depth}");
            assert_eq!(s.result().0, 3);
            assert!(s.simulations() < 400, "kept searching a won position");

            let threat = Connect4::from_moves(&[3, 0, 3, 1, 3]).unwrap();
            let mut s = Search::new(threat, puct(800), &mut Rng::new(0));
            set_walk(&mut s, walk);
            drive(&mut s, max, depth, flat_eval, &mut Vec::new());
            assert_eq!(s.result().0, 3, "{walk:?} {max} {depth}: the threat was not blocked");
        }
        let mut s = Search::new(queen_ending(), puct(6000), &mut Rng::new(0));
        set_walk(&mut s, walk);
        drive(&mut s, 64, 1, hashed_eval, &mut Vec::new());
        let (ended, proven) = settled_under(&s, 0);
        assert!(ended >= 5 && proven >= 5, "{walk:?}: {ended} finished games and {proven} proofs");
        assert_books(&s);
    }
}

/// The halving search does not read the setting, and a search can change
/// its walk between batches.
#[test]
fn the_setting_is_read_under_puct_only() {
    let cfg = Config { sims: 200, ..Config::default() };
    let plain = outcome_of(&run_wide(ChessPos::new(), cfg, 3, 16, 4, hashed_eval).0);
    let mut s = Search::new(ChessPos::new(), cfg, &mut Rng::new(3));
    s.set_tree_threads(4);
    loop {
        if s.prepare_batch(16, 4) == 0 {
            break;
        }
        let (mut logits, mut values) = (Vec::new(), Vec::new());
        for pos in s.batch_positions() {
            let (l, v) = hashed_eval(pos);
            logits.extend(l);
            values.push(v);
        }
        s.apply_batch(&logits, &values);
    }
    assert_eq!(outcome_of(&s), plain);

    // Old, then levels, then old again, a batch each: the books balance.
    let mut s = Search::new(midgame(), puct(900), &mut Rng::new(0));
    let mut turn = 0;
    while !s.is_complete() {
        set_walk(&mut s, [Walk::Old, WALKS[0], ALONE][turn % 3]);
        turn += 1;
        if s.prepare_batch(32, 1) == 0 {
            continue;
        }
        let (mut logits, mut values) = (Vec::new(), Vec::new());
        for pos in s.batch_positions() {
            let (l, v) = hashed_eval(pos);
            logits.extend(l);
            values.push(v);
        }
        s.apply_batch(&logits, &values);
    }
    assert_eq!(s.simulations(), 900);
    assert_books(&s);
}

/// What the bridge sends the network for a batch is the same rows whoever
/// packed them.
#[test]
fn the_batch_is_packed_the_same_on_any_thread() {
    use crate::game::Game;
    let planes = <ChessPos as Game>::OBS_SHAPE.0;
    let mut rows = Vec::new();
    for walk in [ALONE, WALKS[0], WALKS[2]] {
        let mut s = Search::new(midgame(), puct(5000), &mut Rng::new(0));
        set_walk(&mut s, walk);
        let mut all = Vec::new();
        loop {
            let n = s.prepare_batch(100, 1);
            if n == 0 {
                break;
            }
            let (mut bits, mut scale) = (vec![0u64; n * planes], vec![0f32; n * planes]);
            let (mut flat, mut lens) = (Vec::new(), Vec::new());
            s.batch_packed(&mut bits, &mut scale, &mut flat, &mut lens);
            // Held to the calls it stands in for.
            let (mut flat2, mut lens2) = (Vec::new(), Vec::new());
            s.batch_policy_indices(&mut flat2, &mut lens2);
            assert_eq!((&flat, &lens), (&flat2, &lens2));
            for (j, pos) in s.batch_positions().enumerate() {
                let (mut b, mut sc) = (vec![0u64; planes], vec![0f32; planes]);
                pos.encode_packed(&mut b, &mut sc);
                assert_eq!((&bits[j * planes..(j + 1) * planes], &scale[j * planes..(j + 1) * planes]), (&b[..], &sc[..]));
            }
            all.push((bits, flat, lens));
            let (mut logits, mut values) = (Vec::new(), Vec::new());
            for pos in s.batch_positions() {
                let (l, v) = hashed_eval(pos);
                logits.extend(l);
                values.push(v);
            }
            s.apply_batch(&logits, &values);
        }
        rows.push(all);
    }
    assert!(rows[0] == rows[1] && rows[0] == rows[2]);
}
