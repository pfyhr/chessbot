//! Simulations that run into a leaf that is waiting: how many a batch may
//! have ([`Search::set_collisions`]), and that they are counted in flight
//! while their batch is gathered and no longer. For both walks.

use super::*;
use crate::chess::ChessPos;

/// The one-at-a-time walk, the level walk alone and on three threads.
const WALKS: [usize; 3] = [0, 1, 3];

fn set_walk<G: Game>(s: &mut Search<G>, walk: usize) {
    match walk {
        0 => s.set_tree_threads(1),
        threads => s.set_level_walk(threads),
    }
}

fn answers<G: Game>(s: &Search<G>) -> (Vec<f32>, Vec<f32>) {
    let (mut logits, mut values) = (Vec::new(), Vec::new());
    for pos in s.batch_positions() {
        let (l, v) = hashed_eval(pos);
        logits.extend(l);
        values.push(v);
    }
    (logits, values)
}

/// Every edge counts in flight the leaves that are out below it, and
/// nothing else.
fn assert_in_flight_is_the_leaves_out<G: Game>(s: &Search<G>, when: &str) {
    assert!(s.phantoms.is_empty(), "{when}: collisions outlived their gather");
    let mut expected: HashMap<(u32, usize), u32> = HashMap::new();
    for flight in s.waiting.iter().flatten().chain(&s.flights) {
        for &step in &flight.path {
            *expected.entry(step).or_default() += 1;
        }
    }
    for (i, n) in s.nodes.iter().enumerate() {
        for (k, e) in n.edges.iter().enumerate() {
            let out = expected.get(&(i as u32, k)).copied().unwrap_or(0);
            assert_eq!(e.inflight, out, "{when}: node {i} edge {k}");
        }
    }
}

/// Drive a search to its end with up to `depth` batches out, calling
/// `after` once a batch has been gathered, with its size and the size asked
/// for. Returns the sizes.
fn drive<G: Game>(s: &mut Search<G>, max: usize, depth: usize, mut after: impl FnMut(&Search<G>, usize)) -> Vec<usize> {
    let mut out = VecDeque::new();
    let mut sizes = Vec::new();
    loop {
        let n = if out.len() < depth { s.prepare_batch(max, 1) } else { 0 };
        if out.len() < depth {
            after(s, n);
        }
        if n > 0 {
            sizes.push(n);
            out.push_back(answers(s));
            if out.len() < depth {
                continue;
            }
        }
        match out.pop_front() {
            Some((logits, values)) => s.apply_batch(&logits, &values),
            None if s.is_complete() => break,
            None => {}
        }
    }
    sizes
}

/// The visits that found nothing to evaluate stop being counted when their
/// batch has been gathered, whether or not it has leaves to send: with any
/// number of batches out, what is in flight is the leaves that are out.
#[test]
fn collisions_are_counted_while_their_batch_is_gathered_and_no_longer() {
    for walk in WALKS {
        for (max, depth) in [(8usize, 1usize), (64, 1), (32, 2), (128, 2), (16, 4)] {
            let mut s = Search::new(midgame(), puct(1500), &mut Rng::new(0));
            set_walk(&mut s, walk);
            let mut collided = 0;
            let when = format!("walk {walk}, {max} leaves, {depth} out");
            drive(&mut s, max, depth, |s, _| {
                collided += s.collided;
                assert_in_flight_is_the_leaves_out(s, &when);
            });
            assert!(collided > 0, "{when}: no simulation ever ran into a waiting leaf");
            assert_eq!(s.simulations(), 1500);
            assert_books(&s);
        }
    }
}

/// A batch goes out once the allowed share of its size has run into waiting
/// leaves, and never with more: under either walk, whatever the share, with
/// batches out or not. The level walk hands out many visits at a time and
/// has to hold itself to it.
#[test]
fn a_batch_collides_no_more_than_allowed() {
    for walk in WALKS {
        for percent in [1u32, 5, 25, 60, 100] {
            for (max, depth) in [(8usize, 1usize), (64, 1), (256, 1), (64, 2), (256, 3)] {
                let mut s = Search::new(midgame(), puct(3000), &mut Rng::new(0));
                set_walk(&mut s, walk);
                s.set_collisions(percent);
                assert_eq!(s.collisions(), percent);
                let allowed = (max * percent as usize).div_ceil(100) as u32;
                let (mut most, mut short) = (0, 0);
                let when = format!("walk {walk}, {percent} %, {max} leaves, {depth} out");
                drive(&mut s, max, depth, |s, n| {
                    assert!(s.collided <= allowed, "{when}: {} collided, {allowed} allowed", s.collided);
                    most = most.max(s.collided);
                    // A batch that is not full, with budget left, went out
                    // because it had collided as often as it may.
                    if n < max && s.simulations() < 3000 && s.nodes[0].expanded {
                        short += 1;
                        assert_eq!(s.collided, allowed, "{when}: a batch of {n} went out early");
                    }
                });
                assert_eq!(s.simulations(), 3000, "{when}");
                assert!(most == allowed || short == 0, "{when}: at most {most} of {allowed}");
                assert_books(&s);
            }
        }
    }
}

/// A quarter is what a batch was always allowed, and what it is allowed
/// unless set; the setting is held between 1 and 100.
#[test]
fn a_quarter_is_allowed_unless_set() {
    for walk in WALKS {
        let run = |percent: Option<u32>| {
            let mut s = Search::new(midgame(), puct(2000), &mut Rng::new(0));
            set_walk(&mut s, walk);
            if let Some(p) = percent {
                s.set_collisions(p);
            }
            let mut digests = Vec::new();
            let sizes = drive(&mut s, 64, 2, |s, _| digests.push(s.tree_digest()));
            (sizes, digests, outcome_of(&s))
        };
        assert!(run(None) == run(Some(25)), "walk {walk}");
        assert!(run(None) != run(Some(5)), "walk {walk}");
    }
    let mut s = Search::new(ChessPos::new(), puct(10), &mut Rng::new(0));
    assert_eq!(s.collisions(), 25);
    for max in [1usize, 2, 3, 4, 5, 31, 32, 33, 128, 255, 256, 1024] {
        assert_eq!(s.allowed(max), max.div_ceil(4), "the quarter of {max}");
    }
    s.set_collisions(0);
    assert_eq!((s.collisions(), s.allowed(64)), (1, 1));
    s.set_collisions(1000);
    assert_eq!((s.collisions(), s.allowed(64)), (100, 64));
}

/// The fewer collisions a batch may have, the sooner it goes out: more
/// calls, with fewer leaves each.
#[test]
fn fewer_collisions_allowed_is_narrower_batches() {
    for walk in WALKS {
        let calls = |percent: u32| {
            let mut s = Search::new(midgame(), puct(6000), &mut Rng::new(0));
            set_walk(&mut s, walk);
            s.set_collisions(percent);
            drive(&mut s, 256, 1, |_, _| {}).len()
        };
        let (few, quarter, all) = (calls(3), calls(25), calls(100));
        assert!(few > quarter && quarter >= all, "walk {walk}: {few}, {quarter}, {all} calls");
    }
}
