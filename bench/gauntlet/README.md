# The gauntlet's pool

Played 2026-12-28 on mercury with `bench/gauntlet.sh pool`: 28 pairings of 100 games at fixed nodes,
one thread each, openings from `bench/openings-8moves-4000.epd`. What was played is in
`pool.versions` (Stockfish 19, Lc0 0.32.1, the 96x8 net and the book by their hashes); `rate`
refuses to run against anything else.

| member | rating | ± | score in the pool |
|---|---:|---:|---:|
| sf19@250 | −670 | 62 | 6.7 % |
| lc0-96x8@50 | −480 | 47 | 18.8 % |
| sf19@1000 | −297 | 45 | 33.3 % |
| lc0-96x8@200 | −247 | 38 | 37.5 % |
| lc0-96x8@800 | 0 | anchor | 58.3 % |
| lc0-96x8@3200 | +207 | 36 | 74.9 % |
| sf19@4000 | +207 | 41 | 74.9 % |
| sf19@16000 | +547 | 55 | 95.6 % |

The pool spans about 1,200 Elo with a member every 200 or so in the middle, where our nets are.

## Nets rated against it

`bench/gauntlet.sh rate`, PUCT with 8 leaves a call, 100 games against each of the eight members
(`runs/<tag>.tsv`, `ratings.tsv`).

| net | nodes | rating | ± | against Lc0 96x8 at the same nodes |
|---|---:|---:|---:|---:|
| warm-A2 | 200 | −391 | 28 | −144 by the ratings; 17.5 % head to head |
| warm-A2 | 800 | −133 | 29 | −133 by the ratings; 41.5 % head to head |
| warm-A2 | 3,200 | +106 | 39 | −101 by the ratings; 39.2 % head to head |

| control (warm-A2 continued 12,000 steps) | 800 | −171 | 33 | 27.0 % head to head |
| off-line arm (the same with 1.3M positions off the games, a teacher's labels) | 800 | −60 | 33 | 46.5 % head to head |

The last two rows are from 100 games against each of four members (Lc0 at 200 and 800,
Stockfish at 1,000 and 4,000), played with Homebrew's engines before the folder below was
made. By the ratings the off-line arm is 111 above its control; head to head it is +70 ± 26
over 400 games (`bench/results/2026-12-29-what-fixes-the-value-off-the-line.md`).

The row at 3,200 nodes is from 60 games against each of four members (Lc0 at 800 and 3,200,
Stockfish at 1,000 and 4,000), the ones near enough to it to tell.

warm-A2 is 100 to 145 Elo below Lc0's net of the same size at equal nodes, and the intervals do not
say whether the distance changes with nodes. A factor of four in nodes is worth 258 Elo to it between
200 and 800 and 239 between 800 and 3,200. Lc0's net gains 247 and 207 over the same steps.

## How well one number fits

The fit puts every member on one line. Against the 28 pairings its expected scores are off by 3.8
points of score (root mean square). The pattern in what is left over:

- **A step in nodes looks larger inside one engine than across engines.** Lc0 at 200 nodes scores
  11.5 % against Lc0 at 800, where the ratings say 19 %; 50 against 200 and 800 against 3,200 show
  the same (12 % for 21 %, 16 % for 23 %).
- Across engines it goes the other way: Lc0 at 50 nodes scores 34 % against Stockfish at 1,000 where
  26 % is expected.

So a rating here is an average over both kinds of opponent, and a net's head-to-head result against
one member can differ from the rating difference by up to about 100 Elo (Lc0 at 200 nodes against
Lc0 at 800: −354 head to head, −247 by the ratings). Two nets are compared by their
ratings against the whole pool, not by one pairing.

## The engines

The pool is frozen only while its two engines are, and Homebrew replaces a binary when it likes
(its Lc0 bottle is rebuilt with every change of the abseil it links). So the engines are files of
our own keeping in `~/repos/chessbot-engines/bin` (or `$CHESSBOT_ENGINES`), the same two on every
machine that rates, and `gauntlet.sh` and the benches take them before anything on PATH
(`bench/engines.py`):

- `stockfish`: Stockfish 19, the file out of Homebrew's bottle; it links only system libraries.
- `lc0`: Lc0 v0.32.1 built from source at the commit Homebrew builds (`fd71a2d`), with its own
  abseil and eigen:
  `meson setup build --buildtype=release -Dgtest=false -Ddefault_library=static --force-fallback-for=abseil-cpp,eigen`,
  then `ninja -C build`. The folder's `README.md` and `SHA256` say the rest.

The pool itself was played with Homebrew's Lc0 0.32.1 (`Lc0 v0.32.1+git.dirty`: the same commit
with one patch that takes abseil from the system). The two were compared on jupiter at fixed nodes
with the pool's net and one thread, 2026-12-29. As the first search of a process, four positions
(800 and 3,200 nodes) gave the same last line, node count and move from both, run after run. As the
third search of a process a drawn rook ending gave one of two moves (the search stops near 3,544
or near 3,800 nodes), and each binary gave both in ten runs (Homebrew's six times one and four
the other, ours four and six): what Lc0 does at a node limit depends a little on timing. `pool.versions` names the source build since then, so `rate` asks
for the folder.

## Files

- `pool.tsv`: the round robin, `a b wins draws losses` for `a`.
- `pool.ratings`: the table above as the script printed it.
- `pool.versions`: what `rate` checks before it plays.
- `runs/<tag>.tsv`: one net against the pool; `ratings.tsv`: one line a rated net.
