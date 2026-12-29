# What fixes our value off the game line

2026-12-29, mercury. Follows `2026-12-28-value-off-the-game-line.md`: warm-A2's value is
as good as Lc0's 96x8 net on the positions a game reaches and has 1.7 times its error
one random move away, and that is where the 160 Elo between the two nets fit.

Three causes were possible: the value target (the game's result, one noisy bit), the
games (test80 is strong play, with few mistakes in it), or simply that positions off a
game are not in the data. Each is a short continuation of warm-A2 on mercury, scored
with `bench/value_offline.py`.

**The first two are not it. Mixing the search's value into the target makes the
off-line error slightly worse, and adding early games with twice the mistakes moves it
by less than the noise.**

## The arms

All continue warm-A2 for 12,000 steps of 1,024 positions (12.3M positions, 50 minutes
on mercury) at a peak learning rate of 1e-4 with a cosine decay, seed 0, on the six
test80 shards warm-A2 was trained on (29.1M positions).

Value error against Stockfish 19 at 40,000 nodes on 1,200 held-out game positions and
the positions next to them (mean squared error, lower is better):

| arm | game position | after our net's 2nd-5th choice | after one random move | after two |
|---|---:|---:|---:|---:|
| warm-A2 as it was | 0.072 | 0.207 | 0.293 | 0.298 |
| control: result as the target | 0.075 | 0.214 | 0.304 | 0.309 |
| half result, half search value | 0.075 | 0.214 | 0.320 | 0.317 |
| search value as the target | 0.078 | 0.225 | 0.332 | 0.329 |
| control with early games mixed in | 0.077 | 0.215 | 0.297 | 0.303 |
| Lc0 96x8 | 0.095 | 0.173 | 0.175 | 0.190 |
| Lc0 15x192 (400 positions) | 0.051 | 0.111 | 0.096 | 0.102 |

The interval on a difference of two of these errors is about ± 0.018 after a random
move, so the control's 0.304 against warm-A2's 0.293 is what a continuation does by
itself.

On Lc0's held-out game positions the arms are alike, as they should be: policy
cross-entropy 2.070 to 2.075, top-1 47.2 to 47.3 % (46.6 % with the early games, which
are another distribution).

## 1. The value target is not the cause

`--value-mix` sets the target to (1 - mix) x the game's result + mix x the root value
of the search that made the move, which the store holds for every position. The search
value says at once that a move was a mistake, so it could have taught what the result
teaches only on average.

It does not. After a random move the error goes 0.304, 0.320, 0.332 for a mix of 0,
0.5 and 1, and the same order holds after two moves and on the alternatives. A cleaner
target on the same positions teaches nothing about positions that are not there.

## 2. Early games are too close to late ones to tell

Six shards from the first two weeks of test79 (10.5M positions), mixed in so that 28 %
of the games drawn are early ones, result as the target.

`mistakes.py` counts the moves after which the search's own value falls:

| shards | moves losing more than 0.1 | more than 0.5 | decisive games |
|---|---:|---:|---:|
| test79, first day | 3.3 % | 0.0 % | 96 % |
| test79, days 2 to 16 | 2.0 to 2.5 % | 0.2 % | 71 to 82 % |
| test80, 2025 | 1.2 % | 0.1 % | 50 % |

Early games hold about twice the mistakes of late ones, by a measure that undercounts
them (a weak net does not see its own). That is still one move in fifty. After one
random move the reference's mean |value| is 0.68: nearly every such position is a
mistake. The arm reads 0.297 against the control's 0.304, inside the noise.

So this arm does not say that mistakes in the data do not help. It says that a
run's early games are not a cheap source of them.

## 3. Positions off the line, with a teacher's value

Running. `bench/offline_shard.py` leaves every game of the six shards at five plies by
one move, half of them random and half a move the game's search visited and did not
play, and has Lc0's 15x192 net label the position after it (its error there is 0.096,
a third of ours). The arm takes the control's batches and 512 of these positions on
top of each. Its off-line error and its play against the control at equal nodes
follow here.

## Reproduce

The scripts as they ran are in `2026-12-29-off-the-line-arms/`, with the log and each
arm's `value_offline.py` output. They name this session's folders; the commands in
them are what matters.
