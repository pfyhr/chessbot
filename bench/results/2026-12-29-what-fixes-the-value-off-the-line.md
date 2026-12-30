# What fixes our value off the game line

2026-12-29, mercury. Follows `2026-12-28-value-off-the-game-line.md`: warm-A2's value is
as good as Lc0's 96x8 net on the positions a game reaches and has 1.7 times its error
one random move away, and that is where the 160 Elo between the two nets fit.

Three causes were possible: the value target (the game's result, one noisy bit), the
games (test80 is strong play, with few mistakes in it), or simply that positions off a
game are not in the data. Each is a short continuation of warm-A2 on mercury, scored
with `bench/value_offline.py`.

**The first two are not it, and the third is. Mixing the search's value into the
target makes the off-line error slightly worse, and early games with twice the mistakes
move it by less than the noise. Adding positions one move off the games, with a
teacher's value, cuts the error after a random move from 0.304 to 0.126, below Lc0's
net of our size, and the net that results beats the control by 60 ± 39 Elo at 800
nodes.**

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
| **control with positions off the line added** | 0.075 | **0.159** | **0.126** | **0.170** |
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

## 3. Positions off the line, with a teacher's value: this is it

`bench/offline_shard.py` leaves every game of the six shards at five plies by one
move: half the time a random legal move, half the time a move the game's search
visited and did not play, drawn by its visits. The position after that move is a
training position, 1,312,965 of them, made in 16 minutes. Lc0's 15x192 net
(`t40-42850`) gives each its policy and its win/draw/loss; its own error after a random
move is 0.096, a third of ours. For the side to move the teacher's mean value is +0.49
after a random move and +0.20 after a visited one.

The arm takes the control's batches, the same 1,024 game positions a step, and 512 of
these on top (`train_supervised --extra`): 75 minutes on mercury.

| | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| control | 0.075 | 0.214 | 0.304 | 0.309 |
| with positions off the line | 0.075 | 0.159 | 0.126 | 0.170 |
| less Lc0 96x8, same positions | -0.020 [-0.026, -0.013] | -0.013 [-0.022, -0.004] | -0.047 [-0.056, -0.038] | -0.024 [-0.035, -0.012] |

- The error after a random move falls by more than half and is now below Lc0's net of
  the same size on all four sets.
- Two random moves were not trained on (every line leaves its game once), and that
  error falls from 0.309 to 0.170. It is not the test's own shape learned by heart.
- On the game positions nothing is lost against Stockfish (0.075). Against Lc0's
  held-out games the policy is a little worse: cross-entropy 2.076 against 2.071,
  top-1 47.0 % against 47.3 %.

**In play: +60 ± 39 Elo.** The arm against the control, 800 nodes each, PUCT with 8
leaves a call, 200 games from the gauntlet's book: 74 wins, 86 draws, 40 losses
(58.5 %), no faults. The gap to Lc0's net of our size was about 160 Elo at equal
nodes.

## 4. Our own search as the teacher

`value_offline.py --search N` scores the root value of a PUCT search of N nodes with
warm-A2 on the same four sets (correlation with the reference in brackets):

| | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| warm-A2, bare | 0.072 (0.82) | 0.207 (0.70) | 0.293 (0.69) | 0.298 (0.70) |
| warm-A2, 50 nodes | 0.064 (0.85) | 0.153 (0.81) | 0.169 (0.84) | 0.155 (0.87) |
| warm-A2, 200 nodes | 0.066 (0.85) | 0.154 (0.82) | 0.177 (0.84) | 0.159 (0.88) |
| warm-A2, 800 nodes | 0.069 (0.85) | 0.158 (0.82) | 0.182 (0.84) | 0.166 (0.88) |
| Lc0 96x8, bare | 0.095 (0.76) | 0.172 (0.76) | 0.174 (0.81) | 0.189 (0.82) |

- **Fifty nodes of our own search are as good a label off the line as Lc0's bare net
  of our size**, and most of the way from our bare net to the 15x192 teacher by
  correlation (0.69, 0.84, 0.87).
- More nodes do not help by this measure: the correlation creeps up and the error
  does not fall. What the bare net misses there is mostly one move deep, and a small
  search sees it.

So the positions can be labelled without an Lc0 net, at fifty network calls a
position.

**The arm.** The same 1,312,965 lines, each labelled by a 50-node search of warm-A2
(visit shares as the policy, the root value as win less loss; 95 minutes of labelling
on mercury at 224 lines a second), then the same continuation:

| | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| control | 0.075 | 0.214 | 0.304 | 0.309 |
| lines labelled by our own search | 0.075 | 0.190 | 0.205 | 0.220 |
| lines labelled by Lc0's 15x192 net | 0.075 | 0.159 | 0.126 | 0.170 |

- One round of our own labels takes the error after a random move from 0.304 to 0.205,
  a bit over half of what the Lc0 teacher's labels do. The student cannot be better
  than its labels (0.169), and it gets most of the way to them.
- On Lc0's held-out games its policy is no worse than the control's (top-1 47.4 %
  against 47.3 %), where the teacher's arm lost a little (47.0 %).
- The labels improve with the net. With the teacher's arm as the net, a 50-node search
  reads 0.123 after a random move and 0.129 after two, with correlations of 0.86 and
  0.88: what Lc0's 15x192 net reads bare. A second round would train on better labels
  than the first.

**In play the gain is not there to see.** Against the control at 800 nodes, two matches
of 200 games with different openings:

| | won | drawn | lost | Elo |
|---|---:|---:|---:|---:|
| mercury, seed 7301 | 67 | 77 | 56 | +19 ± 38 |
| jupiter, seed 7302 | 65 | 76 | 59 | +10 ± 36 |
| together | 132 | 153 | 115 | +15 ± 27 |

The teacher's arm scored +60 ± 39 over 200 games. So a bit over half the fall in value
error has bought between nothing and 40 Elo. `2026-12-29-move-loss.md` prices the moves
of the three nets on 8,000 positions and finds the same: at 800 nodes the teacher's arm
loses a tenth less than the control, the own-search arm about half of that with zero
still inside its interval. The second round follows.

**A second round lowers the value error again and does not show in play.** The
first-round net labelled new lines (3,000 games from each of the 88 shards, another
seed, 1,306,397 lines) with its own 50-node search, and training went on from it for
another 12,000 steps (`jupiter/j2.sh`):

| | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| control | 0.075 | 0.214 | 0.304 | 0.309 |
| own search, round one | 0.075 | 0.190 | 0.205 | 0.220 |
| own search, round two | 0.075 | 0.178 | 0.163 | 0.183 |
| lines labelled by Lc0's 15x192 net | 0.075 | 0.159 | 0.126 | 0.170 |

At 800 nodes on jupiter, 200 games each: round two against round one 58 wins, 88 draws,
54 losses, **+7 ± 32**; round two against the control 60, 88, 52, **+14 ± 34** (round
one against the control: +15 ± 27 over 400). Two thirds of the teacher arm's fall in
value error, and no more Elo than round one. The value error off the line is not what
the teacher arm's +70 was made of; `2026-12-29-move-loss.md` finds half of that gain in
the teacher's policy labels.

What is running to tell the two arms apart (`2026-12-29-off-the-line-arms/jupiter/`):
the teacher's labels on the game line instead of off it, the teacher's policy alone
and its value alone (`offline_shard.py --stay`, `--own-head`), and
`bench/move_loss.py`, which has Stockfish price the moves each net picks on the same
positions. Their results are not in this file yet.

## 5. Controls: it is the positions, and more of the teacher adds nothing by this measure

Run on jupiter the same day (`2026-12-29-off-the-line-arms/jupiter/`; its value test
reproduces mercury's for the control to the third decimal). Value error against
Stockfish:

| arm | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| control | 0.075 | 0.214 | 0.304 | 0.309 |
| teacher's labels **on** the game line (`t40-online`) | 0.075 | 0.206 | 0.282 | 0.290 |
| teacher's labels off the line (`offline`, section 3) | 0.075 | 0.159 | 0.126 | 0.170 |
| the same with 5.2M lines, 36,000 steps, all 88 shards (`t40-long`) | 0.076 | 0.155 | 0.123 | 0.160 |

- **The teacher's labels on the game's own positions do next to nothing** (0.304 to
  0.282, hardly outside the ±0.018 of the measure). The same games, the same plies, the
  same teacher and schedule, one move off the line: 0.126. For the value error, what
  the net lacked was the positions. For the moves it picks that is only part of it:
  by `2026-12-29-move-loss.md` this arm also loses less than the control with a search
  on top (−0.16 at 800 nodes, the off-line arm −0.29).
- **Four times the lines and three times the steps end where the short arm did**
  (0.123 against 0.126). The student reads these positions about as well as it is going
  to from this teacher, whose own error there is 0.096.

The off-line arm's match against the control was repeated on jupiter with other
openings: 84 wins, 78 draws, 38 losses, +81 ± 38. With mercury's 200 games (74, 86, 40)
that is 158 wins, 164 draws and 78 losses over 400, **+70 ± 26**.

### One head's labels at a time

The same off-line positions, with the teacher's labels for one head and our own bare
net's output (warm-A2) as the target for the other:

| arm | game position | 2nd-5th choice | one random move | two |
|---|---:|---:|---:|---:|
| control | 0.075 | 0.214 | 0.304 | 0.309 |
| teacher's policy only (`t40-policy`) | 0.073 | 0.205 | 0.290 | 0.301 |
| teacher's value only (`t40-value`) | 0.075 | 0.152 | 0.129 | 0.169 |
| both (`offline`) | 0.075 | 0.159 | 0.126 | 0.170 |

- **The value fix is the teacher's value labels and nothing else.** The value-only arm
  ends where the full arm does; the policy-only arm ends where the control does.
- **The moves gain from both heads.** Move loss at 800 nodes on game positions, against
  the control (`2026-12-29-move-loss.md`): policy only −0.19 [−0.33, −0.05], value only
  −0.15 [−0.32, +0.01], both −0.29 [−0.47, −0.12]. The two parts roughly add.

### The on-line arm in play

`t40-online` against the control at 800 nodes, 200 games on jupiter (seed 7302): 65
wins, 75 draws, 60 losses, **+9 ± 35**. Its move loss said −0.16; the match cannot tell
that from zero or from half the off-line arm's gain.

### The long arm in play

`t40-long` against the short off-line arm at 800 nodes, 200 games on jupiter (seed
7303): 59 wins, 103 draws, 38 losses, **+37 ± 31**. By the value error the two were the
same (0.123 against 0.126) and by move loss the long arm was 0.06 ahead, well inside
the interval. The match puts zero just outside its own: more of the teacher probably
does add something, and the value test does not see it.

## Reading

The value head was never bad at chess; it had not been shown the positions a search
asks about. An hour of them moves the error more than any change of target on the
game positions did, and about a third of the net's gap to Lc0 goes with it (60 of
roughly 160 Elo, both with wide intervals).

What this arm is and is not:

- It is a distillation: the labels are an Lc0 net's. By the project's rules that makes
  it a test, not a net to pass a stage with. What it shows is which data is missing.
- The same positions can be labelled by our own search, which is what self-play does.
  Section 4 asks how good that label is: good by the value error, and by matches and
  move loss worth about half the teacher's gain, with nothing excluded yet.
- It is short. 12,000 steps at a learning rate of 1e-4 from a finished net, 1.3M
  lines seen about five times each. How much more a longer run, deeper lines or a larger
  share buys is not measured.

## Reproduce

The scripts as they ran are in `2026-12-29-off-the-line-arms/`, with the log and each
arm's `value_offline.py` output. They name this session's folders; the commands in
them are what matters.
