# Our net's value is good on the game and poor next to it

2026-12-28, mercury. warm-A2 (ours, 6x96, trained on Lc0's test80 games) against Lc0's
net of the same size (`11258-96x8-se-5`).

**Our net is the better one on held-out Lc0 positions and loses 160 Elo to Lc0's in
play. The difference is where the value head is asked: on the positions a game
reaches ours is closer to Stockfish, and on the positions next to them, which is where
a search spends its leaves, it is clearly worse.**

## 1. On held-out game positions ours is ahead

32,768 positions from the validation shard (`bench/val_compare.py`). The policy is
scored over the legal moves only, so both nets answer the same question.

| | policy cross-entropy | top-1 | value against the result (MSE, r) | against the search's value (MSE, r) |
|---|---:|---:|---:|---:|
| ours | **2.073** | **48.8 %** | **0.293**, 0.578 | **0.039**, 0.888 |
| Lc0 96x8 | 2.168 | 46.5 % | 0.307, 0.551 | 0.051, 0.851 |

The target's own entropy is 1.504, and the search's value against the result has MSE
0.249. These positions are from the distribution ours was trained on and Lc0's small
net was not, so ours should lead here. It does, and by this table it would be the
stronger net.

## 2. In play it is behind

At equal nodes under PUCT, ours against Lc0 with that net: -177 ± 65 at 800 nodes and
-160 ± 48 at 12,800 (`2026-12-28-gap-to-lc0`, `2026-12-28-play-on-cuda`). Our search
with Lc0's net in it is level with Lc0 (+42 ± 51, +31 ± 35), so the 160 Elo are the
net's.

## 3. Off the game line our value falls behind

`bench/value_offline.py`: 1,200 game positions from the same shard, and for each one
three positions next to it. The reference is Stockfish 19 at 40,000 nodes, its own
win/draw/loss model read as P(win) - P(loss). Mean squared error and correlation
against that reference; the last row is the difference of the errors on the same
positions with a 95 % interval from resampling them.

| | game position | after our net's 2nd-5th choice | after one random move | after two |
|---|---:|---:|---:|---:|
| reference, mean \|v\| | 0.267 | 0.445 | 0.677 | 0.581 |
| ours | **0.072**, r 0.820 | 0.207, r 0.703 | 0.293, r 0.691 | 0.298, r 0.696 |
| Lc0 96x8 | 0.095, r 0.755 | **0.172**, r 0.758 | **0.174**, r 0.810 | **0.189**, r 0.819 |
| ours less Lc0 | -0.023 [-0.029, -0.016] | +0.035 [+0.023, +0.047] | +0.119 [+0.101, +0.137] | +0.109 [+0.092, +0.127] |

- On the game position ours is closer to Stockfish than Lc0's net.
- One step off, on the moves a PUCT search tries next to its first choice, ours is a
  fifth worse.
- After a random move, which is usually a blunder (the reference's mean |v| goes from
  0.27 to 0.68), ours has 1.7 times the error. Lc0's net keeps a correlation of
  0.76 to 0.82 across all four sets; ours drops from 0.82 to 0.69.

## Reading

A search judges a move by the value of what follows it, and most of what it looks at
follows moves that are not played. test80 is the self-play of a strong net: positions
after a bad move are rare in it, and where one occurs the value target is the game's
result, one noisy bit. Our net has learned the positions strong play reaches and not
what is wrong with the others. Lc0's small net comes from a run whose games held more
of them.

This is a statement about training data and targets, not about size: the two nets
are the same size.

## What follows for the network work

- **The value-mix test (N0) matters more than the plan assumed.** The store holds the
  search's own value for every position (`search_wdl`). After a mistake that value says
  so at once; the game result says so only on average. Mixing it into the target is
  free and is queued.
- **Held-out loss on Lc0's games does not rank nets for play.** `value_offline.py` is a
  second yardstick that costs seven minutes and no games; a net should be read on both.
- **Data from off the line.** Our own self-play at low node counts, which the plan
  comes to after the warm start, makes exactly these positions. So would labelling
  positions next to the game with a teacher. Neither is tried here.

## What this does not show

- That closing this gap closes the 160 Elo. It is a mechanism that fits, measured on
  the value head alone; the policy off the line is not measured.
- Anything about a search's real leaves. "2nd-5th choice" and "random move" stand in
  for them; the leaves themselves are not sampled, because the bridge does not hand
  out their positions.
- Stockfish at 40,000 nodes is a reference, not the truth, and its win/draw/loss model
  is fitted to its own games.

## Reproduce

```
python bench/val_compare.py   runs/lc0-data/store-val runs/mA/A2/gen1.pt 96x8.onnx
python bench/value_offline.py runs/lc0-data/store-val runs/mA/A2/gen1.pt 96x8.onnx
```

`96x8.onnx` is `lc0 leela2onnx --input=11258-96x8-se-5.pb.gz --output=96x8.onnx`.
Needs `stockfish` on the path and the `python-chess` and `onnx` packages.
