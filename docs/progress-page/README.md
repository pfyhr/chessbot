# Progress page

The data files and the page of the progress dashboard (a Claude artifact made from the
dashboard type, private to its owner). The numbers are copied from the write-ups under
`bench/results/`, from `bench/gauntlet/` and from the rental ledger; nothing here is
computed by a script in the repository.

| file | what | from |
|---|---|---|
| `gate.csv` | gate matches against Lc0 at its defaults, 5+0.05 on a rented 5090 | `2026-12-28-clock-gate`, `2026-12-29-trt-gate`, `2026-12-30-keep-tree`, `2026-12-30-time-use` |
| `pool.csv` | ratings at fixed nodes, zero is Lc0 96x8 at 800 nodes | `bench/gauntlet/pool.ratings`, `ratings.tsv` |
| `steps.csv` | matches between the nets of the size study and of the two long runs (10x128, 15x192) | jupiter `runs/j.log`, `runs/n1/clock/matches.log`, `runs/n2/clock/matches.log`, `runs/n3/clock/matches.log` |
| `nets.csv` | top-1 and policy loss (over the legal moves) of every net on the same 307,200 validation positions, training time, card speed of the size-study nets | `bench/val_large.py` (`runs/n5/val_large.jsonl`, `runs/n5/val_large-older.jsonl`), `runs/n*/*/log.jsonl`, the net-size box |
| `engine.csv` | engine changes at the clock | `2026-12-30-keep-tree`, `-time-use`, `-tree-threads` |
| `speed.csv` | nodes a second against Lc0 on the gate box | `2026-12-30-tree-threads` |
| `rentals.csv` | rented boxes with a rental log | `bench/rentals.tsv` on `head-bench` |
| `index.html` | the page: charts and tables drawn with d3 from the files above | |

To update: change a file, upload it to the artifact as a new asset and point the dataset
of the same name at it.
