"""A UCI engine, so any real chess GUI can drive the network.

UCI is the interface every chess GUI, tournament runner and bot bridge speaks.
Implementing it once buys Arena, Cute Chess, En Croissant, Nibbler, BanksiaGUI,
`fastchess` for SPRT, and lichess-bot -- none of which need to know anything about
this project.

    chess-uci                       # speaks UCI on stdin/stdout
    chess-uci --run runs/pw-32      # a specific run

The engine is Python because the network is: search lives in Rust, but inference
is PyTorch. A GUI spawns this as a subprocess and neither knows the difference,
beyond a second or two of import time at startup.

Options exposed to the GUI:

    Generation   which checkpoint to play (default: the latest)
    Sims         search simulations per move when no clock is given
    RootActions  root moves the Gumbel search considers (32 by default; the
                 PUCT search does not read it). Whether 16 or 32 plays better
                 depends on the net and the nodes: warm-A2 at 400 nodes gains
                 89 ± 41 Elo from 16 (bench/results/2026-12-29-search-
                 constants-at-400-nodes.md)
    Leaves       positions one search sends to the network per call (32 by
                 default). The search hands out one leaf per root contender
                 at a time, which gives the same result as one at a time in
                 far fewer calls; 1 is the old behaviour
    LeavesPerMove  leaves one root move may have waiting at once (16 by
                 default). Above 1 it fills the calls of the late phases,
                 where few root moves are left: about three times the nodes
                 per second from a wider search that is worth less per node.
                 1 is the exact search, for measurements that must not
                 depend on batching
    CVisit, CScale  constants of the search's value transform: a move's value
                 counts as (CVisit + most visits of any sibling) x CScale
                 against its policy logit. 50 and 0.1 by default, chosen for
                 tens of simulations a move; exposed so they can be measured
                 at hundreds and thousands
    RootNoise    Gumbel noise at the root (true by default). It is self-play's
                 exploration; in a real game it only adds variety, and off
                 the engine plays its best-ranked move every time
    KeepTree     keep the tree from one move to the next (false by default):
                 a search starts from what the last one built under the moves
                 played since, as Lc0's does, and `go nodes` counts those
                 visits as searched. PUCT only
    TreeThreads  threads that gather a network call's leaves and take in its
                 results (1 by default, which is the walk as it always was).
                 With 2 or more the call's visits are handed down the tree
                 level by level, each subtree on its own thread: the same
                 search for every number of threads, and another one than
                 at 1. For where the network is fast and the tree is what
                 the time goes to. PUCT only
    Collisions   how many simulations of a network call may run into leaves
                 that are waiting before the call goes out as it is, in
                 percent of `Leaves` (25 by default). Lower, calls go out
                 less full and their leaves are chosen closer to how one at
                 a time would choose them. PUCT only
    Device       mps / cpu / cuda
"""

from __future__ import annotations

import argparse
import math
import os
import random
import re
import select
import sys
import time
from pathlib import Path

import chessbot_core as cc
import numpy as np
import torch

from .net import Net, load_checkpoint, net_from_checkpoint

ENGINE_NAME = "chessbot"
ENGINE_AUTHOR = "pontus"

# Clock play. One search per move, sized from the measured speed and cut at
# the deadline; see `Engine.go_timed`.
MOVE_OVERHEAD = 0.02  # seconds held back for picking the move and writing it
CLOCK_SHARE = 0.5  # never plan to spend more than this share of the clock on one move
MAX_TIMED_SIMS = 500_000  # about 1 KB a node; this is where memory, not time, decides
EARLY_STOP_EVERY = 8  # network calls between two looks at whether the move is settled
TIME_USE_RATE = 0.2  # weight of the last move in the running share of the allowance used
TIME_USE_FLOOR = 0.3  # the allowance is never raised by more than one over this
INFO_EVERY = 1.0  # seconds between progress reports during a clock search
# Batch sizes the network is called with. A search asks for anything from 1 to
# `Leaves` positions, and MPS builds a graph for every new input shape: about
# 0.1 s each, on the clock, the first time a size turns up. So batches are
# padded up to one of these, and `warm_up` builds them all before the game.
BATCH_SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024)


def padded_size(n: int) -> int:
    return next((b for b in BATCH_SIZES if b >= n), n)

# Lc0's win-probability to centipawn mapping. Any monotonic transform would do;
# this one is the convention GUIs are used to reading.
def value_to_cp(v: float) -> int:
    v = max(-0.9999, min(0.9999, v))
    return int(round(111.7 * math.tan(1.5620688421 * v)))


def score_of(proven: str | None, value: float) -> str:
    """A proven result is a certainty and is reported as mate, not as a number.

    The distance to mate is not tracked, so it is stated as the shortest it could
    be: honest about the sign, approximate in depth.
    """
    if proven == "win":
        return "mate 1"
    if proven == "loss":
        return "mate -1"
    return f"cp {value_to_cp(value)}"


def wdl_of(value: float) -> str:
    """Win/draw/loss in UCI's per-mille form.

    The network produces WDL natively; centipawns are the derived quantity, so
    reporting both loses nothing and GUIs that understand WDL show the better one.
    """
    w = max(0.0, min(1.0, (value + 1) / 2))
    draw = max(0.0, 1.0 - abs(value))
    win = max(0.0, w - draw / 2)
    loss = max(0.0, 1.0 - win - draw)
    total = win + draw + loss or 1.0
    return f"wdl {int(win / total * 1000)} {int(draw / total * 1000)} {int(loss / total * 1000)}"


def halving_spend(sims: int, legal: int, considered: int) -> int:
    """Simulations a search given a budget of `sims` actually runs.

    Sequential halving gives every contender in a phase the same whole number
    of visits, `sims // (phases * contenders)`, so part of the budget is never
    spent: 162 of 196 with 20 legal moves, 120 of 128 with 32. This mirrors
    `begin_phase` and `next_root_edge` in `mcts.rs`; `test_uci_clock.py` holds
    the two together.
    """
    m = max(1, min(considered, legal))
    phases = max(1, (m - 1).bit_length())
    used = 0
    while m > 1 and used < sims:
        used += min(max(sims // (phases * m), 1) * m, sims - used)
        m = (m + 1) // 2
    return used


def settled(visits: list[int], to_come: float) -> bool:
    """Whether the most visited root move stays that if `to_come` more visits all go to another."""
    top = sorted(visits, reverse=True)[:2]
    return len(top) == 1 or top[0] - top[1] > to_come


def budget_for(target: int, legal: int, considered: int) -> int:
    """The budget to ask for when there is time for `target` simulations.

    Asking for `target` itself runs fewer (see `halving_spend`), and on a
    clock the shortfall is time handed back unused. So ask for the smallest
    budget that would run at least `target` and let the deadline end it --
    as long as that only trims the last visits of the last phase. Otherwise
    take the budget that runs the most without going over.

    The rounding loses less than one visit per contender per phase, which
    bounds how far to look.
    """
    m = max(1, min(considered, legal))
    if m == 1:
        return target
    phases = (m - 1).bit_length()
    under, under_spend = target, halving_spend(target, legal, considered)
    for sims in range(target, target + phases * m + 1):
        spend = halving_spend(sims, legal, considered)
        if spend >= target:
            last_phase_visits = max(sims // (phases * 2), 1)
            return sims if spend - target <= last_phase_visits else under
        if spend > under_spend:
            under, under_spend = sims, spend
    return under


# Set CHESSBOT_UCI_LOG to a path to record the conversation. Protocol bugs with a
# GUI are otherwise almost impossible to see: both sides look fine in isolation.
LOG = os.environ.get("CHESSBOT_UCI_LOG")


def log(direction: str, line: str) -> None:
    if not LOG:
        return
    with open(LOG, "a") as fh:
        fh.write(f"{time.time():.3f} {direction} {line}\n")


def out(line: str) -> None:
    log(">", line)
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


class Engine:
    def __init__(self, run: Path | None, blocks: int, channels: int, device: str,
                 lc0_net: Path | None = None):
        self.run, self.blocks, self.channels = run, blocks, channels
        self.device = device
        # An Lc0 network exported to ONNX, in place of ours: see `lc0_net`.
        self.lc0_net = lc0_net
        self.paths = {}
        if lc0_net is not None:
            self.paths[0] = lc0_net
        else:
            for p in sorted(run.glob("gen*.pt")):
                m = re.search(r"gen(\d+)\.pt$", p.name)
                if m:
                    self.paths[int(m.group(1))] = p
            if not self.paths:
                raise SystemExit(f"no gen*.pt checkpoints in {run}")

        self.generation = max(self.paths)
        self.sims = 128
        self.root_actions = 32
        self.root_noise = True
        # Leaves in one network call. 0 leaves it to `width()`, which knows what
        # a call costs on the path the network takes.
        self.leaves = 0
        self.per_move = 16
        self.c_visit: float | None = None  # None: the core's default
        self.c_scale: float | None = None
        # "puct": the 2017 rule throughout, with Lc0's constants unless set
        # here. "gumbel": sequential halving at the root, the improved policy
        # below it, which is what self-play uses. PUCT is the one that plays:
        # with the same net it beat the halving search by 263 Elo at 800 nodes
        # and 392 at 3200, and it keeps gaining where that one stops
        # (`bench/results/2026-12-28-gap-to-lc0`). See `mcts.rs`.
        self.search = "puct"
        self.cpuct: float | None = None
        self.fpu_reduction: float | None = None
        self.policy_temperature: float | None = None
        self.multipv = 1
        # How the network is called. "eager": plain PyTorch, float planes up,
        # every logit down. "graphs": `play_forward.PlayForward`, CUDA only.
        # "tensorrt": `play_forward.TrtForward`, CUDA with TensorRT installed.
        # "auto" takes graphs wherever they exist.
        self.inference = "auto"
        self.precision = "fp16"  # of the graphs; the eager call is always fp32
        # Walk the tree for the next network call while the card works on the
        # current one. Graphs and PUCT only; up to two calls' leaves are then
        # in flight, so it is a wider search at equal nodes.
        self.overlap = False
        # Stop a clock search once the most visited move cannot be overtaken in
        # the time left, and keep the rest of the time for later moves. The
        # value is a percentage: the visits still to come are taken as the
        # speed so far times the time left, divided by this over 100 (Lc0's
        # smart pruning, which divides by 1.33). 0 is off. PUCT only.
        self.early_stop = 0
        # The share of its allowance a clock move has been using, as a running
        # mean over the moves played with early stop on. A game clock's share
        # for the move is divided by it, so the time early stops leave is
        # spent on the moves that do not stop early instead of being left on
        # the clock at the end of the game (Lc0's time manager does the same).
        self.time_use = 1.0
        # `torch.compile` the network before the graphs are captured: a
        # cheaper call, for a few seconds of start-up per batch size.
        self.compile = False
        self.forwards: dict = {}
        # Evaluations kept by position from one search to the next, under
        # PUCT (`az_core::mcts::EvalCache`): this many positions, 0 for none.
        # About 200 bytes each, and they stay until the oldest are dropped.
        self.cache_size = 1_000_000
        self.evals = None  # (what the evaluations depend on, the cache)
        # Start a move's search from the tree the last one built under the
        # moves played since, instead of from nothing. The cache above saves
        # the next search the network calls for what the last one saw; every
        # node is still made and walked again, and where the card is fast
        # that walk is what the time goes to. PUCT only
        # (`Search::advance` in `mcts.rs`).
        self.keep_tree = False
        # Threads that gather a network call's leaves and take in its results
        # (`set_tree_threads` in `mcts.rs`), under PUCT. 1 is the walk that
        # runs one simulation after another. 2 and more hand the call's
        # visits down the tree level by level, on that many threads: the
        # same search whatever the number, and another one than at 1.
        self.tree_threads = 1
        # How many simulations of a network call may run into leaves that
        # are waiting before the call goes out as it is, in percent of its
        # leaves (`set_collisions` in `mcts.rs`). PUCT only.
        self.collisions = 25
        # The last move's search while the next may go on from it: what its
        # tree depends on (`tree_stamp`), where its line starts, the moves
        # from there to the position it searched, and the `ChessSearch`.
        self.tree = None
        # Tree nodes the search in hand started with. `report` leaves them
        # out of the speed.
        self.reused = 0
        # Commands that arrived mid-search and are not ours to act on now. They
        # must be replayed, not dropped: a GUI sends `stop`, `position` and `go`
        # back to back, and swallowing the last two desyncs it permanently.
        self.queued: list[str] = []
        # Search seed. Gumbel noise at the root is the engine's only source of
        # variety, so freezing the seed makes play deterministic -- and a match
        # with no opening book then becomes two games repeated N times, scoring
        # exactly 50% no matter which engine is better.
        self.rng = random.Random()
        self.searches_done = 0
        self.cache: dict[int, Net] = {}
        self.pos = cc.Position()
        # How `pos` came about: the position `position` set, where its line
        # starts ("startpos" or a FEN) and the moves from there. The position
        # is kept to tell whether `pos` is still that one: tools set `pos`
        # themselves, and the line then says nothing about it.
        self.line = (self.pos, "startpos", ())
        # Rolling estimate of simulations per second, for time controls. Starts
        # deliberately low: overestimating loses games on time, underestimating
        # only loses a little depth, and the average corrects upward within a
        # move or two.
        self.sps = 120.0
        # The slowest single network call lately, in seconds. A hard limit
        # (`movetime`) has to leave room for one of these after its last check.
        self.slow_batch = 0.01
        # Injectable so tests can run the clock logic on a clock of their own.
        self.now = time.perf_counter
        # What the last search did, for the log and for tests.
        self.last: dict = {}

    # --- network ------------------------------------------------------------

    def net(self) -> Net:
        if self.generation not in self.cache and self.lc0_net is not None:
            from .lc0_net import Lc0Net

            self.cache[self.generation] = Lc0Net(self.lc0_net, self.device)
        if self.generation not in self.cache:
            planes, h, w = cc.OBS_SHAPE
            n, _ = net_from_checkpoint(
                self.paths[self.generation], planes, (h, w), cc.POLICY_LEN, self.device
            )
            self.cache[self.generation] = n.eval()
        return self.cache[self.generation]

    def width(self) -> int:
        """Leaves in one network call: the `Leaves` option, or a default for
        the path the network takes.

        A wider call is cheaper per position and worse per node, since its
        leaves are chosen blind to each other's results. Where a call is fast
        the balance sits at a narrower one. At 5+0.05 on a 5090 the graphed
        call played best at 128 leaves of 32 to 256, and TensorRT, whose call
        costs half as much, at 64 or 128
        (`bench/results/2026-12-28-play-on-cuda`). Everywhere else the call
        is slow and 32 is what has been played.
        """
        if self.leaves:
            return self.leaves
        if self.search != "puct" or self.forward_kind() is None:
            return 32
        return 64 if self.forward_kind() == "tensorrt" else 128

    def forward_kind(self) -> str | None:
        """ "graphs" or "tensorrt" where the network is called through
        `play_forward`, None where it is called eagerly: off CUDA and on
        request. An Lc0 net takes the same paths as ours.
        """
        if self.inference == "eager" or not self.device.startswith("cuda"):
            return None
        return "tensorrt" if self.inference == "tensorrt" else "graphs"

    def module(self) -> torch.nn.Module:
        """The network as `play_forward` takes it: our planes in, our policy
        logits and win/draw/loss logits out. Ours as it is; an Lc0 one with
        its translation on the device (`lc0_net.Lc0Module`)."""
        if self.lc0_net is None:
            return self.net()
        from .lc0_net import Lc0Module

        return Lc0Module(self.lc0_net).to(self.device).eval()

    def eval_cache(self):
        """The cache the next search reads and fills, or None without one.

        Its entries are one net's answers by one numeric path, so it starts
        empty when any of that changes. A new game keeps it: the answers do
        not depend on the game.
        """
        if self.search != "puct" or self.cache_size <= 0:
            return None
        stamp = (self.generation, self.device, self.forward_kind(), self.precision,
                 self.cache_size)
        if self.evals is None or self.evals[0] != stamp:
            self.evals = (stamp, cc.EvalCache(self.cache_size))
        return self.evals[1]

    def tree_stamp(self, cache) -> tuple:
        """What a kept tree depends on besides its moves: the net and the
        numeric path its values came by, the constants its visits were
        steered by, the width its `ChessSearch` hands leaves out at, and the
        cache it reads and fills. A search goes on from a tree only where all
        of it still holds.
        """
        return (self.search, self.generation, self.lc0_net, self.device, self.forward_kind(),
                self.precision, self.width(), self.cpuct, self.fpu_reduction,
                self.policy_temperature, cache, self.tree_threads, self.collisions)

    def continued(self, sims: int, cache):
        """The last move's search with its tree advanced to the current
        position, and the simulations it kept there; `(None, 0)` where this
        search starts from nothing.

        The position has to be the one that search had plus the moves played
        since: usually our move and the reply, but any number will do, none
        included, as long as the last search looked at them. A line that
        starts elsewhere, takes a move back or leaves the tree gets a new
        search, as does anything `tree_stamp` covers having changed.
        """
        pos, start, moves = self.line
        if self.tree is None or pos is not self.pos:
            return None, 0
        stamp, start_then, moves_then, search = self.tree
        if (stamp != self.tree_stamp(cache) or start != start_then
                or moves[:len(moves_then)] != moves_then):
            return None, 0
        kept = search.advance(list(moves[len(moves_then):]), sims)
        return (None, 0) if kept is None else (search, kept)

    def forward(self):
        """The graphed network call for this net and call width, or None where
        the eager call is used: off CUDA and on request.

        Graphs are captured for every batch size up to the widest call the
        search may make, so asking for wider calls later captures them again.
        """
        kind = self.forward_kind()
        if kind is None:
            return None
        cap = padded_size(self.width())
        key = (self.generation, kind, self.precision, self.compile)
        fwd = self.forwards.get(key)
        if fwd is None or fwd.cap < cap:
            from .play_forward import TRT_SIZES, PlayForward, TrtForward

            if kind == "tensorrt":
                sizes = [b for b in TRT_SIZES if b < cap] + [cap]
                fwd = TrtForward(self.module(), self.device, sizes)
            else:
                sizes = [b for b in BATCH_SIZES if b < cap] + [cap]
                fwd = PlayForward(self.module(), self.device, sizes, precision=self.precision,
                                  compile_=self.compile)
            self.forwards[key] = fwd
        return fwd

    # --- protocol -----------------------------------------------------------

    def handle(self, line: str) -> bool:
        """Returns False when the GUI asks the engine to quit."""
        log("<", line)
        parts = line.split()
        if not parts:
            return True
        cmd, args = parts[0], parts[1:]

        if cmd == "uci":
            out(f"id name {ENGINE_NAME} gen{self.generation:03d}")
            out(f"id author {ENGINE_AUTHOR}")
            lo, hi = min(self.paths), max(self.paths)
            out(f"option name Generation type spin default {self.generation} min {lo} max {hi}")
            out(f"option name Sims type spin default {self.sims} min 1 max 100000")
            out(f"option name RootActions type spin default {self.root_actions} min 2 max 256")
            out(f"option name RootNoise type check default {str(self.root_noise).lower()}")
            out(f"option name Leaves type spin default {self.leaves} min 0 max 1024")
            out(f"option name LeavesPerMove type spin default {self.per_move} min 1 max 256")
            out("option name CVisit type string default 50")
            out("option name CScale type string default 0.1")
            out(f"option name Search type combo default {self.search} var gumbel var puct")
            out("option name CPuct type string default 1.745")
            out("option name FpuReduction type string default 0.33")
            out("option name PolicyTemperature type string default 1.359")
            out("option name Device type string default " + self.device)
            out(f"option name Inference type combo default {self.inference} "
                "var auto var eager var graphs var tensorrt")
            out(f"option name Precision type combo default {self.precision} "
                "var fp32 var fp16 var bf16")
            out(f"option name Overlap type check default {str(self.overlap).lower()}")
            out(f"option name EarlyStop type spin default {self.early_stop} min 0 max 1000")
            out(f"option name Compile type check default {str(self.compile).lower()}")
            out(f"option name NNCacheSize type spin default {self.cache_size} "
                "min 0 max 100000000")
            out(f"option name KeepTree type check default {str(self.keep_tree).lower()}")
            out(f"option name TreeThreads type spin default {self.tree_threads} min 1 max 16")
            out(f"option name Collisions type spin default {self.collisions} min 1 max 100")
            out(f"option name MultiPV type spin default {self.multipv} min 1 max 256")
            out("option name UCI_ShowWDL type check default true")
            out("uciok")
        elif cmd == "isready":
            fresh = self.generation not in self.cache
            self.net()  # pay the load cost here, where the GUI expects to wait
            self.forward()  # and the graphs, if an option changed what they must cover
            if fresh:
                self.warm_up()
            out("readyok")
        elif cmd == "setoption":
            self.set_option(args)
        elif cmd == "ucinewgame":
            self.pos = cc.Position()
            self.line = (self.pos, "startpos", ())
            self.tree = None
        elif cmd == "position":
            self.set_position(args)
        elif cmd == "go":
            self.go(args)
        elif cmd == "quit":
            return False
        # "stop" outside a search and "ponderhit" are accepted and ignored.
        # Clock and infinite searches read `stop` themselves, between network
        # calls; a fixed-node search runs to its end.
        return True

    def set_option(self, args: list[str]) -> None:
        # Most options change what a kept tree depends on. None outlives one.
        self.tree = None
        if "name" not in args:
            return
        text = " ".join(args)
        m = re.match(r"name\s+(.+?)\s+value\s+(.+)", text)
        if not m:
            return
        name, value = m.group(1).strip(), m.group(2).strip()
        if name == "Generation" and int(value) in self.paths:
            self.generation = int(value)
        elif name == "Sims":
            self.sims = max(1, int(value))
        elif name == "RootActions":
            self.root_actions = max(2, int(value))
        elif name == "RootNoise":
            self.root_noise = value.lower() in ("true", "1", "on", "yes")
        elif name == "Leaves":
            self.leaves = max(0, int(value))
        elif name == "LeavesPerMove":
            self.per_move = max(1, int(value))
        elif name == "CVisit":
            self.c_visit = float(value)
        elif name == "CScale":
            self.c_scale = float(value)
        elif name == "Search" and value.lower() in ("gumbel", "puct"):
            self.search = value.lower()
        elif name == "CPuct":
            self.cpuct = float(value)
        elif name == "FpuReduction":
            self.fpu_reduction = float(value)
        elif name == "PolicyTemperature":
            self.policy_temperature = float(value)
        elif name == "Device":
            self.device, self.cache, self.forwards = value, {}, {}
        elif name == "Inference" and value.lower() in ("auto", "eager", "graphs", "tensorrt"):
            self.inference = value.lower()
        elif name == "Precision" and value.lower() in ("fp32", "fp16", "bf16"):
            self.precision = value.lower()
        elif name == "Overlap":
            self.overlap = value.lower() in ("true", "1", "on", "yes")
        elif name == "EarlyStop":
            self.early_stop = max(0, int(value))
            self.time_use = 1.0
        elif name == "Compile":
            self.compile = value.lower() in ("true", "1", "on", "yes")
        elif name == "NNCacheSize":
            self.cache_size = max(0, int(value))
        elif name == "KeepTree":
            self.keep_tree = value.lower() in ("true", "1", "on", "yes")
        elif name == "TreeThreads":
            self.tree_threads = min(16, max(1, int(value)))
        elif name == "Collisions":
            self.collisions = min(100, max(1, int(value)))
        elif name == "MultiPV":
            self.multipv = max(1, int(value))
        # UCI_ShowWDL is accepted; WDL is always reported, since it is what the
        # network natively produces and centipawns are the derived quantity.

    def set_position(self, args: list[str]) -> None:
        if not args:
            return
        if args[0] == "startpos":
            self.pos = cc.Position()
            start, rest = "startpos", args[1:]
        elif args[0] == "fen":
            start = " ".join(args[1:7])
            self.pos = cc.Position.from_fen(start)
            rest = args[7:]
        else:
            return
        moves = rest[1:] if rest and rest[0] == "moves" else []
        for mv in moves:
            self.pos = self.pos.after(mv)
        self.line = (self.pos, start, tuple(moves))

    # --- search -------------------------------------------------------------

    def warm_up(self) -> None:
        """Measure the search speed once the network is loaded.

        The first clock move is sized from this instead of from a guess, and
        the one-off costs of the first network calls are paid here, where the
        GUI expects to wait, rather than on the clock.
        """
        pos, self.pos = self.pos, cc.Position()
        try:
            planes, h, w = cc.OBS_SHAPE
            if self.forward() is None:  # the graphs were warmed as they were captured
                for b in BATCH_SIZES:
                    if b <= padded_size(self.width()):
                        self.evaluate(np.zeros((b, planes, h, w), np.float32))
            self.run_search(16)
            # With several leaves per call the speed depends on the mix of
            # halving phases, so time a search long enough to have every phase
            # at its usual width.
            _, _, elapsed, done, _ = self.run_search(48 if self.width() == 1 else 320)
            if self.per_move > 1 and done:
                # Several leaves per root move fill their calls better the
                # larger the tree, so time a search the size of a real move.
                _, _, elapsed, done, _ = self.run_search(max(320, int(0.3 * done / elapsed)))
        finally:
            self.pos = pos
        if done:
            self.sps = done / elapsed
        self.slow_batch = self.last["worst"]

    def go_timed(self, deadline: float, seconds: float, legal: int) -> None:
        """One search for the whole move, cut off at the deadline.

        The search is sized to run the measured speed times the time allowed,
        so the halving schedule is laid out for the search that will actually
        run.
        The clock is checked before every network call: if the speed estimate
        was optimistic the search stops where it is and plays its best move so
        far, and if it was pessimistic the move comes back early.

        This replaces deepening in rounds of 24, 48, 96, ... simulations, each
        a fresh search. That was safe on the clock but the move came from the
        last round alone: between a quarter and a half of the simulations the
        time paid for.
        """
        target = max(1, min(int(self.sps * seconds), MAX_TIMED_SIMS))
        if self.search == "puct":
            # No schedule to lay out: search until the deadline says stop.
            sims = MAX_TIMED_SIMS
        else:
            sims = budget_for(target, legal, self.root_actions)
        best, detail, elapsed, done, nodes = self.run_search(sims, deadline, keep=True)
        self.report(detail, elapsed, done, nodes, best)
        use = ""
        if self.early_stop and seconds > 0:
            share = min(1.0, elapsed / seconds)
            self.time_use = max(TIME_USE_FLOOR,
                                self.time_use + TIME_USE_RATE * (share - self.time_use))
            use = f" use {self.time_use:.2f}"
        log("#", f"clock allowed {seconds:.3f} used {elapsed:.3f} sims {done}/{sims} "
                 f"sps {self.sps:.0f} cut {self.last['cut']} kept {self.last['kept']}{use}")
        out(f"bestmove {best}")
        if self.last["quit"]:
            raise SystemExit(0)

    def budget(self, args: list[str]) -> int:
        """Simulations to spend, from whatever the GUI asked for."""
        opts = {}
        for i, a in enumerate(args):
            if a in ("wtime", "btime", "winc", "binc", "movetime", "nodes", "depth", "movestogo"):
                if i + 1 < len(args):
                    opts[a] = int(args[i + 1])

        if "nodes" in opts:
            return max(1, opts["nodes"])
        return -1  # no node limit; the caller works out the clock

    def seconds_available(self, args: list[str]) -> float | None:
        """How long this move may take, or None if the GUI gave no clock.

        `movetime` is a hard limit, so it keeps back room for one slow network
        call after the last check of the clock. A game clock is a budget: the
        move gets an even share of what is left plus the increment, never more
        than `CLOCK_SHARE` of the clock, and a late move costs a little of the
        rest rather than the game. With early stop on, the even share is
        divided by the share of it the moves so far have used.
        """
        opts = {}
        for i, a in enumerate(args):
            if a in ("wtime", "btime", "winc", "binc", "movetime", "movestogo"):
                if i + 1 < len(args):
                    opts[a] = int(args[i + 1])

        if "movetime" in opts:
            seconds = opts["movetime"] / 1000.0 - 2 * self.slow_batch
        else:
            ours = opts.get("wtime" if self.pos.turn == "white" else "btime")
            if ours is None:
                return None
            inc = opts.get("winc" if self.pos.turn == "white" else "binc", 0)
            moves_left = max(10, opts.get("movestogo", 30))
            share = (ours / moves_left + inc) / self.time_use
            seconds = min(share, CLOCK_SHARE * ours) / 1000.0
        return max(0.0, seconds - MOVE_OVERHEAD)

    def pending_input(self) -> list[str]:
        """Whatever the GUI has said since we last looked, without blocking."""
        lines = []
        while select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                break
            lines.append(line.strip())
        return lines

    def poll(self) -> tuple[bool, bool]:
        """Act on what the GUI said mid-search. Returns `(stop, quit)`.

        Anything other than `stop`, `quit` and `isready` -- `position`, `go`,
        `setoption` -- belongs to the next turn. It is kept, and the search
        stops so that it gets one.
        """
        stop = quitting = False
        for line in self.pending_input():
            if line == "stop":
                stop = True
            elif line == "quit":
                stop = quitting = True
            elif line == "isready":
                out("readyok")
            elif line:
                self.queued.append(line)
                stop = True
        return stop, quitting

    def go_infinite(self) -> None:
        """Analyse until told to stop, reporting as we go.

        This is the mode analysis GUIs actually use -- Nibbler and En Croissant
        send `go infinite` and expect a live stream of `info` until `stop`. A
        single burst followed by `bestmove` looks to them like an engine that
        gave up immediately.

        Deepening by doubling the simulation budget gives a stream of
        progressively better answers while staying interruptible between rounds.
        """
        best = None
        sims = 64
        total_nodes = 0
        total_time = 0.0
        quitting = False

        while True:
            best, detail, elapsed, done, nodes = self.run_search(sims)
            # `nodes` in UCI means total nodes searched, and a GUI enforcing its
            # own node limit counts them. Reporting per-move visits here left
            # Nibbler's counter crawling and its limit never triggering.
            total_nodes += nodes
            total_time += elapsed
            self.report(detail, total_time, done, total_nodes, best)

            stop, quitting = self.poll()
            if stop:
                break
            # Cap the round size: each round is a fresh search, so a huge one
            # buys little and makes `stop` wait for it. 1024 keeps the worst-case
            # response under about five seconds.
            sims = min(sims * 2, 1024)

        out(f"bestmove {best}")
        if quitting:
            raise SystemExit(0)

    def evaluate(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Policy logits and values for a batch of observations.

        The batch is padded with empty boards up to one of `BATCH_SIZES`; the
        network is in eval mode, so the extra rows do not touch the real ones.
        """
        n = len(obs)
        if (size := padded_size(n)) != n:
            obs = np.concatenate([obs, np.zeros((size - n, *obs.shape[1:]), obs.dtype)])
        if self.lc0_net is not None:
            logits, values = self.net()(obs)
            return np.ascontiguousarray(logits[:n]), np.ascontiguousarray(values[:n])
        with torch.no_grad():
            logits, wdl = self.net()(torch.from_numpy(obs).to(self.device))
            p = torch.softmax(wdl.float(), dim=-1)
            values = (p[:, 0] - p[:, 2]).cpu().numpy()
        return (
            np.ascontiguousarray(logits.float().cpu().numpy()[:n]),
            np.ascontiguousarray(values.astype(np.float32)[:n]),
        )

    def run_search(self, sims: int, deadline: float | None = None, keep: bool = False):
        """Search the current position for `sims` simulations.

        With a `deadline` (on `self.now`'s clock) the search also stops when
        the next network call would run past it, or when the GUI says `stop`,
        and reports its progress every `INFO_EVERY` seconds. The root is always
        evaluated first: without it there is no move to return.

        `keep` marks the search for a move of a game. With `KeepTree` it goes
        on from the last such search's tree where it can (`continued`) and
        leaves its own for the next. The simulations kept count as done, as a
        node limit counts them in Lc0: 300 kept and `sims` of 800 is 500 more,
        and `done` comes back as 800. Any other search starts from nothing
        and leaves nothing.
        """
        started = self.now()
        self.searches_done += 1
        cache = self.eval_cache()
        hits = cache.stats()[1] if cache is not None else 0
        keep = keep and self.keep_tree and self.search == "puct"
        search, kept = self.continued(sims, cache) if keep else (None, 0)
        # The last tree is in hand, advanced, or of no use to this search:
        # let go of it before a new one is built.
        self.tree = None
        self.reused = int(search.nodes()[0]) if search is not None else 0
        if search is None:
            search = cc.ChessSearch(
                [self.pos],
                sims=sims,
                max_considered=self.root_actions,
                seed=self.rng.getrandbits(63),
                root_noise=self.root_noise,
                leaves=self.width(),
                per_move=self.per_move,
                c_visit=self.c_visit,
                c_scale=self.c_scale,
                puct=self.search == "puct",
                cpuct=self.cpuct,
                fpu_reduction=self.fpu_reduction,
                policy_temperature=self.policy_temperature,
                cache=cache,
                tree_threads=self.tree_threads,
                collisions=self.collisions,
            )
        fwd = self.forward()
        # With `overlap`, `flying` is the call on the card while the tree is
        # walked for the next one. The core allows that under PUCT with
        # several leaves a call.
        overlap = (fwd is not None and self.overlap and self.search == "puct"
                   and self.width() > 1)
        flying = None
        batches, worst, cut, quitting = 0, 0.0, None, False
        rows, in_net = 0, 0.0
        rested = False  # the cache has given the root without a call
        last_info = started
        while True:
            if deadline is not None and (batches or rested):
                t = self.now()
                # The next call is taken to cost what the calls so far did on
                # average. Before the first one, in cached ground, nothing.
                ahead = (t - started) / batches if batches else 0.0
                if t + ahead > deadline:
                    cut = "clock"
                    break
                stop, quitting = self.poll()
                if stop:
                    cut = "stop"
                    break
                if (self.early_stop and self.search == "puct" and batches
                        and batches % EARLY_STOP_EVERY == 0 and t > started):
                    # The speed is that of the simulations run, not kept.
                    run = int(search.simulations()[0]) - kept
                    to_come = (deadline - t) * run / (t - started) * 100.0 / self.early_stop
                    if settled([v for _, v in search.root_visits()[0]], to_come):
                        cut = "settled"
                        break
                if t - last_info >= INFO_EVERY:
                    last_info = t
                    if detail := search.root_detail():
                        self.report(detail, t - started, int(search.simulations()[0]),
                                    int(search.nodes()[0]), None)
            batch = search.next_batch() if fwd is None else search.next_batch_packed()
            t0 = self.now()
            if overlap:
                # Send this batch off, then take in the one before it. No
                # batch means nothing can start until a result is in, or, with
                # nothing on the card either, that the search is done.
                ticket = None if batch is None else fwd.launch(*batch)
                if flying is None:
                    if ticket is None:
                        if search.resting():
                            rested = True  # all of it was in the cache: ask again
                            continue
                        break
                    flying = ticket
                    in_net += self.now() - t0
                    continue
                result = fwd.collect(flying)
                flying = ticket
            elif batch is None:
                if search.resting():
                    rested = True  # all of it was in the cache: ask again
                    continue
                break
            else:
                result = self.evaluate(batch) if fwd is None else fwd(*batch)
            t1 = self.now()
            if fwd is None:
                search.submit(*result)
            else:
                search.submit_packed(*result)
            batches += 1
            rows += len(result[1])
            in_net += t1 - t0
            worst = max(worst, self.now() - t0)
        if flying is not None:
            # Cut by the clock or by `stop` with a call on the card. Its
            # results are paid for, and the wait is the one the cut left
            # room for.
            t0 = self.now()
            result = fwd.collect(flying)
            search.submit_packed(*result)
            batches += 1
            rows += len(result[1])
            in_net += self.now() - t0
            worst = max(worst, self.now() - t0)
        elapsed = max(1e-6, self.now() - started)
        done = int(search.simulations()[0])
        # A handful of simulations is mostly the root call, not a speed. The
        # ones kept from the last search took none of this one's time.
        if done - kept >= 8:
            self.sps = 0.5 * self.sps + 0.5 * ((done - kept) / elapsed)
        # Remember a slow call for a while, then let it fade.
        self.slow_batch = max(worst, 0.8 * self.slow_batch)
        self.last = dict(budget=sims, done=done, batches=batches, elapsed=elapsed,
                         worst=worst, cut=cut, quit=quitting, rows=rows, net=in_net,
                         cached=cache.stats()[1] - hits if cache is not None else 0,
                         kept=kept)
        if keep and self.line[0] is self.pos:
            self.tree = (self.tree_stamp(cache), *self.line[1:], search)
        return (
            search.moves()[0],
            search.root_detail(),
            elapsed,
            done,
            int(search.nodes()[0]),
        )

    def report(self, detail, elapsed, done, nodes, best) -> None:
        """Emit one round of analysis.

        `nodes` is the cumulative total, which is what UCI means by the word and
        what a GUI counts against its own limits. Per-move counts belong in the
        `info string` lines instead. Nodes of a kept tree are in the total and
        not in the speed, as Lc0 reports them.
        """
        ms, nps = int(elapsed * 1000), int((nodes - self.reused) / max(elapsed, 1e-6))
        # The move being played goes first. `detail` is ranked over every root
        # move, but the search plays the best of the moves that survived the
        # halving, and a move dropped early can keep a higher score than the
        # survivor: the first line then named a move the engine did not play.
        if best is not None:
            detail = sorted(detail, key=lambda row: row[0] != best)

        for rank, (uci, prob, prior, visits, q, proven) in enumerate(detail[: self.multipv], 1):
            v = q if q is not None else 0.0
            # `pv` must be last: UCI defines both `pv` and `string` as
            # "everything after this token", so putting `string` first swallows
            # the principal variation.
            out(
                f"info multipv {rank} depth 1 seldepth 1 nodes {nodes} "
                f"time {ms} nps {nps} score {score_of(proven, v)} "
                f"{wdl_of(v)} pv {uci}"
            )

        # Per-move detail in Lc0's `info string` shape, which analysis GUIs parse
        # to show the policy prior and visit share beside each move. `P` is the
        # network's raw prior, deliberately: the gap between it and where the
        # visits went is exactly how much the search disagreed with the network,
        # and that gap is the most interesting thing on the screen.
        for uci, prob, prior, visits, q, proven in detail:
            v = q if q is not None else 0.0
            draw = max(0.0, 1.0 - abs(v))
            out(
                f"info string {uci} N: {visits} (P: {prior * 100:.2f}%) "
                f"(Q: {v:.5f}) (D: {draw:.3f}) (V: {v:.4f})"
            )
        out(f"info string node N: {nodes}")

        if not detail:
            out(f"info depth 1 nodes {nodes} time {ms} nps {nps} pv {best}")

    def go(self, args: list[str]) -> None:
        received = self.now()
        moves, outcome = self.pos.expand()
        if outcome is not None or not moves:
            out("bestmove 0000")
            return

        if "infinite" in args or "ponder" in args:
            self.go_infinite()
            return

        sims = self.budget(args)
        if sims > 0:
            best, detail, elapsed, done, nodes = self.run_search(sims, keep=True)
            self.report(detail, elapsed, done, nodes, best)
            out(f"bestmove {best}")
            return

        seconds = self.seconds_available(args)
        if seconds is None:
            best, detail, elapsed, done, nodes = self.run_search(self.sims, keep=True)
            self.report(detail, elapsed, done, nodes, best)
            out(f"bestmove {best}")
        else:
            self.go_timed(received + seconds, seconds, len(moves))


def commands(engine: "Engine"):
    """Commands to act on: anything deferred from a search first, then stdin."""
    while True:
        while engine.queued:
            yield engine.queued.pop(0)
        line = sys.stdin.readline()
        if not line:
            return
        yield line.strip()


# A UCI engine evaluates one position at a time, so torch's intra-op pool buys
# nothing and costs a great deal when several engines share a box. Torch sizes
# that pool from the visible core count, not the cgroup limit: on a rented
# 12-core slice advertising 64 cores, 18 engine processes opened 1,083 threads
# and the search fell to 102 nps under a load average of 44. One thread each.
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def default_device() -> str:
    """The best device present.

    CUDA has to be tested first: the laptop-shaped version of this checked only
    MPS and so fell through to CPU on a three-GPU box, silently, with nothing in
    the UCI handshake to say so beyond `option name Device ... default cpu`.
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description="UCI engine over the trained network.")
    ap.add_argument("--run", type=Path, default=None,
                    help="run directory; defaults to the most recently trained one")
    ap.add_argument("--blocks", type=int, default=6)
    ap.add_argument("--channels", type=int, default=96)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--lc0-net", type=Path, default=None,
                    help="search with an Lc0 network (ONNX from `lc0 leela2onnx`) instead of ours")
    args = ap.parse_args()

    if args.lc0_net is not None:
        run = None
    else:
        from .serve import newest_run

        run = args.run or newest_run(Path(__file__).resolve().parents[2] / "runs")
    engine = Engine(run, args.blocks, args.channels, args.device, args.lc0_net)

    for line in commands(engine):
        if not engine.handle(line):
            break


if __name__ == "__main__":
    main()
