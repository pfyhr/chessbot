"""An Lc0 network behind our search's evaluation call.

A measuring instrument, not a way to play. With Lc0's own network in our
search, a match against Lc0 at equal nodes compares the two searches and
nothing else; with ours in ours, the same match compares search and network
together. The difference between the two says which one to work on. At a
clock the same match compares the two engines whole: search, and how fast
each gets positions through the network.

    lc0 leela2onnx --input=NET.pb.gz --output=NET.onnx
    chess-uci --lc0-net NET.onnx

Handled: the classic 112-plane input (Lc0's input format 1), the 1858-move
policy and either value head (scalar or win/draw/loss). That covers the
test10- to T40-era networks and the small ones distilled from them. The later
input formats transpose and flip the board to a canonical form and are not
handled; a network of that kind loads, and then plays nonsense.

What is translated, per position:

- **Planes.** Both engines show the board from the mover's side and both keep
  eight positions of history, so the piece planes copy across. Lc0 has one
  repetition plane per history step where we have two for the current
  position only; ours "seen before" becomes Lc0's for step 0 and the older
  steps stay empty. Castling rights change order, the halfmove clock goes from
  our hundredths back to a count, and Lc0's plane of ones is added.
- **Missing history.** In a game started from a FEN, Lc0 fills the steps
  before the first position with copies of it; in a game from the start
  position it leaves them empty (its `fen_only` history fill). We do the same,
  except for Lc0's en-passant correction to those copies.
- **Policy.** Lc0's table is indexed in the mover's frame like ours, so it is
  a fixed table plus the same two decisions as in `lc0_data`: castling is
  king-takes-rook when our king is on e1, and a plain move to the eighth rank
  is the knight promotion when the mover is a pawn.

The translation is checked against Lc0 itself by `bench/lc0_net_check.py`:
priors and root values for the same positions agree to the digits Lc0 prints.

The network runs in torch, on whatever device the engine uses, through a
small interpreter for the dozen ONNX operations Lc0's exporter writes for
these networks. Reading the file needs the `onnx` package.

Two forms of the same thing. `Lc0Net` translates in NumPy around the network
and is what the eager call uses. `Lc0Module` is a torch module with our
network's interface and the translation inside it, which the graphed call on
CUDA captures like our own network (`play_forward`). For TensorRT the module
comes apart again: `Lc0Core` is the network alone, and the module's `planes`
and `finish` are the translation either side of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import chessbot_core as core

from .lc0_data import lc0_moves

HISTORY = 8
OUR_STEP = 14  # 6 own + 6 opponent pieces + 2 repetition planes
LC0_STEP = 13  # 6 own + 6 opponent pieces + 1 repetition plane
LC0_PLANES = HISTORY * LC0_STEP + 8  # and eight planes about the game
KING = 5  # pawn, knight, bishop, rook, queen, king in both encodings
META = HISTORY * OUR_STEP  # our planes: black, move number, 4 castling, halfmove clock
# Policy value for entries Lc0 has no move for. The search reads legal moves
# only, and every legal move has an Lc0 entry, so this is never read.
FLOOR = -1e4
# The start position's piece planes, the same from either side.
START = np.asarray(core.Position().encode())[:12].copy()


def to_lc0_planes(obs: np.ndarray, fill: bool = True) -> np.ndarray:
    """Our observations `(N, 119, 8, 8)` as Lc0's classic `(N, 112, 8, 8)`."""
    n = len(obs)
    ours = obs[:, :META].reshape(n, HISTORY, OUR_STEP, 8, 8)
    hist = np.zeros((n, HISTORY, LC0_STEP, 8, 8), np.float32)
    hist[:, :, :12] = ours[:, :, :12]
    hist[:, :, 12] = ours[:, :, 12]  # "seen before"; ours is set for step 0 only

    if fill:
        # A step with no king of ours on it is a step before the game began.
        present = hist[:, :, KING].reshape(n, HISTORY, 64).any(axis=2)
        last = present.sum(axis=1) - 1
        short = np.flatnonzero((last >= 0) & (last < HISTORY - 1))
        if len(short):
            first = hist[short, last[short], :12]
            from_fen = (first != START).reshape(len(short), -1).any(axis=1)
            short, first, oldest = short[from_fen], first[from_fen], last[short][from_fen]
            for step in range(1, HISTORY):
                rows = oldest < step
                hist[short[rows], step, :12] = first[rows]

    meta = np.zeros((n, 8, 8, 8), np.float32)
    meta[:, 0] = obs[:, META + 3]  # we can castle queenside
    meta[:, 1] = obs[:, META + 2]  # we can castle kingside
    meta[:, 2] = obs[:, META + 5]  # they can castle queenside
    meta[:, 3] = obs[:, META + 4]  # they can castle kingside
    meta[:, 4] = obs[:, META]  # black to move
    meta[:, 5] = np.rint(obs[:, META + 6] * 100.0)  # halfmove clock, as a count
    meta[:, 7] = 1.0  # plane 6 is Lc0's old move count, now zeros
    return np.concatenate([hist.reshape(n, HISTORY * LC0_STEP, 8, 8), meta], axis=1)


class PolicyMap:
    """Lc0's 1858 policy values placed at our policy indices."""

    def __init__(self):
        moves = lc0_moves()
        at = {u: j for j, u in enumerate(moves)}
        ours = core.relative_move_index

        plain = [j for j, u in enumerate(moves) if not u.endswith("q")]
        self.plain_lc0 = np.array(plain)
        self.plain_ours = np.array([ours(moves[j]) for j in plain])
        assert len(set(self.plain_ours.tolist())) == len(plain)

        # A queen promotion shares our index with the plain move, and the plain
        # Lc0 entry is the knight promotion: (file, lc0 plain, lc0 queen, our
        # queen, our knight) for each of the 22 ways onto the eighth rank.
        self.promotions = []
        for j, u in enumerate(moves):
            if u.endswith("q"):
                assert ours(u) == ours(u[:4])
                self.promotions.append(
                    ("abcdefgh".index(u[0]), at[u[:4]], j, ours(u), ours(u[:4] + "n"))
                )
        self.castles = [(at["e1h1"], ours("e1g1")), (at["e1a1"], ours("e1c1"))]

    def to_ours(self, policy: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """`policy` is `(N, 1858)`; `obs` the observations it was computed from."""
        out = np.full((len(policy), core.POLICY_LEN), FLOOR, np.float32)
        out[:, self.plain_ours] = policy[:, self.plain_lc0]

        pawns = obs[:, 0, 6] > 0.5  # our pawns on the seventh rank, by file
        if pawns.any():
            for file, lc0_plain, lc0_queen, our_queen, our_knight in self.promotions:
                rows = pawns[:, file]
                out[rows, our_queen] = policy[rows, lc0_queen]
                out[rows, our_knight] = policy[rows, lc0_plain]

        king = obs[:, KING, 0, 4] > 0.5  # our king on e1
        for lc0_castle, our_castle in self.castles:
            out[king, our_castle] = policy[king, lc0_castle]
        return out


class OnnxGraph(torch.nn.Module):
    """An ONNX file run by torch: only the operations Lc0's exporter uses."""

    def __init__(self, path: Path):
        super().__init__()
        import onnx
        from onnx import numpy_helper

        graph = onnx.load(str(path)).graph
        self.names = {}  # ONNX tensor name -> buffer name
        self.shapes = {}  # constants used as a Reshape target stay as lists
        for i, init in enumerate(graph.initializer):
            value = numpy_helper.to_array(init)
            if value.dtype.kind in "iu":
                self.shapes[init.name] = [int(v) for v in value]
            else:
                self.register_buffer(f"c{i}", torch.from_numpy(value.astype(np.float32)))
                self.names[init.name] = f"c{i}"
        constants = set(self.names) | set(self.shapes)
        self.inputs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
                       for i in graph.input if i.name not in constants]
        self.outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
                        for o in graph.output]
        self.nodes = []
        for node in graph.node:
            if not hasattr(self, "_" + node.op_type.lower()):
                raise NotImplementedError(f"{path}: ONNX operation {node.op_type}")
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == "Split":
                attrs["pieces"] = len(node.output)  # equal parts, one per output
            if node.op_type == "Gather":  # the indices are a constant: keep them as a tensor
                table = self.shapes.pop(node.input[1])
                self.register_buffer(f"g{len(self.nodes)}", torch.tensor(table, dtype=torch.long))
                self.names[node.input[1]] = f"g{len(self.nodes)}"
            self.nodes.append((node.op_type.lower(), list(node.input), list(node.output), attrs))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        env = {name: getattr(self, buf) for name, buf in self.names.items()}
        env[self.inputs[0][0]] = x
        for op, ins, outs, attrs in self.nodes:
            args = [self.shapes[i] if i in self.shapes else env[i] for i in ins]
            result = getattr(self, "_" + op)(*args, **attrs)
            if len(outs) == 1:
                env[outs[0]] = result
            else:
                env.update(zip(outs, result))
        return {name: env[name] for name, _ in self.outputs}

    @staticmethod
    def _conv(x, w, b=None, pads=(0, 0, 0, 0), **_):
        return F.conv2d(x, w, b, padding=(pads[0], pads[1]))

    @staticmethod
    def _matmul(a, b):
        return a @ b

    @staticmethod
    def _add(a, b):
        return a + b

    @staticmethod
    def _mul(a, b):
        return a * b

    @staticmethod
    def _relu(x):
        return torch.relu(x)

    @staticmethod
    def _sigmoid(x):
        return torch.sigmoid(x)

    @staticmethod
    def _tanh(x):
        return torch.tanh(x)

    @staticmethod
    def _softmax(x, axis=-1):
        return torch.softmax(x, dim=axis)

    @staticmethod
    def _reshape(x, shape):
        # ONNX: 0 keeps the input's size on that axis.
        return x.reshape([x.shape[i] if s == 0 else s for i, s in enumerate(shape)])

    @staticmethod
    def _reducemean(x, axes, keepdims=1):
        return x.mean(dim=list(axes), keepdim=bool(keepdims))

    @staticmethod
    def _split(x, axis=0, pieces=2, **_):
        return torch.chunk(x, pieces, dim=axis)

    @staticmethod
    def _gather(x, index, axis=0):
        return x.index_select(axis, index)


def heads(graph: OnnxGraph, path: Path) -> tuple[str, str | None, str]:
    """The names of the policy output, the win/draw/loss output if there is
    one, and the output the value is read from."""
    if graph.inputs[0][1][1] != 112:
        raise ValueError(f"{path}: not a 112-plane Lc0 network")
    names = [name for name, _ in graph.outputs]
    policy = next(n for n in names if n.endswith("policy"))
    if dict(graph.outputs)[policy][1] != 1858:
        raise ValueError(f"{path}: not an 1858-move policy")
    wdl = next((n for n in names if n.endswith("wdl")), None)
    return policy, wdl, wdl or next(n for n in names if n.endswith("value"))


class Lc0Module(torch.nn.Module):
    """An Lc0 network with our network's interface, the translation included.

    Our planes in; policy logits at our indices and win/draw/loss logits out.
    It computes what `Lc0Net` computes, as tensor operations of fixed shape
    with no branch on the data, so it runs where our own network runs:
    `play_forward.PlayForward` captures it in a CUDA graph like any other. A
    match at a clock between our engine with this and Lc0 with the same file
    then compares the two engines and nothing else.

    The value comes out as the logarithm of Lc0's win, draw and loss
    probabilities, which our softmax turns back into them. A network with a
    scalar value head has no draw probability: it gets zero, and the win and
    loss that give its value.
    """

    def __init__(self, path: Path, fill: bool = True):
        super().__init__()
        self.graph = OnnxGraph(path)
        self.policy, self.wdl, self.value = heads(self.graph, path)
        self.fill = fill
        m = PolicyMap()
        # Our index -> Lc0's entry, or one past the end: a column of FLOOR.
        table = np.full(core.POLICY_LEN, len(lc0_moves()), np.int64)
        table[m.plain_ours] = m.plain_lc0
        promo = np.array(m.promotions, np.int64)  # file, lc0 plain, lc0 queen, our queen, our knight
        castle = np.array(m.castles, np.int64)  # lc0, ours
        for name, value in dict(table=table, promo_file=promo[:, 0], promo_plain=promo[:, 1],
                                promo_queen=promo[:, 2], our_queen=promo[:, 3],
                                our_knight=promo[:, 4], lc0_castle=castle[:, 0],
                                our_castle=castle[:, 1]).items():
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(value)))
        self.register_buffer("start", torch.from_numpy(START))

    def planes(self, obs: torch.Tensor) -> torch.Tensor:
        """`to_lc0_planes`, on the device."""
        n = obs.shape[0]
        hist = obs[:, :META].reshape(n, HISTORY, OUR_STEP, 8, 8)
        pieces, seen = hist[:, :, :12], hist[:, :, 12:13]
        if self.fill:
            # A step with no king of ours on it is a step before the game began.
            present = pieces[:, :, KING].reshape(n, HISTORY, 64).amax(dim=2) > 0.5
            last = present.sum(dim=1) - 1
            at = last.clamp(min=0).view(n, 1, 1, 1, 1).expand(n, 1, 12, 8, 8)
            first = pieces.gather(1, at)
            from_fen = (first.squeeze(1) != self.start).reshape(n, -1).any(dim=1)
            steps = torch.arange(HISTORY, device=obs.device)
            before = (steps[None, :] > last[:, None]) & (from_fen & (last >= 0))[:, None]
            pieces = torch.where(before.view(n, HISTORY, 1, 1, 1), first, pieces)
        one = obs[:, META : META + 1]
        meta = torch.cat([
            obs[:, META + 3 : META + 4],  # we can castle queenside
            obs[:, META + 2 : META + 3],  # we can castle kingside
            obs[:, META + 5 : META + 6],  # they can castle queenside
            obs[:, META + 4 : META + 5],  # they can castle kingside
            one,  # black to move
            torch.round(obs[:, META + 6 : META + 7] * 100.0),  # halfmove clock, as a count
            torch.zeros_like(one),  # Lc0's old move count
            torch.ones_like(one),
        ], dim=1)
        return torch.cat([torch.cat([pieces, seen], dim=2).reshape(n, HISTORY * LC0_STEP, 8, 8),
                          meta], dim=1)

    def marks(self, obs: torch.Tensor) -> torch.Tensor:
        """What the policy's translation reads off the position, `(N, 9)` of
        true and false: our pawns on the seventh rank by file, then whether
        our king is on e1."""
        return torch.cat([obs[:, 0, 6], obs[:, KING, 0, 4].unsqueeze(1)], dim=1) > 0.5

    def to_ours(self, policy: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """`PolicyMap.to_ours`, on the device."""
        return self.translate(policy, self.marks(obs))

    def translate(self, policy: torch.Tensor, marks: torch.Tensor) -> torch.Tensor:
        """Lc0's policy at our indices, given `marks` of the same positions."""
        floor = policy.new_full((policy.shape[0], 1), FLOOR)
        out = torch.cat([policy, floor], dim=1).index_select(1, self.table)
        # Our pawns on the seventh rank, by file: there a move to the eighth
        # is a promotion, the queen at the shared index and the knight at its own.
        pawn = marks.index_select(1, self.promo_file)
        queen = torch.where(pawn, policy.index_select(1, self.promo_queen),
                            out.index_select(1, self.our_queen))
        knight = torch.where(pawn, policy.index_select(1, self.promo_plain),
                             out.index_select(1, self.our_knight))
        out = out.index_copy(1, self.our_queen, queen).index_copy(1, self.our_knight, knight)
        king = marks[:, 8:9]  # our king on e1
        castle = torch.where(king, policy.index_select(1, self.lc0_castle),
                             out.index_select(1, self.our_castle))
        return out.index_copy(1, self.our_castle, castle)

    def finish(self, policy: torch.Tensor, value: torch.Tensor,
               marks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The network's two outputs as ours: policy logits at our indices and
        win/draw/loss logits."""
        logits = self.translate(policy.float(), marks)
        if self.wdl:
            p = value.float()
        else:
            v = value.float()[:, :1]
            p = torch.cat([(1 + v) / 2, torch.zeros_like(v), (1 - v) / 2], dim=1)
        return logits, torch.log(p.clamp_min(1e-30))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The planes in the weights' type, so that the module may be halved.
        out = self.graph(self.planes(obs).to(self.start.dtype))
        return self.finish(out[self.policy], out[self.value], self.marks(obs))


class Lc0Core(torch.nn.Module):
    """The network inside an `Lc0Module` and nothing else: Lc0's planes in,
    its policy and its value output out.

    This is the part TensorRT can run (`play_forward.TrtForward`); `planes`
    before it and `finish` after it stay in PyTorch. It shares the module's
    weights.
    """

    def __init__(self, module: Lc0Module):
        super().__init__()
        self.graph, self.policy, self.value = module.graph, module.policy, module.value

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.graph(x)
        return out[self.policy], out[self.value]


class Lc0Net:
    """Evaluate our observations with an Lc0 network exported to ONNX."""

    def __init__(self, path: Path, device: str = "cpu", fill: bool = True):
        graph = OnnxGraph(path)
        self.policy, self.wdl, self.value = heads(graph, path)
        self.graph = graph.to(device).eval()
        self.device = device
        self.fill = fill
        self.map = PolicyMap()

    def __call__(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Policy logits at our indices and values from the mover's side."""
        planes = torch.from_numpy(to_lc0_planes(obs, self.fill)).to(self.device)
        with torch.no_grad():
            out = self.graph(planes)
            policy = out[self.policy].float().cpu().numpy()
            value = out[self.value].float().cpu().numpy()
        value = value[:, 0] - value[:, 2] if self.wdl else value[:, 0]
        return self.map.to_ours(policy, obs), np.ascontiguousarray(value, np.float32)
