"""An Lc0 network behind our search's evaluation call.

A measuring instrument, not a way to play. With Lc0's own network in our
search, a match against Lc0 at equal nodes compares the two searches and
nothing else; with ours in ours, the same match compares search and network
together. The difference between the two says which one to work on.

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


class Lc0Net:
    """Evaluate our observations with an Lc0 network exported to ONNX."""

    def __init__(self, path: Path, device: str = "cpu", fill: bool = True):
        graph = OnnxGraph(path)
        if graph.inputs[0][1][1] != 112:
            raise ValueError(f"{path}: not a 112-plane Lc0 network")
        names = [name for name, _ in graph.outputs]
        self.policy = next(n for n in names if n.endswith("policy"))
        if dict(graph.outputs)[self.policy][1] != 1858:
            raise ValueError(f"{path}: not an 1858-move policy")
        self.wdl = next((n for n in names if n.endswith("wdl")), None)
        self.value = self.wdl or next(n for n in names if n.endswith("value"))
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
