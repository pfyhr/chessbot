"""The Lc0 adapter, against references built with python-chess.

Whether the adapter agrees with Lc0 itself is a different check and needs Lc0
and a network file: `bench/lc0_net_check.py`. These tests hold the two
translations (planes in, policy out) and the ONNX runner to independent
descriptions of what they should do.
"""

from __future__ import annotations

import random

import chess
import chessbot_core as cc
import numpy as np
import pytest

from chessbot import uci
from chessbot.lc0_data import lc0_moves
from chessbot.lc0_net import Lc0Module, Lc0Net, OnnxGraph, PolicyMap, to_lc0_planes

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

FENS = [
    "r1b2rk1/1P3ppp/8/8/8/8/5PPP/4R1K1 w - - 0 30",  # promotions with and without capture
    "6k1/5ppp/8/8/8/8/1p3PPP/R1B3K1 b - - 0 30",
    "4k3/1Q6/8/8/8/8/6q1/4K3 w - - 3 50",  # a queen to the eighth rank is not a promotion
    "4k3/1Q6/8/8/8/8/6q1/4K3 b - - 3 50",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 6 9",
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b Kq - 6 9",
    "6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 10 30",  # e1h1 as a rook move
    "8/5k2/8/3R4/8/3r4/5K2/8 b - - 57 90",  # a high halfmove clock
]


def games(seed: int = 3, count: int = 6, plies: int = 70):
    """`(python-chess board, our position)` pairs along random games.

    Half start from the start position and half from a FEN, because Lc0
    treats the missing history differently in the two.
    """
    rng = random.Random(seed)
    out = []
    for g in range(count):
        fen = FENS[g // 2 % len(FENS)] if g % 2 else chess.STARTING_FEN
        board = chess.Board(fen)
        pos = cc.Position() if fen == chess.STARTING_FEN else cc.Position.from_fen(fen)
        for _ in range(plies):
            out.append((board.copy(), pos))
            legal = list(board.legal_moves)
            if not legal or board.is_game_over(claim_draw=True):
                break
            castles = [m for m in legal if board.is_castling(m)]
            mv = rng.choice(castles) if castles and rng.random() < 0.5 else rng.choice(legal)
            board.push(mv)
            pos = pos.after(mv.uci())
    return out


def reference_planes(board: chess.Board) -> np.ndarray:
    """Lc0's classic 112 planes, from python-chess and Lc0's description."""
    out = np.zeros((112, 8, 8), np.float32)
    us, flip = board.turn, board.turn == chess.BLACK

    def placement(b: chess.Board) -> np.ndarray:
        planes = np.zeros((12, 8, 8), np.float32)
        for offset, color in ((0, us), (6, not us)):
            for i, kind in enumerate(chess.PIECE_TYPES):  # pawn .. king
                for sq in b.pieces(kind, color):
                    rank = 7 - chess.square_rank(sq) if flip else chess.square_rank(sq)
                    planes[offset + i, rank, chess.square_file(sq)] = 1.0
        return planes

    walk, steps = board.copy(), []
    while len(steps) < 8:
        steps.append(placement(walk))
        if not walk.move_stack:
            break
        walk.pop()
    if walk.board_fen() != chess.STARTING_BOARD_FEN:  # a FEN start: repeat it
        steps += [steps[-1]] * (8 - len(steps))
    for s, planes in enumerate(steps):
        out[s * 13 : s * 13 + 12] = planes
    if board.is_repetition(2):
        out[12] = 1.0

    out[104] = board.has_queenside_castling_rights(us)
    out[105] = board.has_kingside_castling_rights(us)
    out[106] = board.has_queenside_castling_rights(not us)
    out[107] = board.has_kingside_castling_rights(not us)
    out[108] = flip
    out[109] = board.halfmove_clock
    out[111] = 1.0
    return out


def lc0_entry(board: chess.Board, move: chess.Move) -> str:
    """The move as Lc0's policy table names it."""
    rel = (lambda sq: chess.square_mirror(sq)) if board.turn == chess.BLACK else (lambda sq: sq)
    to = move.to_square
    if board.is_castling(move):  # king takes rook
        to = chess.square(7 if chess.square_file(to) == 6 else 0, chess.square_rank(to))
    name = chess.square_name(rel(move.from_square)) + chess.square_name(rel(to))
    if move.promotion and move.promotion != chess.KNIGHT:  # the plain entry is the knight
        name += chess.piece_symbol(move.promotion)
    return name


def test_planes_match_a_python_chess_reference():
    cases = games()
    obs = np.stack([np.asarray(pos.encode()) for _, pos in cases])
    planes = to_lc0_planes(obs)
    assert planes.shape == (len(cases), 112, 8, 8)
    for i, (board, _) in enumerate(cases):
        expected = reference_planes(board)
        wrong = np.flatnonzero((planes[i] != expected).reshape(112, -1).any(axis=1))
        assert not len(wrong), f"planes {wrong.tolist()} differ at {board.fen()} after {len(board.move_stack)} moves"
    # The cases must cover what the translation decides on.
    assert any(not b.move_stack and b.board_fen() != chess.STARTING_BOARD_FEN for b, _ in cases)
    assert any(0 < len(b.move_stack) < 7 for b, _ in cases)
    assert any(b.turn == chess.BLACK and b.halfmove_clock > 0 for b, _ in cases)


def test_history_is_not_filled_when_asked_not_to():
    pos = cc.Position.from_fen(FENS[0])
    planes = to_lc0_planes(np.asarray(pos.encode())[None], fill=False)
    assert planes[0, :13].any() and not planes[0, 13:104].any()


def test_an_empty_row_stays_empty():
    """The engine pads its batches with zero observations."""
    planes = to_lc0_planes(np.zeros((2, *cc.OBS_SHAPE), np.float32))
    assert not planes[:, :111].any() and (planes[:, 111] == 1.0).all()


def test_every_legal_move_reads_its_own_lc0_entry():
    at = {u: j for j, u in enumerate(lc0_moves())}
    cases = games(seed=5) + [(chess.Board(f), cc.Position.from_fen(f)) for f in FENS]
    obs = np.stack([np.asarray(pos.encode()) for _, pos in cases])
    # Entry j holds the value j, so what a move reads says which entry it got.
    policy = np.tile(np.arange(1858, dtype=np.float32), (len(cases), 1))
    ours = PolicyMap().to_ours(policy, obs)

    castles = promotions = 0
    for i, (board, pos) in enumerate(cases):
        for move in board.legal_moves:
            got = ours[i, pos.policy_index(move.uci())]
            assert got == at[lc0_entry(board, move)], f"{move.uci()} at {board.fen()}"
            castles += board.is_castling(move)
            promotions += bool(move.promotion)
    assert castles >= 4 and promotions >= 16


def tiny_lc0_network(path, seed: int = 0, wdl: bool = False) -> None:
    """A random network with Lc0's interface and one of each operation it uses.

    Its value head is the scalar one, or with `wdl` the win/draw/loss one."""
    rng = np.random.default_rng(seed)

    def const(name, *shape):
        return numpy_helper.from_array(rng.normal(0, 0.3, shape).astype(np.float32), name)

    c = 8
    inits = [
        const("w_in", c, 112, 3, 3), const("b_in", c),
        const("se1", c, 4), const("se1b", 4), const("se2", 4, 2 * c), const("se2b", 2 * c),
        numpy_helper.from_array(np.array([-1, 2 * c, 1, 1], np.int64), "se_shape"),
        const("w_pol", 2, c, 1, 1), const("b_pol", 2),
        numpy_helper.from_array(np.array([-1, 128], np.int64), "flat"),
        const("pol_fc", 128, 1858), const("pol_b", 1858),
        const("w_val", 2, c, 1, 1), const("b_val", 2),
        const("val_fc", 128, 3 if wdl else 1), const("val_b", 3 if wdl else 1),
    ]
    nodes = [
        helper.make_node("Conv", ["planes", "w_in", "b_in"], ["conv"], pads=[1, 1, 1, 1], kernel_shape=[3, 3]),
        helper.make_node("Relu", ["conv"], ["x"]),
        helper.make_node("ReduceMean", ["x"], ["pool"], axes=[2, 3], keepdims=0),
        helper.make_node("MatMul", ["pool", "se1"], ["se_a"]),
        helper.make_node("Add", ["se_a", "se1b"], ["se_b"]),
        helper.make_node("Relu", ["se_b"], ["se_c"]),
        helper.make_node("MatMul", ["se_c", "se2"], ["se_d"]),
        helper.make_node("Add", ["se_d", "se2b"], ["se_e"]),
        helper.make_node("Reshape", ["se_e", "se_shape"], ["se_f"]),
        helper.make_node("Split", ["se_f"], ["gate", "shift"], axis=1),
        helper.make_node("Sigmoid", ["gate"], ["gate_s"]),
        helper.make_node("Mul", ["gate_s", "x"], ["scaled"]),
        helper.make_node("Add", ["scaled", "shift"], ["y"]),
        helper.make_node("Conv", ["y", "w_pol", "b_pol"], ["pol"], pads=[0, 0, 0, 0], kernel_shape=[1, 1]),
        helper.make_node("Reshape", ["pol", "flat"], ["pol_flat"]),
        helper.make_node("MatMul", ["pol_flat", "pol_fc"], ["pol_mm"]),
        helper.make_node("Add", ["pol_mm", "pol_b"], ["/output/policy"]),
        helper.make_node("Conv", ["y", "w_val", "b_val"], ["val"], pads=[0, 0, 0, 0], kernel_shape=[1, 1]),
        helper.make_node("Reshape", ["val", "flat"], ["val_flat"]),
        helper.make_node("MatMul", ["val_flat", "val_fc"], ["val_mm"]),
        helper.make_node("Add", ["val_mm", "val_b"], ["val_out"]),
        helper.make_node("Softmax", ["val_out"], ["/output/wdl"], axis=1) if wdl
        else helper.make_node("Tanh", ["val_out"], ["/output/value"]),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("planes", TensorProto.FLOAT, ["batch", 112, 8, 8])],
        [helper.make_tensor_value_info("/output/policy", TensorProto.FLOAT, ["batch", 1858]),
         helper.make_tensor_value_info("/output/wdl", TensorProto.FLOAT, ["batch", 3]) if wdl
         else helper.make_tensor_value_info("/output/value", TensorProto.FLOAT, ["batch", 1])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_the_graph_runner_agrees_with_onnxruntime(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    import torch

    tiny_lc0_network(tmp_path / "tiny.onnx")
    x = np.random.default_rng(1).random((5, 112, 8, 8), np.float32)
    expected = ort.InferenceSession(str(tmp_path / "tiny.onnx"), providers=["CPUExecutionProvider"]).run(
        ["/output/policy", "/output/value"], {"planes": x})
    with torch.no_grad():
        got = OnnxGraph(tmp_path / "tiny.onnx")(torch.from_numpy(x))
    np.testing.assert_allclose(got["/output/policy"].numpy(), expected[0], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got["/output/value"].numpy(), expected[1], rtol=1e-4, atol=1e-5)


def test_an_unknown_operation_is_refused(tmp_path):
    graph = helper.make_graph(
        [helper.make_node("Erf", ["planes"], ["/output/policy"])], "odd",
        [helper.make_tensor_value_info("planes", TensorProto.FLOAT, ["batch", 112, 8, 8])],
        [helper.make_tensor_value_info("/output/policy", TensorProto.FLOAT, ["batch", 112, 8, 8])],
    )
    onnx.save(helper.make_model(graph), str(tmp_path / "odd.onnx"))
    with pytest.raises(NotImplementedError, match="Erf"):
        OnnxGraph(tmp_path / "odd.onnx")


def test_a_gather_takes_the_entries_its_table_names(tmp_path):
    # Lc0's convolutional policy head ends in one: 1,858 moves picked out of 80 planes.
    table = np.array([5, 0, 7167, 64, 64], np.int64)
    graph = helper.make_graph(
        [helper.make_node("Reshape", ["planes", "flat"], ["rows"]),
         helper.make_node("Gather", ["rows", "table"], ["/output/policy"], axis=1)], "pick",
        [helper.make_tensor_value_info("planes", TensorProto.FLOAT, ["n", 112, 8, 8])],
        [helper.make_tensor_value_info("/output/policy", TensorProto.FLOAT, ["n", 5])],
        [numpy_helper.from_array(np.array([-1, 7168], np.int64), "flat"),
         numpy_helper.from_array(table, "table")])
    onnx.save(helper.make_model(graph), str(tmp_path / "pick.onnx"))
    import torch

    x = np.random.default_rng(0).normal(size=(3, 112, 8, 8)).astype(np.float32)
    got = OnnxGraph(tmp_path / "pick.onnx")(torch.from_numpy(x))["/output/policy"]
    np.testing.assert_array_equal(got.numpy(), x.reshape(3, -1)[:, table])


def test_the_adapter_returns_our_shapes(tmp_path):
    tiny_lc0_network(tmp_path / "tiny.onnx")
    net = Lc0Net(tmp_path / "tiny.onnx")
    cases = games(count=2, plies=10)
    obs = np.stack([np.asarray(pos.encode()) for _, pos in cases])
    logits, values = net(obs)
    assert logits.shape == (len(cases), cc.POLICY_LEN) and logits.dtype == np.float32
    assert values.shape == (len(cases),) and (np.abs(values) <= 1).all()
    for i, (board, pos) in enumerate(cases):
        for move in board.legal_moves:  # every legal move got a real value
            assert logits[i, pos.policy_index(move.uci())] > -1e3


@pytest.mark.parametrize("wdl", [False, True])
def test_the_module_computes_what_the_adapter_computes(tmp_path, wdl):
    """`Lc0Module` is the adapter as tensor operations: same planes, same
    policy at every one of our indices, same value, for games from the start
    position and from a FEN, with castling and promotions among the moves."""
    import torch

    from chessbot.net import wdl_to_scalar

    tiny_lc0_network(tmp_path / "tiny.onnx", wdl=wdl)
    cases = games()
    obs = np.stack([np.asarray(pos.encode()) for _, pos in cases])
    obs = np.concatenate([obs, np.zeros((3, *obs.shape[1:]), obs.dtype)])  # padding rows
    want_logits, want_values = Lc0Net(tmp_path / "tiny.onnx")(obs)

    module = Lc0Module(tmp_path / "tiny.onnx").eval()
    x = torch.from_numpy(obs)
    np.testing.assert_array_equal(module.planes(x).numpy(), to_lc0_planes(obs))
    with torch.no_grad():
        logits, value = module(x)
    assert logits.shape == (len(obs), cc.POLICY_LEN) and value.shape == (len(obs), 3)
    np.testing.assert_allclose(logits.numpy(), want_logits, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(wdl_to_scalar(value).numpy(), want_values, rtol=1e-5, atol=1e-5)
    assert torch.isfinite(value).all()


def test_the_module_leaves_history_empty_when_asked_to(tmp_path):
    import torch

    tiny_lc0_network(tmp_path / "tiny.onnx")
    cases = games(count=4, plies=6)
    obs = np.stack([np.asarray(pos.encode()) for _, pos in cases])
    module = Lc0Module(tmp_path / "tiny.onnx", fill=False)
    np.testing.assert_array_equal(module.planes(torch.from_numpy(obs)).numpy(),
                                  to_lc0_planes(obs, fill=False))


def test_the_engine_searches_with_an_lc0_network(tmp_path, capsys):
    tiny_lc0_network(tmp_path / "tiny.onnx")
    eng = uci.Engine(None, 6, 96, "cpu", lc0_net=tmp_path / "tiny.onnx")
    eng.root_noise = False
    for line in ("uci", "isready", "position startpos moves e2e4 e7e5", "go nodes 64"):
        eng.handle(line)
    lines = capsys.readouterr().out.strip().splitlines()
    assert "readyok" in lines
    best = lines[-1].split()
    assert best[0] == "bestmove" and best[1] in cc.Position().after("e2e4").after("e7e5").legal_moves()
    assert eng.last["done"] > 32
