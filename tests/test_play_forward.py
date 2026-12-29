"""The play engine's fast network call: packed batches and CUDA graphs.

The packed bridge and the BatchNorm fold are checked on the CPU, where they
must change nothing. The graphs themselves need a CUDA card, so those tests
run on the rented box and are skipped elsewhere.
"""

from __future__ import annotations

import chessbot_core as cc
import numpy as np
import pytest
import torch

from chessbot.net import Net, wdl_to_scalar
from chessbot.pipeline import unpack_obs
from chessbot.play_forward import WIDTH, PlayForward, fold_batchnorm

FENS = (
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 4 8",
    "8/5pk1/6p1/R6p/7P/6P1/r4PK1/8 b - - 0 40",
)


def small_net(head: str = "fc") -> Net:
    planes, h, w = cc.OBS_SHAPE
    torch.manual_seed(3)
    net = Net(planes, (h, w), cc.POLICY_LEN, blocks=2, channels=16, policy_head=head)
    # Fresh BatchNorms are the identity; give them something to fold.
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0.0, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.normal_(0.0, 0.5)
    return net.eval()


def search(fen: str, leaves: int, puct: bool):
    return cc.ChessSearch(
        [cc.Position.from_fen(fen)], sims=200, max_considered=16, seed=11,
        root_noise=False, leaves=leaves, per_move=4, puct=puct,
    )


def finished(s):
    return s.moves(), s.root_detail(), s.simulations(), s.nodes(), list(s.values())


@pytest.mark.parametrize("puct", [False, True])
@pytest.mark.parametrize("leaves", [1, 16])
def test_the_packed_bridge_drives_the_same_search(leaves, puct):
    net = small_net()
    for fen in FENS:
        dense, packed = search(fen, leaves, puct), search(fen, leaves, puct)
        calls = 0
        while True:
            obs = dense.next_batch()
            batch = packed.next_batch_packed()
            assert (obs is None) == (batch is None)
            if obs is None:
                break
            calls += 1
            bits, scale, legal = batch
            planes = unpack_obs(
                torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale), cc.OBS_SHAPE
            )
            # The packed planes are the dense ones, to the bit.
            assert np.array_equal(planes.numpy(), obs)
            with torch.no_grad():
                logits, wdl = net(torch.from_numpy(obs))
                values = wdl_to_scalar(wdl).numpy().astype(np.float32)
            dense.submit(np.ascontiguousarray(logits.numpy()), values)
            compact = logits.gather(1, torch.from_numpy(legal).long())
            packed.submit_packed(np.ascontiguousarray(compact.numpy()), values)
        assert calls > 1
        assert finished(packed) == finished(dense)


def tiny_lc0(tmp_path):
    """A small random network with Lc0's interface, as an ONNX file."""
    pytest.importorskip("onnx")
    from test_lc0_net import tiny_lc0_network

    tiny_lc0_network(tmp_path / "tiny.onnx")
    return tmp_path / "tiny.onnx"


def test_an_lc0_net_drives_the_packed_search_as_it_does_the_dense_one(tmp_path):
    """The two forms of an Lc0 net: the adapter around the dense bridge, and
    the module the graphed call captures, fed from the packed one."""
    from chessbot.lc0_net import Lc0Module, Lc0Net

    path = tiny_lc0(tmp_path)
    adapter, module = Lc0Net(path), Lc0Module(path).eval()
    for fen in FENS:
        dense, packed = search(fen, 16, True), search(fen, 16, True)
        while (obs := dense.next_batch()) is not None:
            bits, scale, legal = packed.next_batch_packed()
            dense.submit(*adapter(obs))
            planes = unpack_obs(
                torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale), cc.OBS_SHAPE
            )
            with torch.no_grad():
                logits, wdl = module(planes)
            compact = logits.gather(1, torch.from_numpy(legal).long())
            packed.submit_packed(np.ascontiguousarray(compact.numpy()),
                                 wdl_to_scalar(wdl).numpy().astype(np.float32))
        assert packed.next_batch_packed() is None
        assert packed.moves() == dense.moves()
        assert packed.simulations() == dense.simulations()
        assert np.allclose(list(packed.values()), list(dense.values()), atol=1e-4)


def test_an_lc0_net_takes_the_fast_paths_on_cuda(tmp_path):
    """Which path an Lc0 net takes is decided without touching a card."""
    from chessbot import uci
    from chessbot.lc0_net import Lc0Module

    eng = uci.Engine(None, 6, 96, "cpu", lc0_net=tiny_lc0(tmp_path))
    assert eng.forward_kind() is None and eng.forward() is None
    assert isinstance(eng.module(), Lc0Module)
    eng.device = "cuda"
    assert eng.forward_kind() == "graphs" and eng.width() == 128
    eng.inference = "tensorrt"
    assert eng.forward_kind() == "tensorrt" and eng.width() == 64
    eng.inference = "eager"
    assert eng.forward_kind() is None and eng.width() == 32


def nets_to_cut(tmp_path):
    """Our own net and an Lc0 one with each value head, as `Cut` takes them."""
    pytest.importorskip("onnx")
    from chessbot.lc0_net import Lc0Module
    from test_lc0_net import tiny_lc0_network

    out = [small_net()]
    for wdl in (False, True):
        path = tmp_path / f"tiny-{wdl}.onnx"
        tiny_lc0_network(path, wdl=wdl)
        out.append(Lc0Module(path).eval())
    return out


def test_a_cut_network_is_the_whole_one(tmp_path):
    """TensorRT runs the middle of three parts. Put together again they are
    the network the graphs run."""
    from chessbot.play_forward import Cut

    obs = torch.from_numpy(real_batch(40)[0])
    for net in nets_to_cut(tmp_path):
        cut = Cut(net)
        with torch.no_grad():
            want = net(obs)
            planes, marks = cut.before(obs)
            assert planes.shape[1] == cut.planes
            got = cut.after(*cut.core(planes), marks)
        for g, w in zip(got, want):
            assert g.shape == w.shape
            assert torch.allclose(g, w, atol=1e-4, rtol=1e-4)


def test_the_core_goes_to_onnx_whole(tmp_path):
    """The file TensorRT is built from computes what the core computes, for
    any number of rows."""
    ort = pytest.importorskip("onnxruntime")
    from chessbot.play_forward import Cut, onnx_of

    obs = torch.from_numpy(real_batch(5)[0])
    for net in nets_to_cut(tmp_path):
        cut = Cut(net)
        planes, _ = cut.before(obs)
        blob = onnx_of(cut.core, torch.zeros(2, cut.planes, 8, 8))
        session = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
        assert [i.name for i in session.get_inputs()] == ["planes"]
        assert [o.name for o in session.get_outputs()] == ["policy", "value"]
        got = session.run(None, {"planes": planes.numpy()})
        with torch.no_grad():
            want = cut.core(planes)
        for g, w in zip(got, want):
            assert g.shape == tuple(w.shape)
            assert np.abs(g - w.numpy()).max() < 1e-3 * max(1.0, float(w.abs().max()))


def test_the_legal_indices_are_the_legal_moves():
    pos = cc.Position.from_fen(FENS[1])
    s = cc.ChessSearch([pos], sims=8, leaves=1, root_noise=False)
    _, _, legal = s.next_batch_packed()
    want = sorted(pos.policy_index(m) for m in pos.legal_moves())
    assert sorted(legal[0].tolist()) == want


def test_submit_packed_checks_its_shapes():
    s = search(FENS[0], 16, True)
    _, _, legal = s.next_batch_packed()
    n, width = legal.shape
    with pytest.raises(ValueError):
        s.submit_packed(np.zeros((n, width + 1), np.float32), np.zeros(n, np.float32))
    with pytest.raises(ValueError):
        s.submit_packed(np.zeros((n + 1, width), np.float32), np.zeros(n + 1, np.float32))


@pytest.mark.parametrize("head", ["fc", "conv"])
def test_folding_batchnorm_keeps_the_function(head):
    net = small_net(head)
    folded = fold_batchnorm(net)
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in folded.modules())
    # The original is left alone.
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())
    x = torch.randn(5, *cc.OBS_SHAPE)
    with torch.no_grad():
        (p0, v0), (p1, v1) = net(x), folded(x)
    assert torch.allclose(p0, p1, atol=1e-4, rtol=1e-4)
    assert torch.allclose(v0, v1, atol=1e-4, rtol=1e-4)


def real_batch(n: int):
    """`n` positions from random games, as float planes and padded legal indices."""
    rng = np.random.default_rng(5)
    obs, legal = [], []
    pos = cc.Position()
    while len(obs) < n:
        moves = pos.legal_moves()
        if pos.outcome() is not None or not moves:
            pos = cc.Position()
            continue
        obs.append(pos.encode())
        legal.append([pos.policy_index(m) for m in moves])
        pos = pos.after(moves[rng.integers(len(moves))])
    width = max(map(len, legal))
    padded = np.zeros((n, width), np.int32)
    for r, row in enumerate(legal):
        padded[r, : len(row)] = row
    return np.stack(obs).astype(np.float32), padded, [len(row) for row in legal]


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA card")


@cuda
@pytest.mark.parametrize("precision,tol", [("fp32", 2e-3), ("fp16", 0.15), ("bf16", 0.6)])
def test_the_graphs_agree_with_the_eager_net(precision, tol):
    net = small_net().to("cuda")
    fwd = PlayForward(net, "cuda", [1, 4, 16, 64], precision=precision)
    for n in (1, 3, 16, 50):
        obs, legal, lens = real_batch(n)
        with torch.no_grad():
            logits, wdl = net(torch.from_numpy(obs).to("cuda"))
            want_v = wdl_to_scalar(wdl).cpu().numpy()
            want = logits.gather(1, torch.from_numpy(legal).to("cuda").long()).cpu().numpy()
        compact, values = fwd.dense(obs, legal)
        assert compact.shape == legal.shape and values.shape == (n,)
        for r, k in enumerate(lens):  # the padding columns are not compared
            assert np.abs(compact[r, :k] - want[r, :k]).max() < tol
        assert np.abs(values - want_v).max() < tol / 2


@cuda
def test_the_graphs_keep_their_weights_alive():
    """Work on the card after the capture must not disturb the graphs: they
    hold addresses, so the folded network has to be kept for them."""
    net = small_net().to("cuda")
    fwd = PlayForward(net, "cuda", [4, 16], precision="fp32")
    obs, legal, _ = real_batch(16)
    before, values = fwd.dense(obs, legal)
    with torch.no_grad():
        for n in (1, 5, 16):  # new shapes: cuDNN times its algorithms and empties the cache
            net(torch.from_numpy(obs[:n]).to("cuda"))
        junk = [torch.randn(1 << 20, device="cuda") for _ in range(64)]
    del junk
    torch.cuda.empty_cache()
    after, again = fwd.dense(obs, legal)
    assert np.array_equal(before, after) and np.array_equal(values, again)


@cuda
def test_a_wider_call_than_the_last_does_not_read_stale_rows():
    net = small_net().to("cuda")
    fwd = PlayForward(net, "cuda", [4, 16], precision="fp32")
    obs, legal, _ = real_batch(16)
    first, _ = fwd.dense(obs[:2], legal[:2])
    fwd.dense(obs, legal)
    again, _ = fwd.dense(obs[:2], legal[:2])
    assert np.array_equal(first, again)
    assert legal.shape[1] <= WIDTH


@cuda
def test_the_engine_plays_through_the_graphs(tmp_path):
    from chessbot import uci
    from chessbot.net import save_checkpoint

    save_checkpoint(tmp_path / "gen1.pt", small_net())
    eng = uci.Engine(tmp_path, 2, 16, "cuda")
    eng.root_noise, eng.search, eng.leaves = False, "puct", 8
    assert eng.forward() is not None
    move, _, _, done, _ = eng.run_search(200)
    assert done == 200 and move in cc.Position().legal_moves()
    # Every simulation got an answer: from the network, or kept from before.
    assert eng.last["rows"] + eng.last["cached"] >= 200
    eng.leaves = 64  # wider calls than the graphs cover: they are captured again
    assert eng.run_search(200)[3] == 200
    assert eng.forward().cap == 64
    eng.inference = "eager"
    assert eng.forward() is None
    assert eng.run_search(200)[3] == 200


@cuda
@pytest.mark.parametrize("precision,tol", [("fp32", 2e-3), ("fp16", 0.15)])
def test_an_lc0_net_runs_through_the_graphs(tmp_path, precision, tol):
    from chessbot.lc0_net import Lc0Module, Lc0Net

    path = tiny_lc0(tmp_path)
    adapter = Lc0Net(path, "cuda")
    fwd = PlayForward(Lc0Module(path).to("cuda").eval(), "cuda", [1, 4, 16, 64],
                      precision=precision)
    for n in (1, 3, 16, 50):
        obs, legal, lens = real_batch(n)
        logits, want_v = adapter(obs)
        want = np.take_along_axis(logits, legal.astype(np.int64), axis=1)
        compact, values = fwd.dense(obs, legal)
        for r, k in enumerate(lens):
            # The random network's logits run to tens, and the two paths differ
            # in the last digits the card keeps: the tolerance is on that scale.
            scale = max(1.0, float(np.abs(want[r, :k]).max()))
            assert np.abs(compact[r, :k] - want[r, :k]).max() < tol * scale
        assert np.abs(values - want_v).max() < tol * 5


@cuda
def test_the_engine_plays_an_lc0_net_through_the_graphs(tmp_path):
    from chessbot import uci

    eng = uci.Engine(None, 6, 96, "cuda", lc0_net=tiny_lc0(tmp_path))
    eng.root_noise, eng.search, eng.leaves = False, "puct", 8
    assert eng.forward() is not None
    move, _, _, done, _ = eng.run_search(200)
    assert done == 200 and move in cc.Position().legal_moves()
    # Every simulation got an answer: from the network, or kept from before.
    assert eng.last["rows"] + eng.last.get("cached", 0) >= 200
    eng.inference = "eager"  # the adapter, with the same net
    assert eng.forward() is None
    assert eng.run_search(200)[3] == 200


def drive_overlapped(s, net):
    """Answer a packed search with one batch always out before the next is
    asked for, as the engine does with `Overlap` on. Returns the batch count."""
    out, batches = [], 0
    while True:
        batch = s.next_batch_packed()
        if batch is not None:
            bits, scale, legal = batch
            planes = unpack_obs(
                torch.from_numpy(bits.view(np.int64)), torch.from_numpy(scale), cc.OBS_SHAPE
            )
            with torch.no_grad():
                logits, wdl = net(planes)
            compact = logits.gather(1, torch.from_numpy(legal).long())
            out.append((np.ascontiguousarray(compact.numpy()),
                        wdl_to_scalar(wdl).numpy().astype(np.float32)))
            batches += 1
            assert s.batches_out() == len(out)
        if not out:
            return batches
        if batch is None or len(out) == 2:
            s.submit_packed(*out.pop(0))


def test_a_batch_can_go_out_while_another_is(tmp_path):
    net = small_net()
    for fen in FENS:
        s = search(fen, 16, True)
        batches = drive_overlapped(s, net)
        assert s.simulations() == [200]
        assert s.batches_out() == 0
        assert s.moves()[0] in cc.Position.from_fen(fen).legal_moves()
        assert batches < 100


def test_only_puct_with_several_leaves_overlaps():
    for leaves, puct in [(1, True), (16, False)]:
        s = search(FENS[0], leaves, puct)
        assert s.next_batch_packed() is not None  # the root
        assert s.next_batch_packed() is None      # and nothing more until it is answered
        assert s.batches_out() == 1


def test_submit_packed_needs_a_batch_out():
    s = search(FENS[0], 16, True)
    with pytest.raises(ValueError):
        s.submit_packed(np.zeros((1, 20), np.float32), np.zeros(1, np.float32))


@cuda
def test_two_calls_can_be_on_the_card():
    net = small_net().to("cuda")
    fwd = PlayForward(net, "cuda", [4, 16], precision="fp32")
    obs, legal, _ = real_batch(16)
    want_a, want_b = fwd.dense(obs[:3], legal[:3]), fwd.dense(obs[3:], legal[3:])
    for _ in range(50):  # the two sets of host buffers take turns
        a = fwd.launch(*packed_of(obs[:3], legal[:3]))
        b = fwd.launch(*packed_of(obs[3:], legal[3:]))
        with pytest.raises(RuntimeError):
            fwd.launch(*packed_of(obs[:3], legal[:3]))
        got_a, got_b = fwd.collect(a), fwd.collect(b)
        assert np.array_equal(got_a[0], want_a[0]) and np.array_equal(got_a[1], want_a[1])
        assert np.array_equal(got_b[0], want_b[0]) and np.array_equal(got_b[1], want_b[1])


def packed_of(obs, legal):
    n, c = obs.shape[:2]
    flat = obs.reshape(n, c, -1)
    weights = np.uint64(1) << np.arange(flat.shape[2], dtype=np.uint64)
    bits = ((flat != 0).astype(np.uint64) * weights).sum(axis=2, dtype=np.uint64)
    return bits, flat.max(axis=2).astype(np.float32), legal


@cuda
def test_the_engine_overlaps_its_calls(tmp_path):
    from chessbot import uci
    from chessbot.net import save_checkpoint

    save_checkpoint(tmp_path / "gen1.pt", small_net())
    eng = uci.Engine(tmp_path, 2, 16, "cuda")
    eng.root_noise, eng.search, eng.leaves, eng.overlap = False, "puct", 16, True
    move, _, _, done, _ = eng.run_search(1000)
    assert done == 1000 and move in cc.Position().legal_moves()
    assert eng.last["rows"] + eng.last["cached"] >= 1000
    # A deadline that has passed cuts the search with a call on the card.
    eng.now = lambda t=iter(range(10**6)): next(t) * 1.0
    eng.pending_input = lambda: []
    move, _, _, done, _ = eng.run_search(100000, deadline=50.0)
    assert eng.last["cut"] == "clock" and 0 < done < 100000
    assert move in cc.Position().legal_moves()
    eng.now = __import__("time").perf_counter
    assert eng.run_search(500)[3] == 500  # and the next search starts clean


def has_tensorrt() -> bool:
    try:
        import tensorrt  # noqa: F401
    except ImportError:
        return False
    return torch.cuda.is_available()


tensorrt = pytest.mark.skipif(not has_tensorrt(), reason="needs a CUDA card and TensorRT")


@tensorrt
def test_tensorrt_agrees_with_the_eager_net(tmp_path, monkeypatch):
    from chessbot.play_forward import TrtForward

    monkeypatch.setenv("CHESSBOT_CACHE", str(tmp_path))
    net = small_net().to("cuda")
    fwd = TrtForward(net, "cuda", [4, 16, 64])
    assert len(list((tmp_path / "trt").glob("*.plan"))) == 3
    for n in (1, 3, 16, 50):
        obs, legal, lens = real_batch(n)
        with torch.no_grad():
            logits, wdl = net(torch.from_numpy(obs).to("cuda"))
            want_v = wdl_to_scalar(wdl).cpu().numpy()
            want = logits.gather(1, torch.from_numpy(legal).to("cuda").long()).cpu().numpy()
        compact, values = fwd.dense(obs, legal)
        for r, k in enumerate(lens):
            assert np.abs(compact[r, :k] - want[r, :k]).max() < 0.15
        assert np.abs(values - want_v).max() < 0.08
    # Two calls on the card, as the engine's overlap makes them.
    obs, legal, _ = real_batch(16)
    want_a, want_b = fwd.dense(obs[:3], legal[:3]), fwd.dense(obs[3:], legal[3:])
    a = fwd.launch(*packed_of(obs[:3], legal[:3]))
    b = fwd.launch(*packed_of(obs[3:], legal[3:]))
    got_a, got_b = fwd.collect(a), fwd.collect(b)
    assert np.array_equal(got_a[0], want_a[0]) and np.array_equal(got_b[0], want_b[0])
    # A second start reads the engines it built.
    again = TrtForward(net, "cuda", [4, 16, 64])
    assert np.array_equal(again.dense(obs[:3], legal[:3])[0], want_a[0])


@tensorrt
def test_the_engine_plays_through_tensorrt(tmp_path, monkeypatch):
    from chessbot import uci
    from chessbot.net import save_checkpoint

    monkeypatch.setenv("CHESSBOT_CACHE", str(tmp_path / "cache"))
    save_checkpoint(tmp_path / "gen1.pt", small_net())
    eng = uci.Engine(tmp_path, 2, 16, "cuda")
    eng.root_noise, eng.search, eng.leaves, eng.inference = False, "puct", 32, "tensorrt"
    move, _, _, done, _ = eng.run_search(1000)
    assert done == 1000 and move in cc.Position().legal_moves()
    assert type(eng.forward()).__name__ == "TrtForward"
    eng.overlap = True
    assert eng.run_search(1000)[3] == 1000


@tensorrt
@pytest.mark.parametrize("wdl", [False, True])
def test_tensorrt_runs_an_lc0_net(tmp_path, monkeypatch, wdl):
    from chessbot.lc0_net import Lc0Module, Lc0Net
    from chessbot.play_forward import TrtForward
    from test_lc0_net import tiny_lc0_network

    monkeypatch.setenv("CHESSBOT_CACHE", str(tmp_path))
    path = tmp_path / "tiny.onnx"
    tiny_lc0_network(path, wdl=wdl)
    adapter = Lc0Net(path, "cuda")
    fwd = TrtForward(Lc0Module(path).to("cuda").eval(), "cuda", [4, 16, 64])
    assert len(list((tmp_path / "trt").glob("*.plan"))) == 3
    for n in (1, 3, 16, 50):
        obs, legal, lens = real_batch(n)
        logits, want_v = adapter(obs)
        want = np.take_along_axis(logits, legal.astype(np.int64), axis=1)
        compact, values = fwd.dense(obs, legal)
        for r, k in enumerate(lens):
            scale = max(1.0, float(np.abs(want[r, :k]).max()))
            assert np.abs(compact[r, :k] - want[r, :k]).max() < 0.15 * scale
        assert np.abs(values - want_v).max() < 0.08
    # Two calls on the card: the second must not write what the first reads.
    obs, legal, _ = real_batch(16)
    want_a, want_b = fwd.dense(obs[:3], legal[:3]), fwd.dense(obs[3:], legal[3:])
    a = fwd.launch(*packed_of(obs[:3], legal[:3]))
    b = fwd.launch(*packed_of(obs[3:], legal[3:]))
    got_a, got_b = fwd.collect(a), fwd.collect(b)
    assert np.array_equal(got_a[0], want_a[0]) and np.array_equal(got_b[0], want_b[0])


@tensorrt
def test_the_engine_plays_an_lc0_net_through_tensorrt(tmp_path, monkeypatch):
    from chessbot import uci

    monkeypatch.setenv("CHESSBOT_CACHE", str(tmp_path / "cache"))
    eng = uci.Engine(None, 6, 96, "cuda", lc0_net=tiny_lc0(tmp_path))
    eng.root_noise, eng.search, eng.leaves, eng.inference = False, "puct", 32, "tensorrt"
    move, _, _, done, _ = eng.run_search(1000)
    assert done == 1000 and move in cc.Position().legal_moves()
    assert type(eng.forward()).__name__ == "TrtForward"
    assert eng.last["rows"] + eng.last["cached"] >= 1000
