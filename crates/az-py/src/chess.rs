//! The chess side of the bridge: positions, encodings and batch primitives.

use az_core::chess::ChessPos;
use az_core::game::obs_len;
use az_core::game::{Game, Outcome};
use az_core::mcts::{Config, EvalCache, Puct, Rng, Search, SharedEvalCache, Status};
use az_core::selfplay::{PackedBatch, Pcr, SelfPlay};
use std::collections::VecDeque;
use ndarray::{Array1, Array2, Array3, Array4};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArray4, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use shakmaty::uci::UciMove;
use shakmaty::{Move, Role, Square};

/// A chess position, with the history needed for repetition detection.
// `from_py_object` so batch calls can take `Vec<PyPosition>` directly; PyO3 0.29
// made that derive opt-in rather than automatic for Clone types.
#[pyclass(name = "Position", module = "chessbot_core", from_py_object)]
#[derive(Clone)]
pub struct PyPosition {
    inner: ChessPos,
}

impl PyPosition {
    fn resolve(&self, uci: &str) -> PyResult<Move> {
        let parsed: UciMove = uci
            .parse()
            .map_err(|_| PyValueError::new_err(format!("not a UCI move: {uci:?}")))?;
        parsed
            .to_move(self.inner.inner())
            .map_err(|_| PyValueError::new_err(format!("illegal move {uci:?} in {}", self.fen())))
    }
}

#[pymethods]
impl PyPosition {
    /// The standard starting position.
    #[new]
    fn new() -> Self {
        Self {
            inner: ChessPos::new(),
        }
    }

    #[staticmethod]
    fn from_fen(fen: &str) -> PyResult<Self> {
        ChessPos::from_fen(fen)
            .map(|inner| Self { inner })
            .map_err(PyValueError::new_err)
    }

    fn fen(&self) -> String {
        self.inner.fen()
    }

    /// `"white"` or `"black"`.
    #[getter]
    fn turn(&self) -> &'static str {
        match self.inner.player_to_move() {
            az_core::Player::First => "white",
            az_core::Player::Second => "black",
        }
    }

    /// Legal moves as UCI strings.
    fn legal_moves(&self) -> Vec<String> {
        let mut buf = Vec::new();
        self.inner.legal_moves(&mut buf);
        buf.into_iter()
            .map(|m| UciMove::from_standard(m).to_string())
            .collect()
    }

    /// `"win"`, `"loss"`, `"draw"` from the side to move's perspective, or
    /// `None` if the game is still going.
    fn outcome(&self) -> Option<&'static str> {
        self.inner.outcome().map(|o| match o {
            Outcome::Win => "win",
            Outcome::Loss => "loss",
            Outcome::Draw => "draw",
        })
    }

    /// Legal moves and terminal status from a single move generation.
    ///
    /// The pair that search needs at every node. A non-`None` outcome means the
    /// position is terminal *even when the move list is non-empty* -- fifty-move
    /// and repetition draws still have legal moves.
    fn expand(&self) -> (Vec<String>, Option<&'static str>) {
        let mut buf = Vec::new();
        let outcome = self.inner.expand(&mut buf);
        let moves = buf
            .into_iter()
            .map(|m| UciMove::from_standard(m).to_string())
            .collect();
        let outcome = outcome.map(|o| match o {
            Outcome::Win => "win",
            Outcome::Loss => "loss",
            Outcome::Draw => "draw",
        });
        (moves, outcome)
    }

    fn play(&mut self, uci: &str) -> PyResult<()> {
        let mv = self.resolve(uci)?;
        self.inner.play(mv);
        Ok(())
    }

    /// The position after `uci`, leaving this one untouched.
    fn after(&self, uci: &str) -> PyResult<Self> {
        let mv = self.resolve(uci)?;
        let mut next = self.inner.clone();
        next.play(mv);
        Ok(Self { inner: next })
    }

    /// Index of `uci` in the 4672-long flat policy vector.
    fn policy_index(&self, uci: &str) -> PyResult<usize> {
        let mv = self.resolve(uci)?;
        Ok(self.inner.policy_index(mv))
    }

    /// Boolean mask over the policy vector, true where a move is legal.
    ///
    /// Multiply or `where` this against the policy head's logits before
    /// softmaxing; the network has no idea which of the 4672 slots are real.
    fn legal_mask<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        let mut mask = vec![false; ChessPos::POLICY_LEN];
        let mut buf = Vec::new();
        self.inner.legal_moves(&mut buf);
        for m in buf {
            mask[self.inner.policy_index(m)] = true;
        }
        mask.into_pyarray(py)
    }

    /// Observation planes for this position, shaped `(C, 8, 8)`.
    fn encode<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let (c, h, w) = ChessPos::OBS_SHAPE;
        let mut buf = vec![0.0f32; c * h * w];
        self.inner.encode(&mut buf);
        Array3::from_shape_vec((c, h, w), buf)
            .map(|a| a.into_pyarray(py))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// How many times this position has occurred, including now.
    fn repetition_count(&self) -> usize {
        self.inner.repetition_count()
    }

    fn __repr__(&self) -> String {
        format!("Position({:?})", self.fen())
    }

    fn __copy__(&self) -> Self {
        self.clone()
    }
}

/// Encode many positions into one contiguous `(N, C, 8, 8)` array.
///
/// This is the shape of every neural-net call in self-play: one crossing, one
/// allocation, one array. The encoding itself runs with the GIL released, so the
/// only serialised part is the argument marshalling.
#[pyfunction]
pub(crate) fn encode_batch<'py>(
    py: Python<'py>,
    positions: Vec<PyPosition>,
) -> PyResult<Bound<'py, PyArray4<f32>>> {
    let (c, h, w) = ChessPos::OBS_SHAPE;
    let stride = c * h * w;
    let n = positions.len();

    let buf = py.detach(|| {
        let mut buf = vec![0.0f32; n * stride];
        for (i, p) in positions.iter().enumerate() {
            p.inner.encode(&mut buf[i * stride..(i + 1) * stride]);
        }
        buf
    });

    Array4::from_shape_vec((n, c, h, w), buf)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Policy index of a UCI move from its geometry alone, read in the mover's
/// frame (Black's moves already rank-flipped). `None` if no piece moves so.
///
/// Castling must be given as the king's two-square move (`e1g1`), and a
/// queen promotion may carry its `q` or not -- both are the plain pawn move.
#[pyfunction]
pub(crate) fn relative_move_index(uci: &str) -> PyResult<Option<usize>> {
    let bad = || PyValueError::new_err(format!("not a UCI move: {uci:?}"));
    if !(4..=5).contains(&uci.len()) || !uci.is_ascii() {
        return Err(bad());
    }
    let from = Square::from_ascii(&uci.as_bytes()[0..2]).map_err(|_| bad())?;
    let to = Square::from_ascii(&uci.as_bytes()[2..4]).map_err(|_| bad())?;
    let promotion = match uci.as_bytes().get(4) {
        None => None,
        Some(&c) => Some(Role::from_char(c as char).ok_or_else(bad)?),
    };
    Ok(az_core::chess::relative_move_index(from, to, promotion))
}

/// `(bits, scale)` rows of packed observations.
type PackedRows<'py> = (Bound<'py, PyArray2<u64>>, Bound<'py, PyArray2<f32>>);

/// Replay a game and return every position's packed observation.
///
/// `moves[i]` is the policy index of the move played from position `i`, so
/// the result has `len(moves) + 1` rows: `(bits u64 (P, C), scale f32 (P, C))`,
/// the same layout `SelfPlay::next_batch_packed` sends to the device. History
/// and repetition planes come out right because the game is really played.
///
/// This is what lets a stored game cost ~150 bytes a position instead of the
/// ~29 KB of float planes: positions are rebuilt on demand, in microseconds.
#[pyfunction]
pub(crate) fn replay_packed<'py>(
    py: Python<'py>,
    fen: &str,
    moves: PyReadonlyArray1<'py, u16>,
) -> PyResult<PackedRows<'py>> {
    let mut pos = ChessPos::from_fen(fen).map_err(PyValueError::new_err)?;
    let moves = moves.as_slice()?.to_vec();
    let c = ChessPos::OBS_SHAPE.0;
    let rows = moves.len() + 1;
    let (bits, scale) = py.detach(|| -> Result<_, String> {
        let mut bits = vec![0u64; rows * c];
        let mut scale = vec![0f32; rows * c];
        for (i, &idx) in moves.iter().enumerate() {
            pos.encode_packed(&mut bits[i * c..(i + 1) * c], &mut scale[i * c..(i + 1) * c]);
            let mv = pos.move_from_policy_index(usize::from(idx)).ok_or_else(|| {
                format!("ply {i}: no legal move has index {idx} in {}", pos.fen())
            })?;
            pos.play(mv);
        }
        let last = moves.len();
        pos.encode_packed(&mut bits[last * c..], &mut scale[last * c..]);
        Ok((bits, scale))
    })
    .map_err(PyValueError::new_err)?;
    let to_err = |e: ndarray::ShapeError| PyValueError::new_err(e.to_string());
    Ok((
        Array2::from_shape_vec((rows, c), bits).map_err(to_err)?.into_pyarray(py),
        Array2::from_shape_vec((rows, c), scale).map_err(to_err)?.into_pyarray(py),
    ))
}

/// Legal-move masks for many positions, shaped `(N, POLICY_LEN)`.
#[pyfunction]
pub(crate) fn legal_mask_batch<'py>(
    py: Python<'py>,
    positions: Vec<PyPosition>,
) -> PyResult<Bound<'py, numpy::PyArray2<bool>>> {
    let n = positions.len();
    let len = ChessPos::POLICY_LEN;

    let buf = py.detach(|| {
        let mut buf = vec![false; n * len];
        let mut moves = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            p.inner.legal_moves(&mut moves);
            for &m in &moves {
                buf[i * len + p.inner.policy_index(m)] = true;
            }
        }
        buf
    });

    ndarray::Array2::from_shape_vec((n, len), buf)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

// ---------------------------------------------------------------------------
// Self-play driver
// ---------------------------------------------------------------------------

const OBS: usize = 119 * 64;

/// `(uci, improved policy, raw prior, visits, mean value, proven result)`.
type RootMoveRow = (String, f32, f32, u32, Option<f32>, Option<&'static str>);

fn outcome_str(o: az_core::game::Outcome) -> &'static str {
    use az_core::game::Outcome::*;
    match o {
        Win => "win",
        Loss => "loss",
        Draw => "draw",
    }
}

/// `(obs, policy, z, value_mask)` as handed to the training loop.
///
/// `value_mask` is 0 for positions from games the ply limit cut short. Those
/// games have no known result, so `z` there is a fabrication and the value loss
/// must skip them.
type TrainingArrays<'py> = (
    Bound<'py, PyArray4<f32>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
    Bound<'py, PyArray1<f32>>,
);

/// Batched chess self-play.
///
/// Identical in shape to the Connect4 driver, because it is the same driver --
/// `az_core::selfplay` is generic over the `Game` trait. Everything the Connect4
/// run proved about the loop carries over unchanged.
#[pyclass(name = "ChessSelfPlay", module = "chessbot_core")]
pub struct PyChessSelfPlay {
    inner: SelfPlay<ChessPos>,
    obs: Vec<f32>,
    batch: usize,
    packed: PackedBatch,
}

#[pymethods]
impl PyChessSelfPlay {
    #[new]
    /// `pcr_prob > 0` enables playout cap randomization: that fraction of moves
    /// runs at `sims`/`max_considered` and yields a policy target, while the rest
    /// run at `fast_sims`/`fast_considered` and yield only a value target.
    ///
    /// `fast_considered` must not exceed `fast_sims`, or contenders beyond the
    /// budget never receive a single visit.
    ///
    /// `threads` shards the games across that many driver threads. It changes
    /// throughput and nothing else: a seed reproduces the same games at any
    /// thread count, which `az_core::selfplay` asserts in its own tests.
    #[pyo3(signature = (concurrency, total_games, sims=32, max_considered=16, max_plies=240, seed=0,
                        pcr_prob=0.0, fast_sims=8, fast_considered=8, threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        concurrency: usize,
        total_games: usize,
        sims: u32,
        max_considered: usize,
        max_plies: usize,
        seed: u64,
        pcr_prob: f32,
        fast_sims: u32,
        fast_considered: usize,
        threads: usize,
    ) -> Self {
        let cfg = Config {
            sims,
            max_considered,
            ..Config::default()
        };
        let pcr = (pcr_prob > 0.0).then(|| Pcr {
            prob: pcr_prob,
            fast: Config {
                sims: fast_sims,
                max_considered: fast_considered,
                ..Config::default()
            },
        });
        let mut inner = SelfPlay::with_pcr(concurrency, total_games, cfg, max_plies, seed, pcr);
        inner.set_threads(threads);
        Self {
            inner,
            obs: Vec::new(),
            batch: 0,
            packed: PackedBatch::default(),
        }
    }

    /// Driver threads actually in use, after clamping to the slot count.
    #[getter]
    fn threads(&self) -> usize {
        self.inner.threads()
    }

    /// Step every live game to its next leaf; `None` once all games are done.
    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray4<f32>>>> {
        let obs = &mut self.obs;
        let inner = &mut self.inner;
        let n = py.detach(|| inner.next_batch(obs));
        self.batch = n;
        if n == 0 {
            return Ok(None);
        }
        Array4::from_shape_vec((n, 119, 8, 8), self.obs[..n * obs_len::<ChessPos>()].to_vec())
            .map(|a| Some(a.into_pyarray(py)))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Feed back one forward pass: `logits` is `(N, 4672)`, `values` is `(N,)`.
    ///
    /// Releases the GIL for the tree backup, so that with several pools on
    /// several Python threads one pool's backup overlaps another's forward.
    fn submit(
        &mut self,
        py: Python<'_>,
        logits: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let logits = logits.as_slice()?;
        let values = values.as_slice()?;
        if values.len() != self.batch {
            return Err(PyValueError::new_err(format!(
                "expected {} values, got {}",
                self.batch,
                values.len()
            )));
        }
        let inner = &mut self.inner;
        py.detach(|| inner.submit(logits, values));
        Ok(())
    }

    /// `next_batch` in compact form: `(bits, scale, legal)` or `None` when done.
    ///
    /// `bits` is `(N, 119)` uint64 and `scale` `(N, 119)` float32: plane p of
    /// row r is bit i of `bits[r, p]` times `scale[r, p]` at square i, exactly
    /// the planes `next_batch` would have returned. `legal` is `(N, W)` int32,
    /// the legal policy indices of each row padded with 0; send back the logits
    /// gathered at those indices with `submit_packed`.
    #[allow(clippy::type_complexity)]
    fn next_batch_packed<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyArray2<u64>>,
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray2<i32>>,
        )>,
    > {
        let (inner, b) = (&mut self.inner, &mut self.packed);
        let n = py.detach(|| inner.next_batch_packed(b));
        self.batch = n;
        if n == 0 {
            return Ok(None);
        }
        let planes = ChessPos::OBS_SHAPE.0;
        let err = |e: ndarray::ShapeError| PyValueError::new_err(e.to_string());
        let b = &self.packed;
        Ok(Some((
            Array2::from_shape_vec((n, planes), b.bits[..n * planes].to_vec())
                .map_err(err)?
                .into_pyarray(py),
            Array2::from_shape_vec((n, planes), b.scale[..n * planes].to_vec())
                .map_err(err)?
                .into_pyarray(py),
            Array2::from_shape_vec((n, b.width), b.legal.clone()).map_err(err)?.into_pyarray(py),
        )))
    }

    /// Feed back a forward for a `next_batch_packed` batch: `compact` is
    /// `(N, W)`, the logits gathered at that batch's `legal`; `values` is `(N,)`.
    fn submit_packed(
        &mut self,
        py: Python<'_>,
        compact: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let compact = compact.as_slice()?;
        let values = values.as_slice()?;
        if values.len() != self.batch || compact.len() != self.batch * self.packed.width {
            return Err(PyValueError::new_err(format!(
                "expected {} rows of width {}, got {} values and {} logits",
                self.batch,
                self.packed.width,
                values.len(),
                compact.len()
            )));
        }
        let (inner, b) = (&mut self.inner, &mut self.packed);
        py.detach(|| inner.submit_packed(b, compact, values));
        Ok(())
    }

    fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    #[getter]
    fn games_completed(&self) -> usize {
        self.inner.games_completed()
    }

    /// Drain finished games as `(obs, policy, z, value_mask, policy_mask)`.
    ///
    /// The policy target is dense over all 4672 slots, which is 18 KB per position
    /// -- large, but it is the shape the loss wants and the buffer is drained every
    /// generation.
    ///
    /// The two masks say which of a position's two targets is trustworthy, and
    /// they are independent of each other.
    ///
    /// `value_mask` is zero for games stopped by the ply limit. Such a game has no
    /// result; calling it a draw would teach the value head an outcome that never
    /// happened. Its policy target is untouched -- the search's opinion of a
    /// position does not depend on how the game later ended.
    ///
    /// `policy_mask` is zero for moves played under playout cap randomization's
    /// cheap budget. A search that shallow is not worth imitating. Its value
    /// target is untouched -- the game result is just as true there, which is
    /// exactly why the cheap moves are worth playing at all.
    fn take_training_data<'py>(&mut self, py: Python<'py>) -> PyResult<TrainingArrays<'py>> {
        let trajectories = self.inner.take_finished();
        let m: usize = trajectories.iter().map(|t| t.samples.len()).sum();

        let mut obs = vec![0.0f32; m * OBS];
        let mut policy = vec![0.0f32; m * 4672];
        let mut z = vec![0.0f32; m];
        let mut mask = vec![0.0f32; m];
        let mut pmask = vec![0.0f32; m];

        let mut i = 0;
        for t in &trajectories {
            let known = if t.decided { 1.0 } else { 0.0 };
            for s in &t.samples {
                s.pos.encode(&mut obs[i * OBS..(i + 1) * OBS]);
                for &(idx, p) in &s.policy {
                    policy[i * 4672 + idx as usize] = p;
                }
                z[i] = s.z;
                mask[i] = known;
                pmask[i] = s.policy_mask;
                i += 1;
            }
        }

        Ok((
            Array4::from_shape_vec((m, 119, 8, 8), obs)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array2::from_shape_vec((m, 4672), policy)
                .map_err(|e| PyValueError::new_err(e.to_string()))?
                .into_pyarray(py),
            Array1::from_vec(z).into_pyarray(py),
            Array1::from_vec(mask).into_pyarray(py),
            Array1::from_vec(pmask).into_pyarray(py),
        ))
    }

    /// Cumulative statistics. Reading these consumes nothing.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (white, black, draws, mean_plies) = self.inner.stats();
        let d = PyDict::new(py);
        d.set_item("games", self.inner.games_completed())?;
        d.set_item("white_wins", white)?;
        d.set_item("black_wins", black)?;
        d.set_item("draws", draws)?;
        d.set_item("mean_plies", mean_plies)?;
        d.set_item("truncated", self.inner.truncated())?;
        d.set_item("evaluations", self.inner.evaluations())?;
        Ok(d)
    }
}

// ---------------------------------------------------------------------------
// Batched search over arbitrary positions
// ---------------------------------------------------------------------------

/// Evaluations kept by position from one search to the next
/// (`az_core::mcts::EvalCache`): hand the same one to every `ChessSearch` of
/// a game, under PUCT. `capacity` is in positions; the oldest are dropped.
#[pyclass(name = "EvalCache", module = "chessbot_core")]
pub struct PyEvalCache {
    inner: SharedEvalCache,
}

#[pymethods]
impl PyEvalCache {
    #[new]
    #[pyo3(signature = (capacity=1_000_000))]
    fn new(capacity: usize) -> Self {
        Self { inner: EvalCache::shared(capacity) }
    }

    fn __len__(&self) -> usize {
        self.inner.lock().unwrap().len()
    }

    fn clear(&self) {
        self.inner.lock().unwrap().clear();
    }

    /// `(lookups, hits)` since the cache was made: leaves looked up, and
    /// how many of them were found.
    fn stats(&self) -> (u64, u64) {
        let c = self.inner.lock().unwrap();
        (c.lookups, c.hits)
    }
}

#[pyclass(name = "ChessSearch", module = "chessbot_core")]
pub struct PyChessSearch {
    searches: Vec<Search<ChessPos>>,
    obs: Vec<f32>,
    /// `(search, leaves)` for each search with rows in the current batch.
    batch_idx: Vec<(usize, usize)>,
    /// Leaves one search may put in a batch.
    leaves: usize,
    /// One leaf at a time through `prepare` and `apply`. With a cache a
    /// search is driven in batches whatever their size: that is where the
    /// cache is read.
    single: bool,
    /// Leaves one root move may have waiting at once.
    per_move: usize,
    /// The compact bridge's buffers (`next_batch_packed`): one mask and one
    /// scale per plane.
    bits: Vec<u64>,
    scale: Vec<f32>,
    flat: Vec<i32>,
    /// Batches handed out by `next_batch_packed` and not yet answered,
    /// oldest first. Under PUCT a batch may go out while others are.
    out: VecDeque<PackedMeta>,
}

/// What `submit_packed` needs to know about a batch that is out.
struct PackedMeta {
    /// `(search, leaves)` for each search with rows in the batch.
    idx: Vec<(usize, usize)>,
    /// The batch's rows are `width` wide, of which the first `lens[row]`
    /// are that position's legal moves.
    lens: Vec<u16>,
    width: usize,
}

impl PyChessSearch {
    /// Hand the rows of a batch to the searches they came from.
    fn apply_rows(&mut self, idx: &[(usize, usize)], logits: &[f32], values: &[f32]) {
        let mut row = 0;
        for &(i, k) in idx {
            let (l, v) = (&logits[row * 4672..(row + k) * 4672], &values[row..row + k]);
            if self.single {
                self.searches[i].apply(l, v[0]);
            } else {
                self.searches[i].apply_batch(l, v);
            }
            row += k;
        }
    }
}

#[pymethods]
impl PyChessSearch {
    /// One independent search per position, all sharing the network batches.
    ///
    /// `leaves` is how many positions one search may put in a batch. Above 1
    /// a search hands out one leaf per root contender at a time, which gives
    /// the same result as one at a time (`az_core::mcts`, "Many leaves per
    /// network call") in far fewer network calls.
    ///
    /// `per_move` above 1 lets one root move have that many leaves waiting,
    /// which fills the batches of the late phases, where few moves are left.
    /// That is a wider search than the one-leaf search, not the same one.
    #[new]
    ///
    /// `c_visit` and `c_scale` are the constants of the sigma transform
    /// (`az_core::mcts::Config`); `None` keeps the defaults.
    ///
    /// `puct=True` steers by PUCT instead (`az_core::mcts::Puct`), with
    /// `cpuct`, `fpu_reduction` and `policy_temperature` to override its
    /// defaults. `max_considered`, `root_noise` and `per_move` are then not
    /// read; `leaves` still sizes the network calls.
    ///
    /// `cache` keeps evaluations by position and is read under PUCT only.
    /// A leaf found there is expanded without a network call and counts as
    /// a simulation.
    ///
    /// `tree_threads` is how many threads gather a batch and take in its
    /// results, under PUCT with `leaves` above 1 or a cache
    /// (`az_core::mcts::Search::set_tree_threads`). 1 is the walk that runs
    /// one simulation after another. 2 or more is the level walk, which
    /// hands a batch's visits down the tree level by level: another search
    /// than the first at equal settings, and the same one for every thread
    /// count. `level_walk=True` asks for that walk whatever the count, so
    /// with `tree_threads=1` it runs on the calling thread alone; `False`
    /// keeps the old walk.
    ///
    /// `collisions` is how many simulations of a call may run into leaves
    /// that are waiting before the call goes out as it is, as a percentage
    /// of `leaves`, from 1 to 100 (`az_core::mcts::Search::set_collisions`).
    /// Under PUCT; 25 is what it always was.
    #[pyo3(signature = (positions, sims=32, max_considered=16, seed=0, root_noise=true, leaves=1, per_move=1, c_visit=None, c_scale=None, puct=false, cpuct=None, fpu_reduction=None, policy_temperature=None, cache=None, tree_threads=1, level_walk=None, collisions=25))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        positions: Vec<PyPosition>,
        sims: u32,
        max_considered: usize,
        seed: u64,
        root_noise: bool,
        leaves: usize,
        per_move: usize,
        c_visit: Option<f32>,
        c_scale: Option<f32>,
        puct: bool,
        cpuct: Option<f32>,
        fpu_reduction: Option<f32>,
        policy_temperature: Option<f32>,
        cache: Option<PyRef<'_, PyEvalCache>>,
        tree_threads: usize,
        level_walk: Option<bool>,
        collisions: u32,
    ) -> Self {
        let base = Config::default();
        let rule = Puct::default();
        let cfg = Config {
            sims,
            max_considered,
            root_noise,
            c_visit: c_visit.unwrap_or(base.c_visit),
            c_scale: c_scale.unwrap_or(base.c_scale),
            puct: puct.then(|| Puct {
                cpuct: cpuct.unwrap_or(rule.cpuct),
                fpu_reduction: fpu_reduction.unwrap_or(rule.fpu_reduction),
                policy_temperature: policy_temperature.unwrap_or(rule.policy_temperature),
                ..rule
            }),
        };
        let mut rng = Rng::new(seed);
        let cache = cache.filter(|_| puct).map(|c| c.inner.clone());
        let searches = positions
            .into_iter()
            .map(|p| {
                let mut s = Search::new(p.inner, cfg, &mut rng);
                if let Some(c) = &cache {
                    s.set_cache(c.clone());
                }
                if puct && level_walk.unwrap_or(tree_threads > 1) {
                    s.set_level_walk(tree_threads);
                }
                s.set_collisions(collisions);
                s
            })
            .collect();
        Self {
            searches,
            obs: Vec::new(),
            batch_idx: Vec::new(),
            leaves: leaves.max(1),
            single: leaves <= 1 && cache.is_none(),
            per_move: per_move.max(1),
            bits: Vec::new(),
            scale: Vec::new(),
            flat: Vec::new(),
            out: VecDeque::new(),
        }
    }

    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray4<f32>>>> {
        self.obs.clear();
        self.batch_idx.clear();
        let len = obs_len::<ChessPos>();

        for i in 0..self.searches.len() {
            if self.single {
                if self.searches[i].prepare() == Status::NeedsEval {
                    let start = self.obs.len();
                    self.obs.resize(start + len, 0.0);
                    self.searches[i].pending().encode(&mut self.obs[start..]);
                    self.batch_idx.push((i, 1));
                }
                continue;
            }
            let k = self.searches[i].prepare_batch(self.leaves, self.per_move);
            if k > 0 {
                let start = self.obs.len();
                self.obs.resize(start + k * len, 0.0);
                for (j, pos) in self.searches[i].batch_positions().enumerate() {
                    pos.encode(&mut self.obs[start + j * len..start + (j + 1) * len]);
                }
                self.batch_idx.push((i, k));
            }
        }

        let n: usize = self.batch_idx.iter().map(|&(_, k)| k).sum();
        if n == 0 {
            return Ok(None);
        }
        Array4::from_shape_vec((n, 119, 8, 8), self.obs.clone())
            .map(|a| Some(a.into_pyarray(py)))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn submit(
        &mut self,
        logits: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let logits = logits.as_slice()?;
        let values = values.as_slice()?;
        let rows: usize = self.batch_idx.iter().map(|&(_, k)| k).sum();
        if values.len() != rows || logits.len() != rows * 4672 {
            return Err(PyValueError::new_err(format!(
                "expected {rows} rows, got {} values and {} logits",
                values.len(),
                logits.len()
            )));
        }
        let idx = std::mem::take(&mut self.batch_idx);
        self.apply_rows(&idx, logits, values);
        Ok(())
    }

    /// `next_batch` in compact form: `(bits, scale, legal)` or `None` when
    /// every search is done. The layout is `ChessSelfPlay.next_batch_packed`'s:
    /// plane p of row r is bit i of `bits[r, p]` times `scale[r, p]` at square
    /// i, and `legal` is `(N, W)` int32, each row's legal policy indices
    /// padded with 0. Send back the logits gathered at those indices with
    /// `submit_packed`. The search is the same one `next_batch` drives.
    ///
    /// A PUCT search with `leaves` above 1 may be asked for a batch while
    /// earlier ones are out: the tree is then walked while the network
    /// works, counting every leaf that is out as a visit in flight.
    /// `submit_packed` answers the oldest batch. `None` then means only that
    /// nothing can start before a result comes back; the searches are done
    /// when `None` comes back with nothing out (`batches_out`).
    #[allow(clippy::type_complexity)]
    fn next_batch_packed<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<
        Option<(
            Bound<'py, PyArray2<u64>>,
            Bound<'py, PyArray2<f32>>,
            Bound<'py, PyArray2<i32>>,
        )>,
    > {
        let planes = ChessPos::OBS_SHAPE.0;
        // One leaf at a time has one place to wait in: no second batch.
        if self.single && !self.out.is_empty() {
            return Ok(None);
        }
        self.bits.clear();
        self.scale.clear();
        self.flat.clear();
        let mut idx = Vec::new();
        let mut lens: Vec<u16> = Vec::new();

        for i in 0..self.searches.len() {
            let s = &mut self.searches[i];
            let k = if self.single {
                usize::from(s.prepare() == Status::NeedsEval)
            } else {
                s.prepare_batch(self.leaves, self.per_move)
            };
            if k == 0 {
                continue;
            }
            let start = self.bits.len();
            self.bits.resize(start + k * planes, 0);
            self.scale.resize(start + k * planes, 0.0);
            if self.single {
                s.pending().encode_packed(&mut self.bits[start..], &mut self.scale[start..]);
                let before = self.flat.len();
                s.pending_policy_indices(&mut self.flat);
                lens.push((self.flat.len() - before) as u16);
            } else if s.level_walk() {
                // The same rows, written on the tree threads.
                s.batch_packed(&mut self.bits[start..], &mut self.scale[start..], &mut self.flat, &mut lens);
            } else {
                for (j, pos) in s.batch_positions().enumerate() {
                    let r = start + j * planes..start + (j + 1) * planes;
                    pos.encode_packed(&mut self.bits[r.clone()], &mut self.scale[r]);
                }
                s.batch_policy_indices(&mut self.flat, &mut lens);
            }
            idx.push((i, k));
        }

        let n = lens.len();
        if n == 0 {
            return Ok(None);
        }
        let width = lens.iter().copied().max().unwrap_or(0).max(1) as usize;
        let mut legal = vec![0i32; n * width];
        let mut src = 0;
        for (r, &len) in lens.iter().enumerate() {
            let len = len as usize;
            legal[r * width..r * width + len].copy_from_slice(&self.flat[src..src + len]);
            src += len;
        }
        let err = |e: ndarray::ShapeError| PyValueError::new_err(e.to_string());
        let arrays = (
            Array2::from_shape_vec((n, planes), self.bits.clone()).map_err(err)?.into_pyarray(py),
            Array2::from_shape_vec((n, planes), self.scale.clone()).map_err(err)?.into_pyarray(py),
            Array2::from_shape_vec((n, width), legal).map_err(err)?.into_pyarray(py),
        );
        self.out.push_back(PackedMeta { idx, lens, width });
        Ok(Some(arrays))
    }

    /// Keep the tree under `moves` as the tree of the position they lead
    /// to, and search that on to `sims` simulations
    /// (`az_core::mcts::Search::advance`). `moves` are UCI strings from the
    /// position searched, as `moves` returns them: in a game, the move
    /// played and the reply. For a search of one position, under PUCT.
    ///
    /// Returns the simulations kept, which count against `sims`: 300 kept
    /// and `sims=800` is 500 more. `None`, with the search as it was, when
    /// there is no tree to keep: a move that was never searched or is not
    /// legal, a position that ends the game, a batch still out. Build a new
    /// search then.
    fn advance(&mut self, moves: Vec<String>, sims: u32) -> Option<u32> {
        // Everything else held here is per batch or, like `leaves`, holds
        // for the next position as it did for the last.
        if self.searches.len() != 1 || !self.out.is_empty() || !self.batch_idx.is_empty() {
            return None;
        }
        let search = &mut self.searches[0];
        let mut pos = search.root().clone();
        let mut line = Vec::with_capacity(moves.len());
        for uci in &moves {
            let mv = uci.parse::<UciMove>().ok()?.to_move(pos.inner()).ok()?;
            pos.play(mv);
            line.push(mv);
        }
        search.advance(&line, sims).then(|| search.simulations())
    }

    /// Batches handed out by `next_batch_packed` and not yet answered.
    fn batches_out(&self) -> usize {
        self.out.len()
    }

    /// Threads that gather a batch; 1 for the one-at-a-time walk.
    #[getter]
    fn tree_threads(&self) -> usize {
        self.searches.first().map_or(1, |s| s.tree_threads())
    }

    /// The share of a call's leaves that may collide before it goes out, in
    /// percent.
    #[getter]
    fn collisions(&self) -> u32 {
        self.searches.first().map_or(25, |s| s.collisions())
    }

    /// Whether batches are gathered by the level walk.
    #[getter]
    fn level_walk(&self) -> bool {
        self.searches.first().is_some_and(|s| s.level_walk())
    }

    /// Each search's whole tree as one number: every count and value in it
    /// to the bit, the leaves out and the visits in flight
    /// (`az_core::mcts::Search::tree_digest`). Two searches that give the
    /// same numbers call after call did the same thing.
    fn tree_digest(&self) -> Vec<u64> {
        self.searches.iter().map(|s| s.tree_digest()).collect()
    }

    /// True when a search has no batch out and is not done. With a cache
    /// that is what `None` from `next_batch` or `next_batch_packed` can
    /// mean: every leaf the call reached was in the cache and it came back
    /// to give the caller a turn. Ask for the next batch again.
    fn resting(&self) -> bool {
        !self.single && self.searches.iter().any(|s| !s.is_complete() && s.batches_out() == 0)
    }

    /// Feed back a forward for the oldest `next_batch_packed` batch still
    /// out: `compact` is `(N, W)`, the logits gathered at that batch's
    /// `legal`; `values` is `(N,)`.
    fn submit_packed(
        &mut self,
        compact: PyReadonlyArray2<f32>,
        values: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let compact = compact.as_slice()?;
        let values = values.as_slice()?;
        let Some(meta) = self.out.front() else {
            return Err(PyValueError::new_err("no batch is out"));
        };
        let (rows, width) = (meta.lens.len(), meta.width);
        if values.len() != rows || compact.len() != rows * width {
            return Err(PyValueError::new_err(format!(
                "expected {rows} rows of width {width}, got {} values and {} logits",
                values.len(),
                compact.len()
            )));
        }
        let meta = self.out.pop_front().expect("checked above");
        // The rows are already each position's logits in its own move order,
        // which is all the search reads.
        let mut row = 0;
        for &(i, k) in &meta.idx {
            let (l, v) = (&compact[row * width..(row + k) * width], &values[row..row + k]);
            if self.single {
                self.searches[i].apply_legal(&l[..meta.lens[row] as usize], v[0]);
            } else {
                self.searches[i].apply_batch_legal(l, width, v);
            }
            row += k;
        }
        Ok(())
    }

    /// Best move per position as UCI, in the order they were given.
    fn moves(&self) -> Vec<String> {
        self.searches
            .iter()
            .map(|s| UciMove::from_standard(s.result().0).to_string())
            .collect()
    }

    /// Root value estimates after search, from each root mover's perspective.
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let v: Vec<f32> = self.searches.iter().map(|s| s.root_value()).collect();
        Array1::from_vec(v).into_pyarray(py)
    }

    /// Results the rules guarantee at each root: `"win"`, `"loss"`, `"draw"`, or
    /// `None` where the search proved nothing.
    ///
    /// A UCI engine should report these as mate scores rather than as an
    /// evaluation -- they are certainties, not estimates.
    fn proven(&self) -> Vec<Option<&'static str>> {
        self.searches
            .iter()
            .map(|s| s.proven().map(outcome_str))
            .collect()
    }

    /// Per-root-move detail for the first position, ordered best first.
    ///
    /// Each entry is `(uci, improved_policy, visits, q, proven)`. A GUI turns
    /// these into `info multipv` lines, which is how a person gets to see what
    /// the search thought of every move rather than only the one it played.
    fn root_detail(&self) -> Vec<RootMoveRow> {
        if self.searches.is_empty() {
            return Vec::new();
        }
        self.searches[0]
            .root_detail()
            .into_iter()
            .map(|(mv, p, prior, visits, q, proven)| {
                (
                    UciMove::from_standard(mv).to_string(),
                    p,
                    prior,
                    visits,
                    q,
                    proven.map(outcome_str),
                )
            })
            .collect()
    }

    /// Visits of every root move, per position, as `(uci, visits)`.
    ///
    /// A move's share of the visits is the policy target a search gives its
    /// position, so this labels many positions from one search object.
    fn root_visits(&self) -> Vec<Vec<(String, u32)>> {
        self.searches
            .iter()
            .map(|s| {
                s.root_detail()
                    .into_iter()
                    .map(|(mv, _, _, visits, _, _)| {
                        (UciMove::from_standard(mv).to_string(), visits)
                    })
                    .collect()
            })
            .collect()
    }

    /// Simulations actually spent, per position.
    fn simulations(&self) -> Vec<u32> {
        self.searches.iter().map(|s| s.simulations()).collect()
    }

    /// Tree nodes allocated, per position -- the closest thing to a node count
    /// that UCI's `info nodes` expects.
    fn nodes(&self) -> Vec<usize> {
        self.searches.iter().map(|s| s.nodes_allocated()).collect()
    }
}
