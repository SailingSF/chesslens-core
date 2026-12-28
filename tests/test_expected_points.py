"""
Tests for the Expected Points classification system.

Covers:
  - Sigmoid WDL provider (boundary, Elo scaling, mate handling, large evals)
  - Stockfish native WDL provider
  - Provider auto-selection
  - EP-based move classification thresholds
  - Brilliant / Great / Miss detection
  - Integration with ContextAssembler
"""

import chess
import pytest

from analysis.context import AssembledContext, ContextAssembler
from analysis.expected_points import (
    SigmoidWDLProvider,
    StockfishNativeWDLProvider,
    classify_ep_loss,
    draw_sensitivity_factor,
    pv_end_win_pct,
    resolve_provider,
)
from chess_engine.service import PVEndEval
from analysis.special_moves import (
    _material_balance,
    detect_brilliant,
    detect_great,
    detect_miss,
    is_piece_sacrifice,
)
from tests._engine_result_helpers import make_result, make_result_with_wdl
from chess_engine.service import CandidateMove, EngineResult
from config.classification import ClassificationConfig


# ===========================================================================
# Sigmoid WDL Provider
# ===========================================================================

class TestSigmoidProvider:
    def test_zero_cp_gives_half(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(cp=0) == pytest.approx(0.5, abs=1e-6)

    def test_zero_cp_with_elo_gives_half(self):
        """cp=0 should give 0.5 regardless of Elo."""
        provider = SigmoidWDLProvider()
        for elo in [800, 1500, 2200, 2800]:
            assert provider.get_win_pct(cp=0, elo=elo) == pytest.approx(0.5, abs=1e-6)

    def test_positive_cp_above_half(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(cp=100) > 0.5

    def test_negative_cp_below_half(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(cp=-100) < 0.5

    def test_symmetry(self):
        """win_pct(+X) + win_pct(-X) should equal 1.0."""
        provider = SigmoidWDLProvider()
        for cp in [50, 100, 200, 500]:
            total = provider.get_win_pct(cp=cp) + provider.get_win_pct(cp=-cp)
            assert total == pytest.approx(1.0, abs=1e-6)

    def test_mate_winning(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(mate_in=1) == 1.0
        assert provider.get_win_pct(mate_in=5) == 1.0

    def test_mate_losing(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(mate_in=-1) == 0.0
        assert provider.get_win_pct(mate_in=-3) == 0.0

    def test_mate_overrides_cp(self):
        """Mate takes priority even if cp is also provided."""
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(cp=-500, mate_in=2) == 1.0

    def test_none_cp_returns_none(self):
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct() is None

    def test_large_eval_stability(self):
        """Very large evals should not cause overflow."""
        provider = SigmoidWDLProvider()
        assert provider.get_win_pct(cp=5000) == pytest.approx(1.0, abs=0.01)
        assert provider.get_win_pct(cp=-5000) == pytest.approx(0.0, abs=0.01)

    def test_elo_scaling_curve_shape(self):
        """Steepness rises with Elo from `floor` to `floor + range`, halfway at
        the midpoint. Uses its own config: the shipped values are retuned
        against chess.com data, and the corpus test guards those."""
        provider = SigmoidWDLProvider(ClassificationConfig(
            elo_scale_floor=0.8, elo_scale_range=0.4,
            elo_scale_steepness=0.01, elo_scale_midpoint=1600,
        ))
        assert provider._elo_scaling_factor(0) == pytest.approx(0.8, abs=1e-3)
        assert provider._elo_scaling_factor(1600) == pytest.approx(1.0)
        assert provider._elo_scaling_factor(3200) == pytest.approx(1.2, abs=1e-3)

    def test_no_elo_uses_base_curve(self):
        """Without Elo, scaling factor should be 1.0 (base curve)."""
        provider = SigmoidWDLProvider()
        assert provider._elo_scaling_factor(None) == 1.0


# ===========================================================================
# Stockfish Native WDL Provider
# ===========================================================================

class TestNativeWDLProvider:
    def test_basic_win_pct(self):
        provider = StockfishNativeWDLProvider()
        # wdl_win=650, wdl_draw=200, wdl_loss=150 → (650 + 100) / 1000 = 0.75
        wp = provider.get_win_pct(wdl_win=650, wdl_draw=200, wdl_loss=150)
        assert wp == pytest.approx(0.75)

    def test_pure_win(self):
        provider = StockfishNativeWDLProvider()
        wp = provider.get_win_pct(wdl_win=1000, wdl_draw=0, wdl_loss=0)
        assert wp == pytest.approx(1.0)

    def test_pure_loss(self):
        provider = StockfishNativeWDLProvider()
        wp = provider.get_win_pct(wdl_win=0, wdl_draw=0, wdl_loss=1000)
        assert wp == pytest.approx(0.0)

    def test_pure_draw(self):
        provider = StockfishNativeWDLProvider()
        wp = provider.get_win_pct(wdl_win=0, wdl_draw=1000, wdl_loss=0)
        assert wp == pytest.approx(0.5)

    def test_mate_overrides_wdl(self):
        provider = StockfishNativeWDLProvider()
        assert provider.get_win_pct(mate_in=3, wdl_win=0, wdl_draw=0, wdl_loss=1000) == 1.0
        assert provider.get_win_pct(mate_in=-3, wdl_win=1000, wdl_draw=0, wdl_loss=0) == 0.0

    def test_missing_wdl_returns_none(self):
        provider = StockfishNativeWDLProvider()
        assert provider.get_win_pct(cp=100) is None
        assert provider.get_win_pct(wdl_win=500) is None  # missing draw


# ===========================================================================
# Provider Auto-Selection
# ===========================================================================

class TestResolveProvider:
    def test_elo_forces_sigmoid_even_with_wdl(self):
        """Native WDL is engine-vs-engine, so rated games use the human curve."""
        result = make_result_with_wdl([(100, None, 600, 300, 100)])
        assert isinstance(resolve_provider(result, player_elo=1500), SigmoidWDLProvider)

    def test_selects_native_when_wdl_present(self):
        result = make_result_with_wdl([(100, None, 600, 300, 100)])
        provider = resolve_provider(result)
        assert isinstance(provider, StockfishNativeWDLProvider)

    def test_selects_sigmoid_when_no_wdl(self):
        result = make_result([(100, None)])
        provider = resolve_provider(result)
        assert isinstance(provider, SigmoidWDLProvider)

    def test_selects_sigmoid_when_partial_wdl(self):
        """If only some WDL fields are present, fall back to sigmoid."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[CandidateMove(
                move=moves[0], score_cp=100, mate_in=None, pv=[moves[0]],
                wdl_win=600, wdl_draw=None, wdl_loss=None,
            )],
        )
        provider = resolve_provider(result)
        assert isinstance(provider, SigmoidWDLProvider)


# ===========================================================================
# EP-Based Classification
# ===========================================================================

class TestClassifyEPLoss:
    def test_best(self):
        assert classify_ep_loss(0.0) == "best"

    def test_excellent(self):
        assert classify_ep_loss(0.01) == "excellent"
        assert classify_ep_loss(0.015) == "excellent"

    def test_good(self):
        assert classify_ep_loss(0.03) == "good"
        assert classify_ep_loss(0.05) == "good"

    def test_inaccuracy(self):
        assert classify_ep_loss(0.06) == "inaccuracy"
        assert classify_ep_loss(0.069) == "inaccuracy"

    def test_mistake(self):
        assert classify_ep_loss(0.15) == "mistake"
        assert classify_ep_loss(0.19) == "mistake"
        assert classify_ep_loss(0.20) == "blunder"

    def test_blunder(self):
        assert classify_ep_loss(0.22) == "blunder"
        assert classify_ep_loss(0.50) == "blunder"
        assert classify_ep_loss(1.0) == "blunder"

    def test_none(self):
        assert classify_ep_loss(None) == "unknown"

    def test_custom_config(self):
        config = ClassificationConfig(ep_excellent=0.05, ep_good=0.10)
        assert classify_ep_loss(0.04, config) == "excellent"
        assert classify_ep_loss(0.07, config) == "good"


# ===========================================================================
# EP Classification — Context-Aware Scenarios (PRD User Stories)
# ===========================================================================

class TestEPContextAware:
    def test_large_cp_loss_in_winning_position_not_blunder(self):
        """US-1: 300cp loss in +25.00 position should be best/excellent, not blunder."""
        provider = SigmoidWDLProvider()
        # +2500cp → win_pct very close to 1.0
        wp_before = provider.get_win_pct(cp=2500)
        # +2200cp → still very close to 1.0
        wp_after = provider.get_win_pct(cp=2200)
        ep_loss = wp_before - wp_after
        label = classify_ep_loss(ep_loss)
        assert label in ("best", "excellent")

    def test_small_cp_loss_in_balanced_position_is_significant(self):
        """US-1: 60cp loss in a balanced position should be inaccuracy or worse."""
        provider = SigmoidWDLProvider()
        wp_before = provider.get_win_pct(cp=30)
        wp_after = provider.get_win_pct(cp=-30)
        ep_loss = wp_before - wp_after
        label = classify_ep_loss(ep_loss)
        assert label == "inaccuracy"

    def test_elo_800_advantage_less_winning(self):
        """US-2: +150cp at Elo 800 should be less winning than at Elo 2200."""
        provider = SigmoidWDLProvider()
        wp_800 = provider.get_win_pct(cp=150, elo=800)
        wp_2200 = provider.get_win_pct(cp=150, elo=2200)
        assert wp_2200 > wp_800
        # The same edge is modest for a beginner and clearly winning for an expert.
        assert 0.5 < wp_800 < 0.65 < wp_2200 < 0.8


# ===========================================================================
# Special Moves — Brilliant
# ===========================================================================

def _mirror(move: chess.Move) -> chess.Move:
    return chess.Move(
        chess.square_mirror(move.from_square), chess.square_mirror(move.to_square), move.promotion,
    )


class TestPieceSacrifice:
    """`is_piece_sacrifice` on positions from real games chess.com has reviewed."""

    @pytest.mark.parametrize("fen,san", [
        pytest.param("r2qkb1r/pp2pppp/2p2n2/8/2BP2b1/2N2N2/PPP3PP/R2QK2R w KQkq - 0 9", "Bxf7+",
                     id="takes a pawn with a bishop"),
        pytest.param("r4rk1/pb3pp1/1p2p2p/3qN2n/3P2Q1/3B4/PP3PPP/3R1RK1 b - - 3 18", "Nf4",
                     id="moves a knight to an attacked square"),
        pytest.param("2rq1rk1/3b2bR/3pp1p1/1p2P3/8/1pN2P2/PPPQ2P1/2K4R w - - 0 20", "Rxg7+",
                     id="gives a rook for a bishop"),
        pytest.param("5r1k/pp4p1/8/2Pp4/4p1b1/2P2qP1/PPQR1P1P/R5K1 w - - 0 33", "Qd1",
                     id="offers the queen"),
        pytest.param("4rk1r/ppq1n1pp/2nbppb1/3pN3/3P1PP1/2PB4/PP1NQB1P/2R2RK1 w - - 0 16", "Bg3",
                     id="ignores the threat to another piece"),
    ])
    def test_sacrifice(self, fen, san):
        board = chess.Board(fen)
        move = board.parse_san(san)
        assert is_piece_sacrifice(board, move) is True
        assert is_piece_sacrifice(board.mirror(), _mirror(move)) is True

    @pytest.mark.parametrize("fen,san", [
        pytest.param(chess.STARTING_FEN, "e4", id="nothing offered"),
        pytest.param("2k4r/p2r1p2/bp1p3p/2p1p1b1/2P1P1Q1/3P4/PP1N1PPP/2R2RK1 w - - 1 20", "Nf3",
                     id="rook loosened as a side effect"),
        pytest.param("8/2R3pp/5pk1/8/P7/7P/1rpK2P1/8 b - - 1 41", "c1=Q+",
                     id="wins the value straight back"),
        pytest.param("2kr2n1/1p6/p1q1ppb1/3Nn3/4P3/P1R3BR/1PP3P1/2K2B2 b - - 1 25", "exd5",
                     id="queen was lost anyway"),
        pytest.param("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "exd5",
                     id="only a pawn"),
    ])
    def test_not_a_sacrifice(self, fen, san):
        board = chess.Board(fen)
        move = board.parse_san(san)
        assert is_piece_sacrifice(board, move) is False
        assert is_piece_sacrifice(board.mirror(), _mirror(move)) is False

    def test_leaving_the_same_piece_again_is_not_a_new_sacrifice(self):
        """chess.com calls hxg6 brilliant for ignoring the threat to the b3 bishop,
        and e5 merely best: Black has just declined to take it."""
        board = chess.Board("2rq1rk1/3bpp1p/3p1bp1/1p5P/p3P3/1BN2P2/PPPQ2P1/2KR3R w - - 0 16")
        assert is_piece_sacrifice(board, board.parse_san("hxg6")) is True
        board.push_san("hxg6")
        board.push_san("e6")
        assert is_piece_sacrifice(board, board.parse_san("e5")) is False


class TestBrilliantDetection:
    """The conditions `detect_brilliant` puts on a genuine sacrifice."""

    BOARD = chess.Board("r2qkb1r/pp2pppp/2p2n2/8/2BP2b1/2N2N2/PPP3PP/R2QK2R w KQkq - 0 9")

    def _detect(self, **overrides):
        board = overrides.get("board", self.BOARD)
        other = next(iter(board.legal_moves))
        alt_cp, alt_mate = overrides.pop("alternative", (50, None))
        args = dict(
            board=board, move=self.BOARD.parse_san("Bxf7+"), ep_loss=0.0, win_pct_after=0.60,
            rank=1, played_mate_in=None,
            alternative=CandidateMove(move=other, score_cp=alt_cp, mate_in=alt_mate, pv=[other]),
        )
        return detect_brilliant(**{**args, **overrides})

    @pytest.mark.parametrize("overrides,expected", [
        pytest.param({}, True, id="sound sacrifice"),
        pytest.param({"move": chess.Move.from_uci("e1g1")}, False, id="no sacrifice"),
        pytest.param({"ep_loss": 0.03}, False, id="not nearly best"),
        pytest.param({"rank": 2}, True, id="second choice"),
        pytest.param({"rank": 3}, False, id="third choice"),
        pytest.param({"win_pct_after": 0.45}, False, id="worse afterwards"),
        pytest.param({"alternative": (460, None)}, False, id="winning without it"),
        pytest.param({"alternative": (460, None), "played_mate_in": 4}, True, id="but it mates"),
        pytest.param({"alternative": (None, 6), "played_mate_in": 4}, False, id="both mate"),
        pytest.param({"alternative": (None, -3)}, True, id="everything else gets mated"),
    ])
    def test_conditions(self, overrides, expected):
        assert self._detect(**overrides) is expected

    def test_scores_are_read_from_blacks_side(self):
        black = dict(board=self.BOARD.mirror(), move=chess.Move.from_uci("c5f2"))
        assert self._detect(**black, win_pct_after=0.40, alternative=(-50, None)) is True
        assert self._detect(**black, win_pct_after=0.60, alternative=(-50, None)) is False
        assert self._detect(**black, win_pct_after=0.40, alternative=(-460, None)) is False
        assert self._detect(
            **black, win_pct_after=0.0, alternative=(-460, None), played_mate_in=-4,
        ) is True

    def test_config_thresholds_are_used(self):
        strict = ClassificationConfig(brilliant_max_alternative_cp=40)
        assert self._detect(config=strict) is False


@pytest.mark.parametrize("fen,elo,scores", [
    # Positions and SF16.1 1M-node scores (white-POV) of moves chess.com calls brilliant.
    ("2rq1rk1/3b2bR/3pp1p1/1p2P3/8/1pN2P2/PPPQ2P1/2K4R w - - 0 20", 2351,
     [("Rxg7+", None, 7), ("Rh8+", 0, None), ("axb3", -33, None)]),
    ("4rk1r/ppq1n1pp/2nbppb1/3pN3/3P1PP1/2PB4/PP1NQB1P/2R2RK1 w - - 0 16", 2043,
     [("Bg3", 47, None), ("Rce1", 41, None), ("Bxg6", 28, None)]),
    ("r1b2rk1/p2n1ppp/2p1p3/bp1pP3/3P2nq/PBN3NP/1PP2PP1/R1BQK2R b KQ - 0 12", 1184,
     [("Nxf2", -220, None), ("Ngxe5", -105, None), ("Nh6", -32, None)]),
])
def test_real_sacrifices_are_labelled_brilliant(fen, elo, scores):
    board = chess.Board(fen)
    candidates = []
    for san, cp, mate in scores:
        move = board.parse_san(san)
        candidates.append(CandidateMove(move=move, score_cp=cp, mate_in=mate, pv=[move]))
    result = EngineResult(fen=fen, depth=20, candidates=candidates)

    context = ContextAssembler().assemble(board, result, candidates[0].move, player_elo=elo)
    assert context.cp_loss_label == "brilliant"


def test_real_queen_sacrifice_is_brilliant():
    """Made-up score: the move is legal, so the material is still on the board after it."""
    board = chess.Board("6k1/5ppp/8/8/8/3Q4/5PPP/6K1 w - - 0 1")
    sac = board.parse_san("Qxh7+")
    pv = [sac, chess.Move.from_uci("g8h7")]
    result = EngineResult(fen=board.fen(), depth=20, candidates=[
        CandidateMove(move=sac, score_cp=250, mate_in=None, pv=pv),
    ])
    assert ContextAssembler().assemble(board, result, sac).cp_loss_label == "brilliant"


# ===========================================================================
# Special Moves — Great
# ===========================================================================

class TestGreatMoveDetection:
    def _make_prev_context(self, ep_loss: float) -> AssembledContext:
        board = chess.Board()
        move = list(board.legal_moves)[0]
        return AssembledContext(
            fen=board.fen(),
            played_move=move,
            played_move_san="e4",
            best_move=move,
            best_move_san="e4",
            best_move_cp=30,
            mate_in=None,
            played_move_cp_loss=0,
            cp_loss_label="best",
            pv_san=["e4"],
            ep_loss=ep_loss,
        )

    def test_seizing_move(self):
        """Large candidate gap in a balanced position → great via Trigger A."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        candidates = [
            CandidateMove(move=moves[0], score_cp=300, mate_in=None, pv=[moves[0]]),
            CandidateMove(move=moves[1], score_cp=0, mate_in=None, pv=[moves[1]]),
        ]

        result = detect_great(
            ep_loss=0.0,
            win_pct_before=0.50,
            win_pct_after=0.75,
            candidates=candidates,
            provider=provider,
            elo=2000,
            is_engine_top=True,
            candidate_gap_cp=300,
        )
        assert result is True

    def test_only_move(self):
        """Only one candidate within 0.05 EP of best → great move."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)

        # Best move: +200cp, second: -300cp (huge gap)
        candidates = [
            CandidateMove(move=moves[0], score_cp=200, mate_in=None, pv=[moves[0]]),
            CandidateMove(move=moves[1], score_cp=-300, mate_in=None, pv=[moves[1]]),
            CandidateMove(move=moves[2], score_cp=-400, mate_in=None, pv=[moves[2]]),
        ]

        result = detect_great(
            ep_loss=0.0,
            win_pct_before=0.50,
            win_pct_after=0.50,  # doesn't matter for only-move check
            candidates=candidates,
            provider=provider,
            elo=1500,
            is_engine_top=True,
            candidate_gap_cp=500,
        )
        assert result is True

    def test_not_great_when_ep_loss_high(self):
        """Even a turning-move position doesn't qualify if ep_loss > tolerance."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        candidates = [
            CandidateMove(move=moves[0], score_cp=100, mate_in=None, pv=[moves[0]]),
        ]

        result = detect_great(
            ep_loss=0.05,  # too much EP lost
            win_pct_before=0.25,
            win_pct_after=0.55,
            candidates=candidates,
            provider=provider,
            elo=2000,
        )
        assert result is False

    def test_great_respects_configured_win_pct_filter(self):
        """Great should obey the configured pre-move win-probability filter."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        candidates = [
            CandidateMove(move=moves[0], score_cp=300, mate_in=None, pv=[moves[0]]),
            CandidateMove(move=moves[1], score_cp=0, mate_in=None, pv=[moves[1]]),
        ]
        config = ClassificationConfig(great_max_win_pct_before=0.80)

        result = detect_great(
            ep_loss=0.0,
            win_pct_before=0.85,
            win_pct_after=0.92,
            candidates=candidates,
            provider=provider,
            board=board,
            move=moves[0],
            elo=1500,
            config=config,
            is_engine_top=True,
            candidate_gap_cp=300,
        )
        assert result is False

    def test_great_normalizes_white_pov_for_black_moves(self):
        """Black great-move thresholds should use black's perspective, not white's."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        board.push(chess.Move.from_uci("e2e4"))
        moves = list(board.legal_moves)

        # white POV win_pct_before=0.75 means black is losing (0.25 from black's
        # view), which falls inside great_min_win_pct_before..great_max_win_pct_before
        # (0.15..0.82) from black's POV. With a 300cp gap this trips Trigger A.
        result = detect_great(
            ep_loss=0.0,
            win_pct_before=0.75,
            win_pct_after=0.45,
            candidates=[
                CandidateMove(move=moves[0], score_cp=-100, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=200, mate_in=None, pv=[moves[1]]),
            ],
            provider=provider,
            board=board,
            move=moves[0],
            elo=2000,
            is_engine_top=True,
            candidate_gap_cp=300,
        )
        assert result is True

    def test_great_respects_configured_capitalization_gap_scale(self):
        """Capitalization gap threshold should come from config, not hard-coded half-gap."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        config = ClassificationConfig(
            great_min_candidate_gap_cp=200,
            great_capitalization_gap_scale=0.40,
        )

        result = detect_great(
            ep_loss=0.0,
            win_pct_before=0.50,
            win_pct_after=0.65,
            candidates=[
                CandidateMove(move=moves[0], score_cp=100, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=10, mate_in=None, pv=[moves[1]]),
            ],
            provider=provider,
            board=board,
            move=moves[0],
            elo=1500,
            config=config,
            prev_context=self._make_prev_context(0.10),
            is_engine_top=True,
            candidate_gap_cp=90,
        )
        assert result is True


    # Opponent erred last move; a strong reply that isn't the only move.
    def _detect(self, **overrides):
        board = chess.Board()
        moves = list(board.legal_moves)
        args = dict(
            ep_loss=0.0, win_pct_before=0.50, win_pct_after=0.60,
            candidates=[CandidateMove(move=m, score_cp=0, mate_in=None, pv=[m]) for m in moves[:2]],
            provider=SigmoidWDLProvider(), board=board, move=moves[0],
            is_engine_top=True, candidate_gap_cp=300,
        )
        return detect_great(**{**args, **overrides})

    def test_requires_engine_top_move(self):
        assert self._detect() is True
        assert self._detect(is_engine_top=False) is False

    def test_recapture_is_not_great(self):
        board = chess.Board()
        for san in ("e4", "d5", "exd5"):
            board.push_san(san)
        assert self._detect(board=board, move=board.parse_san("Qxd5")) is False
        assert self._detect(board=board, move=board.parse_san("Nf6")) is True

    def test_forced_check_response_is_not_great(self):
        few = chess.Board("k7/8/8/8/8/3B4/6PP/r6K w - - 0 1")  # Bf1 or Bb1 only
        assert few.is_check() and few.legal_moves.count() <= 3
        assert self._detect(board=few, move=few.parse_san("Bf1")) is False
        many = chess.Board("k7/8/8/8/8/3BR3/8/r6K w - - 0 1")
        assert many.is_check() and many.legal_moves.count() > 3
        assert self._detect(board=many, move=many.parse_san("Bf1")) is True

    def test_punishing_a_blunder_needs_a_smaller_gap(self):
        prev = self._make_prev_context(0.25)
        prev.cp_loss_label = "blunder"
        assert self._detect(candidate_gap_cp=120) is False
        assert self._detect(candidate_gap_cp=120, prev_context=prev) is True

    @pytest.mark.parametrize("side,sign", [(chess.WHITE, 1), (chess.BLACK, -1)])
    def test_finding_mate_is_great_even_when_winning(self, side, sign):
        """Scores are white-POV, so Black's own mate is negative."""
        moves = list(chess.Board().legal_moves)

        def is_great(mate_in, win_pct):
            return self._detect(side=side, win_pct_before=win_pct, candidates=[
                CandidateMove(move=moves[0], score_cp=None, mate_in=mate_in, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=400 * sign, mate_in=None, pv=[moves[1]]),
            ])

        mover_wins = 1.0 if side == chess.WHITE else 0.0
        assert is_great(3 * sign, mover_wins) is True
        assert is_great(-3 * sign, 1 - mover_wins) is False


# ===========================================================================
# Special Moves — Miss
# ===========================================================================

class TestMissDetection:
    def _make_prev_context(self, ep_loss: float) -> AssembledContext:
        """Create a minimal AssembledContext with ep_loss set."""
        board = chess.Board()
        moves = list(board.legal_moves)
        return AssembledContext(
            fen=board.fen(),
            played_move=moves[0],
            played_move_san="e4",
            best_move=moves[0],
            best_move_san="e4",
            best_move_cp=30,
            mate_in=None,
            played_move_cp_loss=0,
            cp_loss_label="best",
            pv_san=["e4"],
            ep_loss=ep_loss,
        )

    def test_miss_positive(self):
        """Opponent blundered, best reply wins, player doesn't find it."""
        prev = self._make_prev_context(ep_loss=0.25)  # opponent blundered
        result = detect_miss(
            prev_context=prev,
            best_win_pct=0.80,    # best reply would be winning
            played_win_pct=0.50,  # player's reply is only equal
            ep_loss=0.10,         # meaningful EP loss but not a blunder label by itself
            elo=2000,
        )
        assert result is True

    @pytest.mark.parametrize("prev_ep_loss", [0.03, None])
    def test_miss_no_opponent_mistake(self, prev_ep_loss):
        """Same slip as test_miss_positive, but the opponent hadn't erred."""
        assert detect_miss(
            prev_context=self._make_prev_context(ep_loss=prev_ep_loss),
            best_win_pct=0.80, played_win_pct=0.50, ep_loss=0.10, elo=2000,
        ) is False

    def test_miss_detects_opportunity_even_for_large_ep_loss(self):
        """detect_miss only detects missed opportunities; label priority is handled upstream."""
        prev = self._make_prev_context(ep_loss=0.25)
        result = detect_miss(
            prev_context=prev,
            best_win_pct=0.80,
            played_win_pct=0.30,
            ep_loss=0.25,  # this is a mistake/blunder (>= ep_mistake threshold)
            elo=2000,
        )
        assert result is True

    def test_miss_player_found_winning_move(self):
        """Player's reply IS winning → no miss."""
        prev = self._make_prev_context(ep_loss=0.25)
        result = detect_miss(
            prev_context=prev,
            best_win_pct=0.80,
            played_win_pct=0.75,  # still winning
            ep_loss=0.02,
            elo=2000,
        )
        assert result is False

    def test_miss_normalizes_black_pov(self):
        """Black misses should use black's winning chances, not white POV."""
        prev = self._make_prev_context(ep_loss=0.25)
        result = detect_miss(
            prev_context=prev,
            best_win_pct=0.25,   # white POV => black would be clearly winning
            played_win_pct=0.45, # white POV => black only slightly better
            ep_loss=0.10,
            side=chess.BLACK,
            elo=1800,
        )
        assert result is True

    # --- Trigger C: direct tactic missed (no opponent-blunder required) ---

    def test_trigger_c_fires_on_forking_check_with_large_gap(self):
        """Fork check (Nf6+ winning queen) with huge candidate gap and no prev context."""
        # White knight e4, black king g8, black queen d7; Nf6+ forks king and queen.
        board = chess.Board("6k1/3q4/8/8/4N3/8/8/4K3 w - - 0 1")
        best_move = board.parse_san("Nf6+")
        best_candidate = CandidateMove(
            move=best_move, score_cp=800, mate_in=None, pv=[best_move],
        )
        result = detect_miss(
            prev_context=None,
            best_win_pct=0.88,
            played_win_pct=0.55,
            ep_loss=0.33,
            best_candidate=best_candidate,
            board_before=board,
            side=chess.WHITE,
            candidate_gap_cp=500,
        )
        assert result is True

    def test_trigger_c_does_not_fire_with_small_gap(self):
        """Same forking position but candidate gap below threshold — no miss."""
        board = chess.Board("6k1/3q4/8/8/4N3/8/8/4K3 w - - 0 1")
        best_move = board.parse_san("Nf6+")
        best_candidate = CandidateMove(
            move=best_move, score_cp=800, mate_in=None, pv=[best_move],
        )
        result = detect_miss(
            prev_context=None,
            best_win_pct=0.88,
            played_win_pct=0.55,
            ep_loss=0.33,
            best_candidate=best_candidate,
            board_before=board,
            side=chess.WHITE,
            candidate_gap_cp=100,
        )
        assert result is False

    def test_trigger_c_does_not_fire_on_quiet_best_move(self):
        """Best move is a quiet pawn push (not a check/capture/mate) — no miss."""
        board = chess.Board("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1")
        best_move = board.parse_san("e7")
        best_candidate = CandidateMove(
            move=best_move, score_cp=500, mate_in=None, pv=[best_move],
        )
        result = detect_miss(
            prev_context=None,
            best_win_pct=0.90,
            played_win_pct=0.50,
            ep_loss=0.40,
            best_candidate=best_candidate,
            board_before=board,
            side=chess.WHITE,
            candidate_gap_cp=500,
        )
        assert result is False

    def test_trigger_c_does_not_fire_when_mover_already_losing(self):
        """Even with a forcing best move and large gap, don't fire when already toast."""
        board = chess.Board("6k1/3q4/8/8/4N3/8/8/4K3 w - - 0 1")
        best_move = board.parse_san("Nf6+")
        # Best leads to mate → concrete opportunity gate passes via mate_in
        best_candidate = CandidateMove(
            move=best_move, score_cp=None, mate_in=2, pv=[best_move],
        )
        result = detect_miss(
            prev_context=None,
            best_win_pct=0.10,   # mover WP 0.10 < 0.15 gate
            played_win_pct=0.05,
            ep_loss=0.20,
            best_candidate=best_candidate,
            board_before=board,
            side=chess.WHITE,
            candidate_gap_cp=500,
        )
        assert result is False


# ===========================================================================
# Material Balance Helper
# ===========================================================================

class TestMaterialBalance:
    def test_starting_position(self):
        board = chess.Board()
        white_mat = _material_balance(board, chess.WHITE)
        black_mat = _material_balance(board, chess.BLACK)
        # 8 pawns(8) + 2 knights(6) + 2 bishops(6) + 2 rooks(10) + 1 queen(9) = 39
        assert white_mat == 39
        assert black_mat == 39

    def test_missing_queen(self):
        board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
        white_mat = _material_balance(board, chess.WHITE)
        assert white_mat == 30  # 39 - 9 (queen)


# ===========================================================================
# Context Assembler Integration
# ===========================================================================

class TestContextAssemblerEP:
    def test_ep_fields_populated(self):
        """AssembledContext should have EP fields when played_move is given."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[1])

        assert ctx.win_pct_before is not None
        assert ctx.win_pct_after is not None
        assert ctx.ep_loss is not None
        assert ctx.ep_loss >= 0.0
        assert ctx.wdl_source == "sigmoid"
        # Raw cp loss still available
        assert ctx.played_move_cp_loss == 10

    def test_ep_fields_none_without_played_move(self):
        """Without a played move, EP fields should be None."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result)

        assert ctx.win_pct_before is not None  # best move win_pct still computed
        assert ctx.win_pct_after is None
        assert ctx.ep_loss is None

    def test_large_cp_loss_winning_position(self):
        """PRD US-1: 300cp loss in winning position → best/excellent."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=2500, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=2200, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[1])

        assert ctx.cp_loss_label in ("best", "excellent")
        # Old system would have said "blunder" for 300cp loss
        assert ctx.played_move_cp_loss == 300

    def test_elo_passed_through(self):
        """player_elo and opponent_elo should be stored in context."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, player_elo=1500, opponent_elo=1600)

        assert ctx.player_elo == 1500
        assert ctx.opponent_elo == 1600

    def test_native_wdl_source(self):
        """When WDL data is present, wdl_source should be 'native'."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]],
                    wdl_win=550, wdl_draw=350, wdl_loss=100,
                ),
                CandidateMove(
                    move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]],
                    wdl_win=520, wdl_draw=360, wdl_loss=120,
                ),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[1])

        assert ctx.wdl_source == "native"

    def test_config_override(self):
        """Custom ClassificationConfig should change classification behavior."""
        config = ClassificationConfig(ep_excellent=0.50)  # very lenient
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=300, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=0, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler(classification_config=config)
        ctx = assembler.assemble(board, result, played_move=moves[1])

        # With the lenient config, even a significant EP loss is "excellent"
        assert ctx.cp_loss_label == "excellent"

    def test_special_flags_default_false(self):
        """Special flags should be False for normal moves."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[1])

        assert ctx.is_brilliant is False
        assert ctx.is_great is False
        assert ctx.is_miss is False

    def test_black_move_ep_loss_correct(self):
        """Black's EP loss should be positive when black plays a bad move.

        When black plays poorly, white's eval goes UP. Since our evals are
        from white's perspective, EP loss for black = played_wp - best_wp.
        """
        # Position after 1.e4 — black to move
        board = chess.Board()
        board.push_san("e4")

        moves = list(board.legal_moves)
        # Best move for black: eval stays at +30cp (white slight edge)
        # Played move: eval jumps to +200cp (black blundered)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=200, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[1])

        # EP loss should be positive (black made things worse for themselves)
        assert ctx.ep_loss is not None
        assert ctx.ep_loss > 0.0
        # The eval went from +30 to +200 for white, so black lost significant EP
        assert ctx.cp_loss_label not in ("best", "excellent")

    def test_draw_boost_preserves_good_below_gate(self):
        """Near-drawn positions must NOT demote good moves to inaccuracy.

        The draw boost is gated at `draw_boost_min_ep_loss` (default 0.05) so
        best / excellent / good plays stay untouched — otherwise structurally
        drawish positions would wrongly demote near-best moves. Only moves
        already above the `good` bucket receive the severity-tightening scale.
        """
        board = chess.Board()
        moves = list(board.legal_moves)
        # Raw ep_loss ≈ 0.04 (good bucket) with best_wdl_draw=800‰ — aggressive
        # factor would have boosted this past the inaccuracy line, but the
        # gate keeps it at good.
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=20, mate_in=None, pv=[moves[0]],
                    wdl_win=150, wdl_draw=800, wdl_loss=50,
                ),
                CandidateMove(
                    move=moves[1], score_cp=-20, mate_in=None, pv=[moves[1]],
                    wdl_win=110, wdl_draw=800, wdl_loss=90,
                ),
            ],
        )

        # Even with an aggressive factor, the default gate keeps this at `good`.
        gated = ClassificationConfig(
            draw_boost_min_permille=400, draw_boost_max_factor=1.80,
        )
        gated_ctx = ContextAssembler(classification_config=gated).assemble(
            board, result, played_move=moves[1]
        )
        assert gated_ctx.cp_loss_label == "good"

        # Removing the gate restores the old demoting behaviour — proves the
        # gate is the mechanism responsible, not unrelated changes.
        ungated = ClassificationConfig(
            draw_boost_min_permille=400, draw_boost_max_factor=1.80,
            draw_boost_min_ep_loss=0.0,
        )
        ungated_ctx = ContextAssembler(classification_config=ungated).assemble(
            board, result, played_move=moves[1]
        )
        assert ungated_ctx.cp_loss_label == "inaccuracy"

    def test_draw_boost_tightens_inaccuracy_to_mistake(self):
        """Above the gate, the draw boost still escalates severity classes.

        Raw ep_loss ≈ 0.085 sits in `inaccuracy`. With best_wdl_draw=800‰ and
        the default (min=500, max=1.30) ramp the factor is ~1.20, pushing the
        effective ep_loss past 0.10 into `mistake`. This is the intended
        behaviour — severity plays in drawish positions are under-penalised
        by the raw thresholds.
        """
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=20, mate_in=None, pv=[moves[0]],
                    wdl_win=150, wdl_draw=800, wdl_loss=50,   # wp = 0.55
                ),
                CandidateMove(
                    move=moves[1], score_cp=-20, mate_in=None, pv=[moves[1]],
                    wdl_win=60, wdl_draw=800, wdl_loss=140,   # wp = 0.46 → ep ≈ 0.09
                ),
            ],
        )

        off = ClassificationConfig(draw_boost_max_factor=1.0)
        baseline_ctx = ContextAssembler(classification_config=off).assemble(
            board, result, played_move=moves[1]
        )
        assert baseline_ctx.cp_loss_label == "inaccuracy"

        boosted = ClassificationConfig()  # defaults: min=500, max=1.30, gate=0.05
        boosted_ctx = ContextAssembler(classification_config=boosted).assemble(
            board, result, played_move=moves[1]
        )
        assert boosted_ctx.cp_loss_label == "mistake"

    def test_draw_boost_changes_bucket_without_mutating_stored_ep_loss(self):
        """Drawishness should act like a threshold adjustment, not rewrite ep_loss."""
        board = chess.Board()
        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=20, mate_in=None, pv=[moves[0]],
                    wdl_win=150, wdl_draw=800, wdl_loss=50,
                ),
                CandidateMove(
                    move=moves[1], score_cp=-20, mate_in=None, pv=[moves[1]],
                    wdl_win=60, wdl_draw=800, wdl_loss=140,
                ),
            ],
        )

        baseline_ctx = ContextAssembler(
            classification_config=ClassificationConfig(draw_boost_max_factor=1.0)
        ).assemble(board, result, played_move=moves[1])
        boosted_ctx = ContextAssembler(
            classification_config=ClassificationConfig()
        ).assemble(board, result, played_move=moves[1])

        assert baseline_ctx.ep_loss == pytest.approx(boosted_ctx.ep_loss, abs=1e-9)
        assert baseline_ctx.cp_loss_label == "inaccuracy"
        assert boosted_ctx.cp_loss_label == "mistake"

    def test_draw_boost_disabled_by_default_when_factor_is_one(self):
        """Setting draw_boost_max_factor=1.0 is the documented kill-switch."""
        assert draw_sensitivity_factor(900, ClassificationConfig(draw_boost_max_factor=1.0)) == 1.0

    def test_draw_boost_ignores_low_draw_permille(self):
        """Decisive positions (low wdl_draw) should not receive any boost."""
        cfg = ClassificationConfig(draw_boost_min_permille=500, draw_boost_max_factor=1.3)
        assert draw_sensitivity_factor(100, cfg) == 1.0
        assert draw_sensitivity_factor(499, cfg) == 1.0
        assert draw_sensitivity_factor(None, cfg) == 1.0

    def test_draw_boost_ramps_linearly(self):
        """At the midpoint of the ramp, the factor is halfway to the max."""
        cfg = ClassificationConfig(draw_boost_min_permille=400, draw_boost_max_factor=1.40)
        # at 1000‰: 1.40
        assert draw_sensitivity_factor(1000, cfg) == pytest.approx(1.40, abs=1e-6)
        # midpoint (700‰): 1.20
        assert draw_sensitivity_factor(700, cfg) == pytest.approx(1.20, abs=1e-6)

    def test_pv_end_lifts_hidden_drift_into_stricter_bucket(self):
        """When played's PV drifts far worse than root eval, EP loss escalates.

        Root eval makes the played move look like an `inaccuracy` (small cp
        gap past the pv_end gate of 0.05). Walking the played PV to its
        endpoint exposes a much larger swing, which should bump the label.
        """
        board = chess.Board()
        moves = list(board.legal_moves)

        best = CandidateMove(
            move=moves[0], score_cp=40, mate_in=None, pv=[moves[0]],
            pv_end=PVEndEval(
                score_cp=40, mate_in=None, depth=20, seldepth=25,
                pushed=4, fen="", terminal=None,
            ),
        )
        played = CandidateMove(
            move=moves[1], score_cp=-40, mate_in=None, pv=[moves[1]],
            # played looks like an inaccuracy at the root (~0.06 ep_loss) but
            # its pv_end reveals a -500cp collapse at the endpoint.
            pv_end=PVEndEval(
                score_cp=-500, mate_in=None, depth=20, seldepth=25,
                pushed=4, fen="", terminal=None,
            ),
        )
        result = EngineResult(fen=board.fen(), depth=20, candidates=[best, played])

        off = ClassificationConfig(pv_end_ep_loss_enabled=False)
        baseline_ctx = ContextAssembler(classification_config=off).assemble(
            board, result, played_move=moves[1]
        )
        on = ClassificationConfig(pv_end_ep_loss_enabled=True)
        lifted_ctx = ContextAssembler(classification_config=on).assemble(
            board, result, played_move=moves[1]
        )

        assert baseline_ctx.ep_loss < lifted_ctx.ep_loss
        assert baseline_ctx.cp_loss_label == "inaccuracy"
        assert lifted_ctx.cp_loss_label in ("mistake", "blunder")

    def test_out_of_top_window_move_uses_exact_played_eval(self):
        """EngineResult.played_move should populate EP data for rank-4+ plays."""
        board = chess.Board()
        moves = list(board.legal_moves)
        played_move = moves[3]
        result = EngineResult(
            fen=board.fen(),
            depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=40, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
                CandidateMove(move=moves[2], score_cp=10, mate_in=None, pv=[moves[2]]),
            ],
            played_move=CandidateMove(
                move=played_move, score_cp=-50, mate_in=None, pv=[played_move]
            ),
        )

        ctx = ContextAssembler().assemble(board, result, played_move=played_move)

        assert ctx.ep_loss == pytest.approx(ctx.win_pct_before - ctx.win_pct_after)
        assert ctx.played_move_cp_loss == 90
        assert ctx.cp_loss_label == "inaccuracy"

    def test_pv_end_lifts_out_of_top_window_play_using_played_drift(self):
        """Rank-4+ exact-eval plays should use their own PV-end drift as severity."""
        board = chess.Board()
        moves = list(board.legal_moves)
        played_move = moves[3]
        result = EngineResult(
            fen=board.fen(),
            depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=40, mate_in=None, pv=[moves[0]],
                    pv_end=PVEndEval(
                        score_cp=40, mate_in=None, depth=20, seldepth=25,
                        pushed=4, fen="", terminal=None,
                    ),
                ),
                CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
                CandidateMove(move=moves[2], score_cp=10, mate_in=None, pv=[moves[2]]),
            ],
            played_move=CandidateMove(
                move=played_move, score_cp=-40, mate_in=None, pv=[played_move],
                pv_end=PVEndEval(
                    score_cp=-500, mate_in=None, depth=20, seldepth=25,
                    pushed=4, fen="", terminal=None,
                ),
            ),
        )

        baseline_ctx = ContextAssembler(
            classification_config=ClassificationConfig(pv_end_ep_loss_enabled=False)
        ).assemble(board, result, played_move=played_move)
        lifted_ctx = ContextAssembler(
            classification_config=ClassificationConfig(pv_end_ep_loss_enabled=True)
        ).assemble(board, result, played_move=played_move)

        assert baseline_ctx.ep_loss < lifted_ctx.ep_loss
        assert baseline_ctx.cp_loss_label == "inaccuracy"
        assert lifted_ctx.cp_loss_label in ("mistake", "blunder")

    def test_rank4_generic_pv_end_gate_stays_conservative(self):
        """The generic PV-end replacement should stay gated for rank-4+ goods."""
        board = chess.Board()
        moves = list(board.legal_moves)
        played_move = moves[3]
        result = EngineResult(
            fen=board.fen(),
            depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=20, mate_in=None, pv=[moves[0]],
                    pv_end=PVEndEval(
                        score_cp=20, mate_in=None, depth=20, seldepth=25,
                        pushed=4, fen="", terminal=None,
                    ),
                ),
                CandidateMove(move=moves[1], score_cp=10, mate_in=None, pv=[moves[1]]),
                CandidateMove(move=moves[2], score_cp=0, mate_in=None, pv=[moves[2]]),
            ],
            played_move=CandidateMove(
                move=played_move, score_cp=-30, mate_in=None, pv=[played_move],
                pv_end=PVEndEval(
                    score_cp=-500, mate_in=None, depth=20, seldepth=25,
                    pushed=4, fen="", terminal=None,
                ),
            ),
        )

        strict_rank4 = ContextAssembler(
            classification_config=ClassificationConfig(
                pv_end_min_ep_loss_rank4=0.05,
                pv_end_min_lift_rank4=0.05,
            )
        ).assemble(board, result, played_move=played_move)
        assert strict_rank4.cp_loss_label == "good"

        default_rank4 = ContextAssembler(
            classification_config=ClassificationConfig(
                rank4_good_to_inaccuracy_min_draw_permille=10_000,
                rank4_inaccuracy_to_mistake_min_future_ep=1.0,
            )
        ).assemble(board, result, played_move=played_move)
        assert default_rank4.cp_loss_label == "good"

    def test_rank4_future_override_bumps_good_to_inaccuracy(self):
        """Rank-4+ future collapse should rescue drawish good->inaccuracy misses."""
        board = chess.Board()
        moves = list(board.legal_moves)
        played_move = moves[3]
        result = EngineResult(
            fen=board.fen(),
            depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0],
                    score_cp=20,
                    mate_in=None,
                    pv=[moves[0]],
                    wdl_win=150,
                    wdl_draw=700,
                    wdl_loss=150,
                    pv_end=PVEndEval(
                        score_cp=20, mate_in=None, depth=20, seldepth=25,
                        pushed=4, fen="", terminal=None,
                    ),
                ),
                CandidateMove(move=moves[1], score_cp=10, mate_in=None, pv=[moves[1]]),
                CandidateMove(move=moves[2], score_cp=0, mate_in=None, pv=[moves[2]]),
            ],
            played_move=CandidateMove(
                move=played_move, score_cp=-10, mate_in=None, pv=[played_move],
                wdl_win=110, wdl_draw=700, wdl_loss=190,
                pv_end=PVEndEval(
                    score_cp=-500, mate_in=None, depth=20, seldepth=25,
                    pushed=4, fen="", terminal=None,
                ),
            ),
        )

        off = ContextAssembler(
            classification_config=ClassificationConfig(
                pv_end_min_ep_loss_rank4=1.0,
                pv_end_min_lift_rank4=1.0,
                rank4_good_to_inaccuracy_min_draw_permille=10_000,
            )
        ).assemble(board, result, played_move=played_move, player_elo=1000)
        assert off.cp_loss_label == "good"

        on = ContextAssembler(
            classification_config=ClassificationConfig(
                pv_end_min_ep_loss_rank4=1.0,
                pv_end_min_lift_rank4=1.0,
            )
        ).assemble(board, result, played_move=played_move, player_elo=1000)
        assert on.cp_loss_label == "inaccuracy"

    def test_rank4_future_override_bumps_inaccuracy_to_mistake(self):
        """Rank-4+ future collapse should rescue inaccuracy->mistake misses."""
        board = chess.Board()
        moves = list(board.legal_moves)
        played_move = moves[3]
        result = EngineResult(
            fen=board.fen(),
            depth=20,
            candidates=[
                CandidateMove(
                    move=moves[0], score_cp=40, mate_in=None, pv=[moves[0]],
                    pv_end=PVEndEval(
                        score_cp=40, mate_in=None, depth=20, seldepth=25,
                        pushed=4, fen="", terminal=None,
                    ),
                ),
                CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
                CandidateMove(move=moves[2], score_cp=10, mate_in=None, pv=[moves[2]]),
            ],
            played_move=CandidateMove(
                move=played_move, score_cp=-40, mate_in=None, pv=[played_move],
                pv_end=PVEndEval(
                    score_cp=-500, mate_in=None, depth=20, seldepth=25,
                    pushed=4, fen="", terminal=None,
                ),
            ),
        )

        off = ContextAssembler(
            classification_config=ClassificationConfig(
                pv_end_min_ep_loss_rank4=1.0,
                pv_end_min_lift_rank4=1.0,
                rank4_inaccuracy_to_mistake_min_future_ep=1.0,
            )
        ).assemble(board, result, played_move=played_move)
        assert off.cp_loss_label == "inaccuracy"

        on = ContextAssembler(
            classification_config=ClassificationConfig(
                pv_end_min_ep_loss_rank4=1.0,
                pv_end_min_lift_rank4=1.0,
            )
        ).assemble(board, result, played_move=played_move)
        assert on.cp_loss_label == "mistake"

    def test_pv_end_lift_gated_by_root_ep_loss(self):
        """Near-best and `good` plays (root ep_loss ≤ pv_end_min_ep_loss)
        skip the lift.

        Chess.com's best / excellent / good buckets are assigned from the root
        eval without PV-drift adjustment; overriding them via pv_end regresses
        those buckets more than it helps. The default gate (0.05) keeps plays
        with small root ep_loss intact even when their pv_end drift is huge.
        Opting out of the gate restores the demotion and confirms the gate is
        the responsible mechanism.
        """
        board = chess.Board()
        moves = list(board.legal_moves)
        best = CandidateMove(
            move=moves[0], score_cp=20, mate_in=None, pv=[moves[0]],
            pv_end=PVEndEval(
                score_cp=20, mate_in=None, depth=20, seldepth=25,
                pushed=4, fen="", terminal=None,
            ),
        )
        # Root cp delta ≈ 30cp → ep_loss ~0.05 (top of the good bucket). Gate
        # must keep this at `good`; ungated, pv_end pushes it to blunder.
        played = CandidateMove(
            move=moves[1], score_cp=-10, mate_in=None, pv=[moves[1]],
            pv_end=PVEndEval(
                score_cp=-500, mate_in=None, depth=20, seldepth=25,
                pushed=4, fen="", terminal=None,
            ),
        )
        result = EngineResult(fen=board.fen(), depth=20, candidates=[best, played])

        gated = ContextAssembler(classification_config=ClassificationConfig()).assemble(
            board, result, played_move=moves[1]
        )
        assert gated.cp_loss_label in ("best", "excellent", "good")

        ungated = ContextAssembler(
            classification_config=ClassificationConfig(pv_end_min_ep_loss=0.0)
        ).assemble(board, result, played_move=moves[1])
        assert ungated.cp_loss_label in ("inaccuracy", "mistake", "blunder")

    def test_pv_end_gated_off_when_pv_too_shallow(self):
        """If the PV was only 0-1 plies before ending, don't trust its drift."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        shallow = CandidateMove(
            move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]],
            pv_end=PVEndEval(
                score_cp=-500, mate_in=None, depth=None, seldepth=None,
                pushed=1, fen="", terminal=None,
            ),
        )
        assert pv_end_win_pct(shallow, provider, None, ClassificationConfig()) is None

    def test_pv_end_skips_all_terminals(self):
        """Synthesized terminal evals are degraded representations — the
        helper returns None so the root eval handles them."""
        provider = SigmoidWDLProvider()
        board = chess.Board()
        moves = list(board.legal_moves)
        for terminal in ("stalemate", "draw", "checkmate"):
            cand = CandidateMove(
                move=moves[0], score_cp=0, mate_in=0, pv=[moves[0]],
                pv_end=PVEndEval(
                    score_cp=0, mate_in=0, depth=None, seldepth=None,
                    pushed=5, fen="", terminal=terminal,
                ),
            )
            assert pv_end_win_pct(cand, provider, None) is None, terminal

    def test_black_best_move_ep_loss_zero(self):
        """Black playing the best move should have ep_loss = 0."""
        board = chess.Board()
        board.push_san("e4")

        moves = list(board.legal_moves)
        result = EngineResult(
            fen=board.fen(), depth=20,
            candidates=[
                CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
                CandidateMove(move=moves[1], score_cp=100, mate_in=None, pv=[moves[1]]),
            ],
        )
        assembler = ContextAssembler()
        ctx = assembler.assemble(board, result, played_move=moves[0])

        assert ctx.ep_loss == 0.0
        assert ctx.cp_loss_label == "best"

    def test_headline_eval_decides_the_label(self):
        """The server's separate MultiPV-1 eval overrides the candidates' scores."""
        board = chess.Board()
        best, played = list(board.legal_moves)[:2]

        def cand(move, cp):
            return CandidateMove(move=move, score_cp=cp, mate_in=None, pv=[move])

        result = EngineResult(
            fen=board.fen(), depth=20, candidates=[cand(best, 30), cand(played, 20)],
        )
        def assemble(**headline):
            return ContextAssembler().assemble(board, result, played, **headline)

        assert assemble().cp_loss_label == "excellent"
        worse_after = assemble(headline_best=cand(best, 30), headline_played=cand(played, -90))
        better_before = assemble(headline_best=cand(best, 140), headline_played=cand(played, 20))
        assert worse_after.cp_loss_label == better_before.cp_loss_label == "mistake"
        assert worse_after.played_move_cp_loss == 10  # raw loss stays on the candidates

    def test_low_elo_needs_a_closer_move_for_excellent(self):
        result = make_result([(20, None), (0, None)])
        played = result.candidates[1].move
        labels = [
            ContextAssembler().assemble(chess.Board(), result, played, player_elo=elo).cp_loss_label
            for elo in (740, 760)
        ]
        assert labels == ["good", "excellent"]

    @pytest.mark.parametrize("refutation,label", [
        ([], "mistake"),  # large EP loss but nothing concrete: not a blunder
        (["Nf2+", "Kg2", "Nxd1"], "blunder"),  # the fork wins the rook
    ])
    def test_large_loss_is_a_blunder_only_with_concrete_damage(self, refutation, label):
        board = chess.Board("6k1/8/8/8/6n1/8/P7/3R3K w - - 0 1")
        best, played = board.parse_san("Kg2"), board.parse_san("a3")
        line = board.copy()
        pv = [line.push_san(san) for san in ("a3", *refutation)]
        result = EngineResult(fen=board.fen(), depth=20, candidates=[
            CandidateMove(move=best, score_cp=200, mate_in=None, pv=[best]),
            CandidateMove(move=played, score_cp=-100, mate_in=None, pv=pv),
        ])
        assert ContextAssembler().assemble(board, result, played).cp_loss_label == label
