"""
Smoke tests for the analysis layer.

These tests use real python-chess boards but do NOT require Stockfish or
the Anthropic API — engine calls are mocked.
"""

import chess
import pytest

from analysis.context import ContextAssembler, _mate_to_cp
from analysis.pawns import analyze_pawns
from analysis.patterns import detect_tactics
from analysis.priority import PriorityTier, classify
from analysis.special_moves import (
    _best_move_is_forcing,
    _has_concrete_opportunity,
    _static_exchange_eval,
    is_concrete_blunder,
    is_multi_ply_material_blunder,
)
from config.classification import ClassificationConfig
from tests._engine_result_helpers import make_result
from chess_engine.service import CandidateMove, EngineResult


# --- Priority classifier ---

def test_priority_critical_mate():
    result = make_result([(None, 2), (50, None)])
    pr = classify(result)
    assert pr.tier == PriorityTier.CRITICAL
    assert "mate" in pr.trigger


def test_priority_critical_gap():
    result = make_result([(300, None), (50, None)])
    pr = classify(result)
    assert pr.tier == PriorityTier.CRITICAL


def test_priority_tactical():
    result = make_result([(100, None), (40, None), (30, None)])
    pr = classify(result)
    assert pr.tier == PriorityTier.TACTICAL


def test_priority_strategic():
    result = make_result([(20, None), (10, None), (5, None)])
    pr = classify(result)
    assert pr.tier == PriorityTier.STRATEGIC


def test_priority_reports_captures_in_pv():
    """With a board, a capture in the first three PV plies marks a sharp position."""
    board = chess.Board()
    line = board.copy()
    pv = [line.push_san(san) for san in ("e4", "d5", "exd5")]
    other = board.parse_san("d4")
    result = EngineResult(fen=board.fen(), depth=20, candidates=[
        CandidateMove(move=pv[0], score_cp=100, mate_in=None, pv=pv),
        CandidateMove(move=other, score_cp=40, mate_in=None, pv=[other]),
    ])
    assert "captures in PV" in classify(result, board=board).trigger
    assert "captures in PV" not in classify(result).trigger


def test_priority_critical_mate_for_black():
    result = make_result(
        [(None, -2), (-50, None)], fen="6k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1",
    )
    priority = classify(result)
    assert priority.tier == PriorityTier.CRITICAL
    assert priority.trigger == "forced mate in 2"


def test_priority_being_mated_is_not_a_mate_opportunity():
    result = make_result(
        [(None, 2), (None, 1)], fen="6k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1",
    )
    assert classify(result).tier == PriorityTier.STRATEGIC


# --- Mate-to-cp conversion ---

def test_mate_to_cp_winning():
    assert _mate_to_cp(3) == 10000 - 30  # 9970

def test_mate_to_cp_losing():
    assert _mate_to_cp(-3) == -10000 + 30  # -9970

def test_mate_to_cp_none():
    assert _mate_to_cp(None) is None


def test_cp_for_move_mate_fallback():
    """_cp_for_move returns mate equivalent when score_cp is None."""
    board = chess.Board()
    moves = list(board.legal_moves)
    result = EngineResult(
        fen=board.fen(),
        depth=20,
        candidates=[
            CandidateMove(move=moves[0], score_cp=None, mate_in=2, pv=[moves[0]]),
        ],
    )
    assembler = ContextAssembler()
    cp = assembler._cp_for_move(result, moves[0])
    assert cp == 10000 - 20  # mate-in-2 = 9980


def test_cp_loss_with_mate_best_move():
    """cp_loss is computed even when the best move has a mate score."""
    board = chess.Board()
    moves = list(board.legal_moves)
    result = EngineResult(
        fen=board.fen(),
        depth=20,
        candidates=[
            CandidateMove(move=moves[0], score_cp=None, mate_in=3, pv=[moves[0]]),
            CandidateMove(move=moves[1], score_cp=200, mate_in=None, pv=[moves[1]]),
        ],
    )
    assembler = ContextAssembler()
    ctx = assembler.assemble(board, result, played_move=moves[1])
    assert ctx.played_move_cp_loss is not None
    # Best move is mate-in-3 with a huge candidate gap — Trigger C (direct
    # tactic missed) fires: best is forcing (mate), gap >> 250cp, mover
    # winning. The blunder gate would have demoted to "mistake" on EP alone,
    # but the missed-mate pattern is more informative.
    assert ctx.cp_loss_label == "miss"


# --- Pawn structure ---

def test_pawns_starting_position():
    board = chess.Board()
    result = analyze_pawns(board)
    # No isolated/doubled/passed pawns in starting position
    assert result["white"]["isolated"] == []
    assert result["white"]["doubled"] == []
    assert result["black"]["doubled"] == []


def test_passed_pawn():
    # Advanced white pawn on e6 with no black pawns blocking
    board = chess.Board("4k3/8/4P3/8/8/8/8/4K3 w - - 0 1")
    result = analyze_pawns(board)
    assert "e6" in result["white"]["passed"]


def test_isolated_pawn():
    # White pawn on a2, no pawns on b-file — isolated
    board = chess.Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1")
    result = analyze_pawns(board)
    assert "a2" in result["white"]["isolated"]


def test_doubled_pawns():
    # Two white pawns on e-file
    board = chess.Board("4k3/8/8/4P3/4P3/8/8/4K3 w - - 0 1")
    result = analyze_pawns(board)
    assert "e4" in result["white"]["doubled"]
    assert "e5" in result["white"]["doubled"]


# --- Tactical pattern detection ---

@pytest.mark.parametrize("pattern,fen,expected", [
    ("fork", "4k3/8/8/1r3r2/3N4/8/8/4K3 w - - 0 1", True),   # Nd4 hits both rooks
    ("fork", "4k3/8/8/1r6/3N4/8/8/4K3 w - - 0 1", False),
    ("pin", "4k3/8/2n5/1B6/8/8/8/4K3 b - - 0 1", True),      # Bb5 pins Nc6 to Ke8
    ("pin", "4k3/8/2n5/8/B7/8/8/K7 w - - 0 1", False),       # only the mover's pins count
    ("skewer", "4r1k1/8/8/8/4Q3/8/8/4R1K1 w - - 0 1", True),  # queen in front of rook
    ("skewer", "4r1k1/8/8/8/4R3/8/8/4Q1K1 w - - 0 1", False),
    ("discovered attack", "4k3/8/8/8/4N3/8/8/K3R3 w - - 0 1", True),
    ("discovered attack", "4k3/8/8/8/8/8/8/K3R3 w - - 0 1", False),
])
def test_tactic_detection(pattern, fen, expected):
    assert (pattern in detect_tactics(chess.Board(fen))) is expected


def test_back_rank_weakness():
    # King on a1 with no flight squares off the back rank at all
    # (a2, b1, b2 all occupied by own pieces)
    board = chess.Board("6k1/8/8/8/8/8/PP6/KR6 w - - 0 1")
    patterns = detect_tactics(board)
    assert "back-rank weakness" in patterns


# --- Context assembler (no engine/LLM calls) ---

def test_context_assembler_basic():
    board = chess.Board()
    # Create a fake engine result with first legal moves
    moves = list(board.legal_moves)
    result = EngineResult(
        fen=board.fen(),
        depth=20,
        candidates=[
            CandidateMove(move=moves[0], score_cp=30, mate_in=None, pv=[moves[0]]),
            CandidateMove(move=moves[1], score_cp=20, mate_in=None, pv=[moves[1]]),
        ],
    )
    assembler = ContextAssembler()
    ctx = assembler.assemble(board, result, played_move=moves[1])

    assert ctx.fen == board.fen()
    assert ctx.best_move == moves[0]
    assert ctx.played_move == moves[1]
    assert ctx.played_move_cp_loss == 10  # 30 - 20
    assert ctx.cp_loss_label == "excellent"  # 10cp = excellent


def test_threat_narrative_names_attacked_pieces():
    narrate = ContextAssembler()._build_threat_narrative
    board = chess.Board("6k1/8/2n5/1B6/8/8/8/4K3 w - - 0 1")
    assert narrate(board) == "Black's knight on c6 is attacked and undefended"
    assert narrate(chess.Board()) == "No immediate threats detected."


def test_piece_activity():
    board = chess.Board("4k3/pp6/8/3N4/8/8/PP6/2B1KB1R w - - 0 1")
    activity = ContextAssembler()._piece_activity(board)
    assert activity["white_bishop_pair"] is True
    assert activity["black_bishop_pair"] is False
    assert activity["white_rooks_open_files"] == ["h1"]
    assert activity["white_knight_outposts"] == ["d5"]


# --- Static exchange evaluation & concrete blunder gate ---


def test_see_wins_undefended_pawn():
    # Black knight on f6 captures undefended white pawn on e4
    board = chess.Board("4k3/8/5n2/8/4P3/8/8/4K3 b - - 0 1")
    attackers = list(board.attackers(chess.BLACK, chess.E4))
    assert attackers, "knight should attack e4"
    see = _static_exchange_eval(board, chess.E4, attackers[0])
    assert see == 1


def test_see_losing_queen_for_pawn():
    # White queen captures defended black pawn — loses queen for pawn + pawn
    board = chess.Board("4k3/5p2/4p3/8/2Q5/8/8/4K3 w - - 0 1")
    see = _static_exchange_eval(board, chess.E6, chess.C4)
    assert see <= -7


def test_see_clean_piece_win():
    # White knight on c4 wins undefended knight on d6
    board = chess.Board("4k3/8/3n4/8/2N5/8/8/4K3 w - - 0 1")
    see = _static_exchange_eval(board, chess.D6, chess.C4)
    assert see == 3


def test_concrete_blunder_hanging_pawn_threshold():
    """By default a hanging pawn is concrete damage; the threshold is configurable."""
    board_before = chess.Board("4k3/8/5n2/8/8/4P3/8/4K3 w - - 0 1")
    move = board_before.parse_san("e4")
    board_after = board_before.copy()
    board_after.push(move)
    played = CandidateMove(move=move, score_cp=0, mate_in=None, pv=[move])
    args = (board_before, board_after, move, played, chess.WHITE)
    assert is_concrete_blunder(*args, ep_loss=0.15)
    assert not is_concrete_blunder(
        *args, ep_loss=0.15, config=ClassificationConfig(blunder_min_hanging_see=2),
    )


@pytest.mark.parametrize("side,mate_in,expected", [
    (chess.WHITE, -2, True),
    (chess.WHITE, 2, False),
    (chess.BLACK, 2, True),
    (chess.BLACK, -2, False),
])
def test_allowing_forced_mate_is_a_concrete_blunder(side, mate_in, expected):
    """mate_in is white-POV, so White is mated when negative, Black when positive."""
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1")
    board.turn = side
    move = board.parse_san("h3" if side == chess.WHITE else "h6")
    after = board.copy()
    after.push(move)
    played = CandidateMove(move=move, score_cp=None, mate_in=mate_in, pv=[move])
    assert is_concrete_blunder(board, after, move, played, side, ep_loss=0.2) is expected


@pytest.mark.parametrize("side,mate_in,expected", [
    (chess.WHITE, 3, True), (chess.WHITE, -3, False),
    (chess.BLACK, -3, True), (chess.BLACK, 3, False),
])
def test_forced_mate_is_an_opportunity_only_for_the_side_giving_it(side, mate_in, expected):
    board = chess.Board()
    board.turn = side
    quiet = board.parse_san("a3" if side == chess.WHITE else "a6")
    best = CandidateMove(move=quiet, score_cp=None, mate_in=mate_in, pv=[quiet])
    assert _best_move_is_forcing(best, board) is expected
    assert _has_concrete_opportunity(best, board, 0.5, side, ClassificationConfig()) is expected


@pytest.mark.parametrize("mirrored", [False, True])
def test_winning_material_is_an_opportunity_for_either_colour(mirrored):
    """Qb3 then Qxd5 wins a rook, whichever side is doing it."""
    board = chess.Board("6k1/5ppp/8/3r4/8/3Q4/5PPP/6K1 w - - 0 1")
    pv = [chess.Move.from_uci(uci) for uci in ("d3b3", "h7h6", "b3d5")]
    if mirrored:
        board = board.mirror()
        pv = [chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square))
              for m in pv]

    def is_opportunity(line):
        best = CandidateMove(move=pv[0], score_cp=0, mate_in=None, pv=line)
        return _has_concrete_opportunity(best, board, 0.5, board.turn, ClassificationConfig())

    assert is_opportunity(pv) is True
    assert is_opportunity(pv[:2]) is False


def test_concrete_blunder_fires_on_hanging_piece():
    # White hangs the queen (moves it to an attacked, undefended square)
    board_before = chess.Board("4k3/8/5n2/8/8/8/1Q6/4K3 w - - 0 1")
    move = board_before.parse_san("Qe5")  # black knight on f6 attacks e5; queen undefended
    board_after = board_before.copy()
    board_after.push(move)
    played = CandidateMove(move=move, score_cp=0, mate_in=None, pv=[move])
    assert is_concrete_blunder(
        board_before, board_after, move, played, chess.WHITE,
        ep_loss=0.5,
    )


# --- Multi-ply material blunder promotion ---


def test_multi_ply_blunder_fires_when_played_pv_loses_material_best_avoids():
    # White queen on d4 (attacked by Bb6); black bishop b6 hangs.
    # Best: Qxb6 wins the bishop (+3 material).
    # Played: quiet Kd1 — black plays Bxd4 next, winning the queen (-9 material).
    # Predicate: played_delta = -9, best_delta = +3 → both conditions clear.
    board = chess.Board("4k3/8/1b6/8/3Q4/8/8/4K3 w - - 0 1")
    best_move = board.parse_san("Qxb6")
    played_move = board.parse_san("Kd1")
    # Build played PV: Kd1, then black plays Bxd4 (legal after Kd1).
    after_played = board.copy()
    after_played.push(played_move)
    bxd4 = after_played.parse_san("Bxd4")
    best = CandidateMove(move=best_move, score_cp=300, mate_in=None, pv=[best_move])
    played = CandidateMove(move=played_move, score_cp=-900, mate_in=None, pv=[played_move, bxd4])
    assert is_multi_ply_material_blunder(
        board, best, played, played_move, chess.WHITE,
    )


def test_multi_ply_blunder_does_not_fire_on_quiet_balanced_position():
    # Starting position; both moves are quiet pawn pushes — no material changes.
    board = chess.Board()
    e4 = board.parse_san("e4")
    d4 = board.parse_san("d4")
    best = CandidateMove(move=e4, score_cp=30, mate_in=None, pv=[e4])
    played = CandidateMove(move=d4, score_cp=20, mate_in=None, pv=[d4])
    assert not is_multi_ply_material_blunder(
        board, best, played, d4, chess.WHITE,
    )


def test_multi_ply_blunder_does_not_fire_when_best_also_loses_material():
    # Both PVs end with the same material loss — the play isn't a *relative* blunder.
    board = chess.Board("4k3/8/1b6/8/3Q4/8/8/4K3 w - - 0 1")
    bxd4_target_after_kd1 = chess.Board("4k3/8/1b6/8/3Q4/8/8/3K4 b - - 1 1")
    bxd4 = bxd4_target_after_kd1.parse_san("Bxd4")
    # Both candidates retreat to a square that black can capture.
    kd1 = board.parse_san("Kd1")
    kf1 = board.parse_san("Kf1")
    # After Kd1 black plays Bxd4 (-9). After Kf1 black also plays Bxd4 (-9).
    # Build best PV: Kf1, then Bxd4 from f1-board.
    after_kf1 = board.copy()
    after_kf1.push(kf1)
    bxd4_after_kf1 = after_kf1.parse_san("Bxd4")
    best = CandidateMove(move=kf1, score_cp=-900, mate_in=None, pv=[kf1, bxd4_after_kf1])
    played = CandidateMove(move=kd1, score_cp=-900, mate_in=None, pv=[kd1, bxd4])
    # Both lose the queen → best_delta - played_delta == 0, predicate fails.
    assert not is_multi_ply_material_blunder(
        board, best, played, kd1, chess.WHITE,
    )


# --- High-Elo good→inaccuracy boundary ---

def test_high_elo_tightens_good_to_inaccuracy():
    """From 2100 up, a loss near the top of the `good` band becomes an inaccuracy."""
    result = make_result([(20, None), (-10, None)])
    played = result.candidates[1].move
    labels = [
        ContextAssembler().assemble(chess.Board(), result, played, player_elo=elo).cp_loss_label
        for elo in (2099, 2100)
    ]
    assert labels == ["good", "inaccuracy"]
