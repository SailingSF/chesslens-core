"""
Classification comparison tests.

The reusable harness lives in `tests/_classification_comparison.py` so the test
module can stay focused, while this file still re-exports the public helpers
used by `tests/optimize_classification.py`.
"""

import json

import pytest

from tests._classification_comparison import (
    CLASS_SEVERITY,
    GAMES_DIR,
    ChessComMove,
    MoveComparison,
    compute_accuracy_stats,
    load_chesscom_csv,
    print_accuracy_report,
    print_comparison_table,
    run_comparison,
    run_comparison_stockfish,
)

__all__ = [
    "CLASS_SEVERITY",
    "GAMES_DIR",
    "ChessComMove",
    "MoveComparison",
    "compute_accuracy_stats",
    "load_chesscom_csv",
    "print_accuracy_report",
    "print_comparison_table",
    "run_comparison",
    "run_comparison_stockfish",
]


CORPUS = [
    (csv_path, cache)
    for csv_path in sorted(GAMES_DIR.glob("*.csv"))
    if (cache := GAMES_DIR / f"{csv_path.stem}_sf16.1_n1000000_pv3.json").exists()
]


@pytest.mark.skipif(not CORPUS, reason="tests/test_games/ corpus is local-only")
def test_classification_tracks_chesscom_on_real_games():
    """Shipped config vs chess.com labels, on cached SF16.1 1M-node analysis with
    each side's own Elo. Replays the MultiPV-3 search only; the server's headline
    eval isn't in the caches, so this is a regression floor, not its accuracy."""
    # Imported here: the optimizer imports this module.
    from tests.optimize_classification import run_comparison_from_cache

    elos = json.loads((GAMES_DIR / "game_elos.json").read_text())
    moves = [
        move
        for csv_path, cache in CORPUS
        for move in run_comparison_from_cache(csv_path, cache, **elos[csv_path.stem])
    ]
    stats = compute_accuracy_stats(moves)
    assert stats["accuracy"] >= 0.62, stats["by_class"]  # 64.3% on 2026-12-27

    missed = [
        (m.move_san, m.chesscom_class, m.our_class) for m in moves
        if m.chesscom_class in ("mistake", "blunder") and m.our_class in ("best", "excellent")
    ]
    assert missed == []
