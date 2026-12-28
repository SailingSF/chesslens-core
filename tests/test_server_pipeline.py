"""
What the server does with a request: PGN in, engine calls, classification,
narration, and the JSON the UI reads. Only Stockfish and the LLM are faked.
"""

import io
import json

import chess
import chess.engine
import chess.pgn
import pytest
from django.test import AsyncClient

from analysis.context import ContextAssembler
from chess_engine.service import CandidateMove, EngineResult, EngineService, _parse_candidates
from explanation.chat import ChatResult
from explanation.templates.game_review import build_game_review_prompt, build_move_user_message
from game.analyzer import GameAnalyzer

# 1...f6 loses 80cp: a mistake at Black's 2200, only an inaccuracy at 800.
# 2...g5 then allows mate.
FOOLS_MATE = '[WhiteElo "800"]\n[BlackElo "2200"]\n\n1. e4 f6 2. d4 g5 3. Qh5# 1-0'
FOOLS_MATE_EVALS = [
    {"e4": 30, "d4": 25, "Nf3": 20},
    {"e5": 30, "c5": 35, "e6": 40},
    {"d4": 110, "Nf3": 60, "Nc3": 55},
    {"e6": 110, "d6": 115, "c6": 120},
    {"Qh5#": "#1", "Nc3": 150, "Nf3": 140},
]
QUIET = "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7"


class FakeEngine(EngineService):
    """White-POV evals per ply, as {san: centipawns or "#n"}, best move first.

    Without evals, the game's own move is always narrowly best.
    """

    def __init__(self, pgn, evals=None):
        self.calls = []
        self._positions = {}
        board = chess.pgn.read_game(io.StringIO(pgn)).board()
        moves = list(chess.pgn.read_game(io.StringIO(pgn)).mainline_moves())
        for i, move in enumerate(moves):
            if evals:
                scores = {board.parse_san(san): value for san, value in evals[i].items()}
            else:
                sign = 1 if board.turn else -1
                others = [m for m in board.legal_moves if m != move][:2]
                scores = {move: 20 * sign, **{m: 5 * sign for m in others}}
            self._positions[board.fen()] = scores
            board.push(move)

    async def analyze(self, fen, *, multipv=3, **kwargs):
        self.calls.append({"fen": fen, "multipv": multipv, **kwargs})
        candidates = [
            CandidateMove(
                move=move, pv=[move],
                score_cp=None if isinstance(value, str) else value,
                mate_in=int(value[1:]) if isinstance(value, str) else None,
            )
            for move, value in self._positions.get(fen, {}).items()
        ]
        return EngineResult(fen=fen, depth=16, candidates=candidates[:multipv])


class FakeExplainer:
    def __init__(self):
        self.narrated = []
        self.player_colors = set()

    async def generate(self, context, priority, skill_level, *, player_color, **kwargs):
        return f"explained for {skill_level} {player_color}"

    async def generate_narrative(self, context, *args, player_color, **kwargs):
        self.player_colors.add(player_color)
        self.narrated.append(context.played_move_san)
        return f"about {context.played_move_san}"

    async def generate_game_summary(self, *args, **kwargs):
        return "the summary"


async def review(pgn, evals=None, **kwargs):
    engine, explainer = FakeEngine(pgn, evals), FakeExplainer()
    analyzer = GameAnalyzer(engine, explainer=explainer, headline_eval=True)
    moves = [m async for m in analyzer.analyze_pgn(pgn, **kwargs)]
    return moves, engine, explainer


# --- Engine output ---

def test_engine_scores_are_white_pov():
    """Everything downstream relies on this, whoever is to move."""
    move = chess.Move.from_uci("e7e5")

    def parse(score):
        info = {"pv": [move], "score": chess.engine.PovScore(score, chess.BLACK)}
        return _parse_candidates([info])[0]

    assert parse(chess.engine.Cp(50)).score_cp == -50
    assert parse(chess.engine.Mate(2)).mate_in == -2


# --- GameAnalyzer ---

async def test_each_move_is_classified_with_its_own_sides_elo():
    moves, _, _ = await review(FOOLS_MATE, FOOLS_MATE_EVALS)
    assert [(m.move_number, m.color, m.context.played_move_san) for m in moves] == [
        (1, "white", "e4"), (1, "black", "f6"), (2, "white", "d4"),
        (2, "black", "g5"), (3, "white", "Qh5#"),
    ]
    assert [m.context.cp_loss_label for m in moves] == [
        "best", "mistake", "best", "blunder", "great",
    ]
    assert [m.context.player_elo for m in moves] == [800, 2200, 800, 2200, 800]
    assert [m.context.opponent_elo for m in moves] == [2200, 800, 2200, 800, 2200]


async def test_move_outside_the_candidates_is_scored_from_the_next_position():
    moves, _, _ = await review(FOOLS_MATE, FOOLS_MATE_EVALS)
    f6 = moves[1].context
    assert f6.played_move_cp_loss == 80  # +30 before, +110 after, both white-POV
    assert f6.win_pct_after > f6.win_pct_before


async def test_each_move_sees_the_previous_ones_context(monkeypatch):
    seen = []
    assemble = ContextAssembler.assemble

    def spy(self, *args, **kwargs):
        seen.append(kwargs["prev_context"])
        return assemble(self, *args, **kwargs)

    monkeypatch.setattr(ContextAssembler, "assemble", spy)
    moves, _, _ = await review(FOOLS_MATE, FOOLS_MATE_EVALS)
    assert seen == [None] + [m.context for m in moves[:-1]]


async def test_headline_eval_searches_before_and_after_each_move():
    _, engine, _ = await review("1. e4 *")
    board = chess.Board()
    after = board.copy()
    after.push_san("e4")
    # Fixed depth, one line, and no node limit.
    headline = [c for c in engine.calls if c["multipv"] == 1]
    assert headline == [
        {"fen": board.fen(), "multipv": 1, "depth": 16},
        {"fen": after.fen(), "multipv": 1, "depth": 16},
    ]


async def test_forced_moves_are_skipped():
    pgn = '[SetUp "1"]\n[FEN "k7/8/8/2b5/8/8/7r/7K w - - 0 1"]\n\n1. Kxh2 Kb7 *'
    moves, engine, _ = await review(pgn)
    assert [m.context.played_move_san for m in moves] == ["Kb7"]
    assert "k7/8/8/2b5/8/8/7r/7K w - - 0 1" not in [c["fen"] for c in engine.calls]


async def test_errors_and_key_moves_are_explained():
    moves, _, explainer = await review(FOOLS_MATE, FOOLS_MATE_EVALS)
    assert explainer.narrated == ["f6", "g5", "Qh5#"]
    assert moves[0].explanation is None
    assert moves[1].explanation == "about f6"


@pytest.mark.parametrize("player,explained", [("white", ["Ba4"]), ("black", ["Nf6"])])
async def test_quiet_games_still_explain_every_fourth_player_move(player, explained):
    _, _, explainer = await review(QUIET, player_color=player)
    assert explainer.narrated == explained


# --- HTTP API ---

@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr("api.views.get_explainer", FakeExplainer)

    def use(pgn, evals=None):
        engine = FakeEngine(pgn, evals)
        monkeypatch.setattr("api.views.get_engine_service", lambda: engine)
        return AsyncClient()
    return use


async def stream_review(http, **body):
    response = await http.post(
        "/api/game-review/", {"pgn": FOOLS_MATE, **body}, content_type="application/json",
    )
    assert response["Content-Type"] == "text/event-stream"
    text = b"".join([chunk async for chunk in response.streaming_content]).decode()
    return [json.loads(e.removeprefix("data: ")) for e in text.strip().split("\n\n")]


async def test_game_review_streams_each_move_then_a_summary(server):
    events = await stream_review(server(FOOLS_MATE, FOOLS_MATE_EVALS))

    assert len(events) == 6
    assert events[-1] == {"done": True, "summary": "the summary"}
    board = chess.Board()
    board.push_san("e4")
    assert events[1] == {
        "move_number": 1, "color": "black", "move_san": "f6", "fen": board.fen(),
        "eval_cp": 30, "mate_in": None, "win_pct_before": 0.5427, "win_pct_after": 0.6519,
        "cp_loss": 80, "cp_loss_label": "mistake",
        "priority_tier": "STRATEGIC", "explanation": "about f6",
    }


async def test_reviewing_as_black_reports_evals_from_blacks_side(server):
    http = server(FOOLS_MATE, FOOLS_MATE_EVALS)
    white = (await stream_review(http, player_color="white"))[:-1]
    black = (await stream_review(http, player_color="black"))[:-1]

    f6, qh5 = black[1], black[4]
    assert f6["eval_cp"] == -30
    assert f6["win_pct_after"] < f6["win_pct_before"] < 0.5  # Black's own mistake
    assert (qh5["mate_in"], qh5["win_pct_after"]) == (-1, 0.0)  # Black is mated

    for w, b in zip(white, black):
        assert b["win_pct_after"] == pytest.approx(1 - w["win_pct_after"], abs=1e-3)
        # Labels and losses belong to whoever moved, so they don't depend on the reader.
        assert (b["cp_loss"], b["cp_loss_label"]) == (w["cp_loss"], w["cp_loss_label"])


AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


@pytest.mark.parametrize("choice,color,scores", [
    ({}, "black", [-30, -35, -40]),  # defaults to the side to move
    ({"player_color": "black"}, "black", [-30, -35, -40]),
    ({"player_color": "white"}, "white", [30, 35, 40]),
])
async def test_position_explorer_scores_are_for_the_player(server, choice, color, scores):
    http = server(FOOLS_MATE, FOOLS_MATE_EVALS)
    data = (await http.post(
        "/api/position-explorer/", {"fen": AFTER_E4, **choice}, content_type="application/json",
    )).json()
    assert data["player_color"] == color
    assert data["cp"] == scores[0] and [c["cp"] for c in data["candidates"]] == scores
    assert (data["win_pct"] < 0.5) == (color == "black")
    assert data["explanation"].endswith(color)


async def test_chat_knows_which_side_the_player_has(server, monkeypatch):
    http = server(FOOLS_MATE, FOOLS_MATE_EVALS)
    systems = []

    class Agent:
        async def run(self, messages, *, system, **kwargs):
            systems.append(system)
            return ChatResult(reply="ok")

    monkeypatch.setattr("api.views.get_chat_agent", Agent)
    await http.post("/api/position-chat/", {
        "fen": AFTER_E4, "messages": [{"role": "user", "content": "How am I doing?"}],
    }, content_type="application/json")
    assert "The player has the black pieces" in systems[0]
    assert "Evaluation: White is better by 0.30" in systems[0]


# --- What the LLM is told ---

async def test_narration_gives_the_players_expected_win():
    for color, line in (("white", "54% → 65%"), ("black", "46% → 35%")):
        engine, explainer = FakeEngine(FOOLS_MATE, FOOLS_MATE_EVALS), FakeExplainer()
        analyzer = GameAnalyzer(engine, explainer=explainer, headline_eval=True)
        moves = [m async for m in analyzer.analyze_pgn(FOOLS_MATE, player_color=color)]
        assert explainer.player_colors == {color}
        # Moves without commentary still join the conversation, from the same side.
        assert "player_expected_win: " + ("52%" if color == "white" else "48%") \
            in analyzer._conversation[0]["content"]
        f6 = moves[1]
        message = build_move_user_message(f6.context, f6.priority, 1, "black", color)
        assert f"player_expected_win: {line}" in message
        assert f"The player played **{color}**" in analyzer._system_prompt


async def test_explorer_prompt_is_written_for_the_player():
    moves, _, _ = await review(FOOLS_MATE, FOOLS_MATE_EVALS)
    f6 = moves[1]
    as_black = build_game_review_prompt(f6.context, f6.priority, "beginner")
    as_white = build_game_review_prompt(f6.context, f6.priority, "beginner", "white")
    assert "The player has the black pieces" in as_black
    assert "Side to move: black (the player)" in as_black
    assert "Player's expected win: 46%" in as_black
    assert "Side to move: black (the player's opponent)" in as_white
    assert "Player's expected win: 54%" in as_white
    for prompt in (as_black, as_white):
        assert "Evaluation: White is better by 0.30" in prompt


async def test_position_explorer_returns_analysis(server):
    http = server(FOOLS_MATE, FOOLS_MATE_EVALS)
    response = await http.post(
        "/api/position-explorer/", {"fen": chess.STARTING_FEN, "skill_level": "beginner"},
        content_type="application/json",
    )
    data = response.json()
    assert data["explanation"] == "explained for beginner white"
    assert (data["best_move"], data["cp"], data["priority_tier"]) == ("e4", 30, "STRATEGIC")
    assert [c["move"] for c in data["candidates"]] == ["e4", "d4", "Nf3"]


@pytest.mark.parametrize("path,body", [
    ("/api/game-review/", "not json"),
    ("/api/game-review/", "{}"),
    ("/api/position-explorer/", "{}"),
    ("/api/position-chat/", '{"fen": "x", "messages": []}'),
])
async def test_bad_requests_are_rejected(path, body):
    response = await AsyncClient().post(path, body, content_type="application/json")
    assert response.status_code == 400 and response.json()["error"]
