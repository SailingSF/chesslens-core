# ChessLens Core

**Run chess.com-style game reviews on your own computer.** [ChessLens](https://chesslens.ai) is an open-source chess analysis engine that uses [Stockfish](https://stockfishchess.org/) and LLMs to classify every move in a game — best, excellent, good, inaccuracy, mistake, blunder, brilliant, great, miss — the same categories chess.com uses, with plain-language explanations of what went wrong (or right) and why in order to narrate your reviews and explain why particular moves perform better so that you can improve..

No subscription required. Your games, your hardware, your analysis.

---

## Quick Start

You need **Python 3.12+** and an **Anthropic API key** ([sign up](https://console.anthropic.com/)) or an **OpenAI API key** ([sign up](https://platform.openai.com/)). Analysis typically costs a few cents per game.

```bash
# 1. Clone and install
git clone https://github.com/SailingSF/chesslens-core.git
cd chesslens-core
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Add your API key
cp .env.sample .env
# Edit .env and replace sk-ant-... with your real key

# 3. Download Stockfish (default: 16.1, same version chess.com uses)
python manage.py install_stockfish

# 4. Run
python manage.py migrate
python manage.py runserver
```

Open [http://localhost:8000](http://localhost:8000), paste a PGN, and get a full move-by-move review.

### Installing Stockfish yourself

`install_stockfish` downloads the official binary into `./engines/`. If you'd rather install it yourself, any of these work — ChessLens discovers binaries from `./engines/`, `$STOCKFISH_DIR`, and your `PATH`:

- **Mac:** `brew install stockfish`
- **Linux:** `sudo apt install stockfish`
- **Windows:** [download](https://stockfishchess.org/download/) and drop the `.exe` into `./engines/`

To run multiple versions side-by-side, drop each binary into `./engines/` (e.g. `stockfish-16.1`, `stockfish-17`). The UI shows a dropdown so you can pick which one to analyze with. Verify discovery with `python manage.py list_engines`.

---

## What You Get

### Game Review
Paste a PGN and get a chess.com-style review. Every move is classified using an Expected Points model calibrated against chess.com's Classification V2 system. Moves that matter get plain-language explanations from the AI model you choose, adjusted to your skill level.

### Position Explorer
Paste a FEN for one-shot analysis of any position: top candidate moves, priority assessment, and a natural-language explanation.

---

## How It Works

Four layers:

1. **Chess Engine** (`chess_engine/`) — Stockfish process pool, one per binary version.
2. **Context Assembly** (`analysis/`) — opening ID, tactical patterns, pawn structure, threat narrative.
3. **Priority Classifier** (`analysis/priority.py`) — pure logic; categorizes positions as CRITICAL, TACTICAL, or STRATEGIC.
4. **Explanation Layer** (`explanation/`) — calls the selected AI provider with structured context. The LLM never calculates — it only narrates what Stockfish found.

Stockfish evaluations are converted to win probabilities via a sigmoid function, and the EP loss between the best and played move drives classification. Parameters are calibrated against chess.com using Stockfish 16.1 with 1M-node searches.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Claude API key (required if you want to use a Claude model). |
| `OPENAI_API_KEY` | — | OpenAI API key (required if you want to use a GPT/o-series model). |
| `STOCKFISH_DIR` | — | Extra directory to scan for Stockfish binaries. |
| `STOCKFISH_DEFAULT_ENGINE` | — | Preferred engine id / version substring (else first 16.1 match). |
| `STOCKFISH_DEFAULT_NODES` | `500000` | Nodes per search. |
| `STOCKFISH_DEFAULT_MULTIPV` | `3` | Candidate lines per search. |
| `STOCKFISH_PV_LENGTH` | — | Truncate PVs to N plies (off by default). |
| `STOCKFISH_PV_END_NODES` | — | Re-evaluate PV endpoints with this node budget. |
| `STOCKFISH_PLAYED_MOVE_NODES` | — | `searchmoves` budget for moves outside top-N. |
| `DEBUG` | `True` | Django debug mode. |

---

## Adding an AI Provider

Anthropic and OpenAI work out of the box. Any service with an OpenAI Chat Completions or Anthropic Messages compatible API takes two steps:

1. **Add an entry to `PROVIDERS`** in [`config/llm_models.py`](config/llm_models.py). The key is a short id using lowercase letters, digits and hyphens. Set `api` to `"openai-chat"` for Chat Completions or `"anthropic"` for Messages.
2. **Restart the server**, pick the provider on the home page and save your API key there. Or put the key in `.env` under the name you gave `key_env`.

The model list is fetched from the provider, so there are no models to maintain. The service needs a models endpoint, and models need tool calling for the Position Explorer chat.

### Example: OpenRouter

One key for many vendors. The pattern picks which vendors to list, and skips non-text and Pro models and variants such as `:batch`.

```python
    "openrouter": Provider(
        label="OpenRouter",
        api="openai-chat",
        base_url="https://openrouter.ai/api/v1",
        key_env="OPENROUTER_API_KEY",
        key_placeholder="sk-or-v1-…",
        default_model="anthropic/claude-sonnet-5.6",
        model_pattern=(
            r"(anthropic|deepseek|google|meta|mistralai|openai|qwen)/"
            r"(?!.*(banana|cyber|image|lyria|-pro$))[^:]+"
        ),
    ),
```

OpenRouter's model list is public, so the picker can't detect a wrong key. If explanations come back blank, check the server log for a 401.

### Example: Gemini

The pattern hides older generations and non-text models.

```python
    "gemini": Provider(
        label="Google Gemini",
        api="openai-chat",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        key_env="GEMINI_API_KEY",
        default_model="gemini-helium",
        model_pattern=r"gemini-(?![12]\b)(?!.*(audio|banana|computer|embedding|image|live|robotics|tts)).+",
    ),
```

### Optional fields

| Field | Use it to |
|---|---|
| `model_pattern` | Limit the list to model ids that fully match this regex. |
| `preferred_tier` | Preselect the newest model with this word in its id (e.g. `"sonnet"`). Otherwise `default_model` is preselected. |
| `supports_effort` | Set to `False` if the API rejects a reasoning-effort setting. |

Models released in the last six months are shown. If a provider doesn't report release dates, all matching models are.

---

## Tests

```bash
pytest
```

Unit tests run without Stockfish or an API key.

---

## Docker

```bash
echo "ANTHROPIC_API_KEY=sk-ant-your-key-here" > .env
docker compose up
```

App at [http://localhost:8000](http://localhost:8000).

---

## Also in this repo

- **`tests/optimize_classification.py`** — parameter optimizer used to tune the classification model against chess.com ground truth. Development tool.
- **`chesscom-review-download/`** — browser bookmarklet that exports chess.com review data as CSV, used to generate optimizer ground truth.
