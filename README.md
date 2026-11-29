# Iszyodds V4.4.0 - Fixture-Bound, Integrity-First Predictions

Implements the 3-stage audit: (1) live fixture binding, (2) genuine data integrity, (3) anti-leakage backtesting.

## Reading the code (for learners)

All three Python files are commented for people reading them for the first time. Suggested order:

1. **`v3_logic.py`** — the model itself. Start with the module header, then `predict_v4_3()`
   (how a prediction is scored) and `calculate_bankroll_stake_v4_3()` (how the stake is sized).
2. **`data_fetcher_v4_3_2.py`** — the data layer. Read `fetch_team_data()` first; it is the
   strict-vs-lenient chain in one function. The file is split into numbered `SECTION`s.
3. **`app.py`** — the Streamlit UI. Read the three shared helpers (`run_prediction`,
   `show_source_msg`, `render_scan_result`), then the six tabs in order.

Key idea to keep in mind: every game dict carries a `source` label
(`api-football-verified` → `api-football-partial` → `llm-hallucinated` → `synthetic-fallback`).
Only the first is ever presented as verified, and that label is what drives the stake size.

## Data sources (v4.5.0) - verified data, or audited recall, or no prediction

**There is no mode toggle any more.** A single fixed chain runs on every request:

| # | Stage | What it is | How it is labelled |
| --- | --- | --- | --- |
| 1 | **API-Football** | factual provider data, used whenever a key works | `verified` |
| 2 | **LLM recall** | the model recalls real matches; the **verifier** audits them | `recalled + cross-checked` / `recalled (unverified)` |
| 3 | **nothing** | no trustworthy data available | *"no verified data, no prediction"* |

Fabricated random data is **no longer part of the prediction chain** - it was the cause of the
false "Bournemouth form collapse" warning - so no switch can turn a guess into a pick.

### How the LLM is used as a verifier (and what it cannot do)

The model's job changed from *invent plausible numbers* to **recall real matches, or abstain**:

- The prompt now demands recall, allows `null` for anything it does not know, and offers an
  explicit escape: `{"error": "INSUFFICIENT_KNOWLEDGE"}`. Refusing is a success.
- The parser **keeps unknowns as `null`** (never substitutes a default), drops games with no
  result, no date, a date at/after kickoff, or `confidence: "none"`.
- `verify_llm_games()` then rejects anything physically impossible (SOT > shots, goals without
  shots, xG/possession/Elo/rest outside plausible ranges).
- **Cross-check:** when an independent anchor exists, a recalled result must agree with it or
  the game is dropped. Two anchors are supported: a cross-provider statistic, and an optional
  second model pass (`VERIFIER_SECOND_OPINION=1`).
- **Confidence is capped by evidence.** A game with no anchor can never be "verified", no matter
  what the model claims - it stays `recalled (unverified)`, is badged in the UI, and keeps the
  capped stake.

> **Honest limit:** an LLM cannot verify a fact out of nothing. Without a genuine anchor a
> recalled score is still *unverified* - it is labelled and capped, not presented as fact. That
> is the most an LLM-only data path can honestly offer; the API remains the only source that
> may state a number as fact.

## Stage 1 - every prediction is bound to a real fixture
Selected fixture's **ID, league, kickoff in UTC and Africa/Lagos (WAT), status** are shown with the
prediction and stored in `prediction_history_v2.csv` together with model version, as_of, data
sources, data quality, prediction, stake, diff, data snapshots and (for finished matches) the result.

## Stage 2 - no fabricated statistics
API games are `api-football-verified` only when all required per-match stats (shots, SOT,
possession, passes) are genuinely returned by `/fixtures/statistics`. Missing fields stay `None`,
are listed in `missing_fields`, and shown in the UI - never replaced with invented defaults.
Partial games are `api-football-partial` → AI-mode. LLM (Groq/Ollama) is used for **explanations only** in strict; in lenient (AI-mode) it also supplies fixtures/stats.

## Stage 3 - no future-data leakage + backtesting
When a fixture is selected, form data is fetched with `before=<kickoff>` (API `to=` param + hard
cutoff), so past matches are predicted only from pre-kickoff information. The **🔬 Backtest** tab
runs a past date, predicts each finished match that way, and scores picks vs actual results.
The Logs tab can fill in H/D/A results for finished fixtures via `/fixtures?id=`.

## Engine
Genuine 80/20 blend, VENUE-SPECIFIC = 80% season form (last 15 games at that venue) + 20% last-5 form.
**Last 5 = last 5 HOME games for the home team; last 5 AWAY games for the away team - never mixed.**
When API data exists, else last-5 only. SOT weighting, xG overperformance penalty, rest days,
opponent-adjusted Elo, home bonus 1.5, threshold 5.0 for SURE. Unreproducible accuracy claims removed -
measure real accuracy with the Backtest tab.

Chain: API-Football VERIFIED → LLM recall audited by the verifier → NO prediction

## Live match sources (no more hardcoded lists; works on any day)

- "Today" is computed in **Africa/Lagos time** (`lagos_today()`) because API-Football dates are UTC - so late-evening Lagos matches never land on the wrong day.
- **🎯 Simple Match (default: 📅 Today's matches)** - shows **all unplayed matches of today, including live ones** (NS/1H/HT/2H/LIVE; finished games excluded) via `/fixtures?date=today`; also Manual entry, 🗓️ Past match (date picker, finished games only), 🔮 Future matches (next N days via `/fixtures?from=&to=`).
- **🛡️ Safe matches** - scans up to **10 matches of the chosen day** (default today; matches of that day that are not finished - for today/future only unplayed + live, finished excluded), predicts each with data as of its kickoff, and ranks by **data quality first** (verified API > partial API > LLM > synthetic = lowest hallucination probability), then by safety. In lenient mode the fixture list itself comes from the LLM when the API is down. If the exact API day is genuinely empty it **auto-widens +2 days**. API errors/quota (HTTP errors or 200-with-`errors`) are reported explicitly instead of "no fixtures found". A clearly labelled **SAMPLE** list is only a fallback when no data source works at all. Fixture responses are cached 5 min to protect the API quota.
- **💬 Ask** - 'Newcastle vs Everton', 'predict Arsenal vs Chelsea?', 'bet on X against Y' → prediction; "today's matches" / 'tomorrow' / '2026-11-05' → that day's fixture list (API in strict, LLM in lenient); **'predict any 3 matches on 2026-11-05' / 'top 5 games tomorrow' → actually runs predictions for the top N matches of that day** (`wants_prediction` + `parse_count`).

All filtered to popular leagues (PL, La Liga, Serie A, Bundesliga, Ligue 1, UCL...). Live data needs `API_FOOTBALL_KEY`; without it, strict mode FLAGs while lenient mode still works end-to-end on LLM data (AI-mode, 0.5% max).

## Configurable sources (edit in `data_fetcher_v4_3_2.py`)

`VERIFIED_SOURCES` - the ONLY providers that may be called "verified". Each is a documented,
machine-readable JSON API. Scraping targets such as forebet.com are deliberately excluded:
scraped HTML breaks without notice, may breach the site's terms, and hands number-extraction
to an LLM (the exact failure mode behind the false form warning).

| key | provider | good for | free tier |
| --- | --- | --- | --- |
| `api-football` | API-Football | fixtures, results, per-match stats (shots, possession, passes, xG) | ~100 req/day |
| `football-data` | football-data.org | fixtures, results, standings (top leagues) | 10 req/min |
| `thesportsdb` | TheSportsDB | fixtures, teams, badges | generous |

Verifier knobs (env vars):

    VERIFIER_SECOND_OPINION=1    # ask a second model pass to cross-check recalled results
    LLM_MIN_GAMES=3              # usable recalled games required before a prediction

Model lists (env-overridable, comma-separated, in preference order):

    GROQ_MODELS="openai/gpt-oss-120b,openai/gpt-oss-20b"
    GEMINI_MODELS="gemini-3.8-flash,gemini-3.5-flash-lite"

These are pinned on purpose: the free-tier Gemini pair is `gemini-3.8-flash` (primary) then
`gemini-3.5-flash-lite` (larger quota, used when the primary is rate-limited). Pinned IDs keep
a run reproducible, and a retired ID now fails loudly with the model name instead of silently.
The older IDs (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `gemini-2.5-*`) were retired
upstream in 2026 and returned HTTP 404 - which is what started the chain that ended in
fabricated numbers.

### Local (your PC):
pip install -r requirements.txt --only-binary :all:
ollama run llama3.2  # in separate terminal
streamlit run app.py

### Deployment checks (run these before you redeploy)

    pip install -r requirements.txt
    python tests/test_deploy.py    # imports line up + requirements declared
    python tests/test_app.py       # the app really renders all six tabs

`tests/test_deploy.py` exists because a deployment once failed with:

    ImportError: cannot import name 'DataQualityError' from 'v3_logic'

That traceback pointed at `app.py`, but the cause was **stale files in the deployment**:
a new `app.py` running against an older `v3_logic.py`. The check fails the build instead of
the app. Fixing a deployment that already shows this error:

1. In Streamlit Cloud: **Reboot app** (or Manage app → Reboot). That is usually enough.
2. Still failing? **Clear cache**, or delete and redeploy the app, so the whole repo is
   re-cloned rather than reused.
3. Confirm the deployed branch is `master` and that its head is `491a233` or later.
4. `__pycache__/` is git-ignored, so stale bytecode is not the cause - it is stale files.

### Cloud (Vercel / Streamlit Cloud / Render):
1. Push to GitHub
2. Add secrets in dashboard:
   API_FOOTBALL_KEY = "..."
   GROQ_API_KEY = "gsk_..."
   GOOGLE_API_KEY = "AIza..."   # optional: Gemini Flash fallback when Groq is down/exhausted
3. Deploy - app auto-detects no Ollama, uses Groq Cloud + API-Football VERIFIED

### Safety:
- Recalled (LLM) data is never shown as verified and never takes a full stake
- Cloud LLM chain: **Ollama (local) -> Groq (openai/gpt-oss-120b -> openai/gpt-oss-20b) -> Gemini Flash (gemini-3.8-flash -> gemini-3.5-flash-lite)**, used for explanations and (optionally) fixture listing. Add `GOOGLE_API_KEY` (or `GEMINI_API_KEY`, an AIza... key from Google AI Studio) to secrets so Gemini takes over automatically when Groq fails or exhausts its free tier (HTTP 429). Gemini Flash models are free with daily quotas (429 / RESOURCE_EXHAUSTED when exhausted, resets daily)
- Groq free tier is exhaustible per model/org (HTTP 429, resets 00:00 UTC). The app falls back to a smaller model on 429 and shows a clear quota message; run Ollama locally for unlimited AI-mode
- API-Football VERIFIED = 2% SURE
- No verified data = no prediction, 0% stake - bankroll protected

### Files:
- .streamlit/secrets.toml - private keys (in .gitignore, never commit)
- team_ids.json - cache saves API calls
- flagged_matches.csv - auto logs matches that could not be predicted
- prediction_history.csv - auto logs predictions

### 🔐 Key hygiene:
Never commit API keys. Keep them in `.streamlit/secrets.toml` (git-ignored) or in environment
variables, and set them per-environment (local, Streamlit Cloud, Render, Vercel) in the
dashboard. If a key is ever exposed, revoke it in the provider dashboard and issue a new one.
