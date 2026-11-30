# Iszyodds V5.2.1 — LLM-based, multi-source verified predictions

Two ideas drive this version:

1. **No football-website API.** There is no API-Football client, key, quota or subscription
   anywhere in the project. Fixtures and results come from **free open-data providers**;
   per-match detail comes from **LLM recall**.
2. **Nothing is verified until independent sources agree.** The same question is put to several
   different model families, and their answers are audited against open data. Where the evidence
   is weak, the app says so — or refuses to predict.

Implements the 3-stage audit: (1) live fixture binding, (2) genuine data integrity, (3) anti-leakage backtesting.

## Reading the code (for learners)

All files are commented for people reading them for the first time. Suggested order:

1. **`v3_logic.py`** — the model itself. Start with the module header, then `predict_v4_3()`
   (how a prediction is scored) and `calculate_bankroll_stake_v4_3()` (how the stake is sized).
2. **`sources.py`** — the free open-data layer: two providers, one normalised fixture shape,
   short caching so the free rate limits are respected.
3. **`consensus.py`** — the audit. `merge_sources()` takes each model's recall, rejects
   impossible values, drops disagreements, and stamps every game with a trust label.
4. **`data_fetcher_v4_3_2.py`** — the data chain. Read `fetch_team_data()` first: multi-model
   recall + open-data anchor + consensus audit, in one function. The file is split into numbered
   `SECTION`s.
5. **`app.py`** — the Streamlit UI. Read the three shared helpers (`run_prediction`,
   `show_source_msg`, `render_scan_result`), then the six tabs in order.

Key idea to keep in mind: every game dict carries a `source` label
(`consensus-verified` → `consensus-checked` → `consensus-single`). Only the first is ever
presented as verified, and that label is what drives the stake size.

## Data sources (v5.1.0) — open data first, then multi-model consensus

**There is no mode toggle.** A single fixed chain runs on every request:

| # | Stage | What it is | How it is labelled |
| --- | --- | --- | --- |
| 1 | **Open data** | football-data.org / TheSportsDB: fixtures, kickoffs, final results | *the anchor* |
| 2 | **Multi-model recall** | two independent families (Groq and Google Gemini) answer the same question, each queried separately | — |
| 3 | **Consensus** | agreement is evidence; disagreement is dropped; the anchor outranks consensus | `verified` / `cross-checked` / `single source` |
| 4 | **nothing** | no trustworthy data available | *"no prediction"* |

Fabricated random data is **not part of the prediction chain** — it was the cause of the false
"Bournemouth form collapse" warning — so no switch can turn a guess into a pick.

### The trust ladder, precisely

| Label | Condition | Stake |
| --- | --- | --- |
| `consensus-verified` | the open-data anchor has a **recorded result** (used directly — no model needed), or models recall it and the anchor confirms | full |
| `consensus-checked` | 2+ independent model families agree (a clear majority counts); no anchor covers that competition | normal |
| `consensus-single` | one source only — recorded, never called verified | capped |
| `consensus-disputed` | sources disagreed and nothing settled it — **kept and labelled**, majority answer (always one a source actually recalled, never an average) | capped |
| *(dropped)* | nothing returned, or the open data **contradicts** the recall, or impossible values | no pick |

### Coverage: why matches are no longer hidden

Two rules used to make matches vanish, and both are gone in v5.1.0:

1. **The anchor was only a veto.** Models were asked to *remember* results and open data could
   only reject the memories. Now the anchor is asked **first**: a provider's recorded score is
   used directly, and if it supplies enough games the models are not called at all — faster, more
   reliable, and immune to a rate-limited free model.
2. **Disagreement hid the match.** If two models remembered different scores, the game was
   dropped and you saw nothing. It is now kept as `consensus-disputed` at the bottom of the
   ladder with the capped stake. Hiding it did not make the app more honest, only less useful:
   you can judge a badged weak pick, but you cannot judge a match that is not there.

What still stops a pick: nothing retrieved at all, fewer than `LLM_MIN_GAMES` audited games, an
impossible value, or an open-data result that **contradicts** the recall. A recorded score
outranks any memory, so that last case is dropped rather than averaged.

Rules enforced in `consensus.merge_sources()`:

- Games are matched between sources by **`(date, venue)`**, so two models are compared on the
  same match rather than on two different memories.
- **Impossible values are rejected** per field, and incoherent games are rejected outright
  (`SOT > shots`, `goals > 0` with `shots == 0`, xG/possession/Elo/rest outside plausible ranges).
- **Detail fields are medians over agreeing sources**, and stay `None` when only one source has
  them. They are never defaulted — that is the difference between "verified data" and "a guess
  dressed up as data".
- **An anchor outranks consensus.** If the models and the open data disagree on a result, the
  game is dropped rather than averaged. If models disagree with each other, the game is kept
  but labelled `disputed` with the majority answer — never an invented average.

> **Honest limits.** Consensus is not truth: two models can share the same wrong memory, which is
> why `cross-checked` is deliberately weaker than `verified`, and `disputed` is weaker still. An anchor confirms *results*, not
> performance detail (xG, shots, possession have no free open-data source at this tier, so they
> are usually `None` and are listed in `missing_fields`). football-data.org's free tier covers
> major competitions only, so minor leagues typically land at `cross-checked` or `single source`.

## Stage 1 — every prediction is bound to a real fixture
Selected fixture's **ID, league, kickoff in UTC and Africa/Lagos (WAT), status** are shown with the
prediction and stored in `prediction_history_v2.csv` together with model version, as_of, data
sources, data quality, prediction, stake, diff, data snapshots and (for finished matches) the result.

## Stage 2 — no fabricated statistics
Every game carries its trust label and its `missing_fields`. Missing values stay `None`, are shown
in the UI, and are skipped by the maths — never replaced with invented defaults. Each game also
records which models contributed to it (`contributors`) and why it got its label (`verify_note`),
so a pick can be audited after the fact.

## Stage 3 — no future-data leakage + backtesting
When a fixture is selected, form data is fetched with `before=<kickoff>`, so past matches are
predicted only from pre-kickoff information. The cutoff is enforced **twice**: on the recalled
games and again on the anchor's dates. The **🔬 Backtest** tab runs a past date, predicts each
finished match that way, and scores picks vs actual results — skipping any match without a real
final score instead of counting it as a win. The Logs tab fills in H/D/A results from open data.

## Engine
Genuine 80/20 blend, VENUE-SPECIFIC = 80% season form (last 15 games at that venue) + 20% last-5 form,
where that much audited data exists; otherwise last-5 only.
**Last 5 = last 5 HOME games for the home team; last 5 AWAY games for the away team — never mixed.**
SOT weighting, xG overperformance penalty, rest days, opponent-adjusted Elo, home bonus 1.5,
threshold 5.0 for SURE. Unreproducible accuracy claims removed — measure real accuracy with the
Backtest tab.

Chain: open-data anchor + multi-model consensus → trust label → stake → NO prediction if the
evidence is not there.

## Live match sources (works on any day, with or without a provider key)

- "Today" is computed in **Africa/Lagos time** (`lagos_today()`) because providers publish UTC — so late-evening Lagos matches never land on the wrong day.
- **🎯 Simple Match (default: 📅 Today's matches)** — shows **all unplayed matches of today, including live ones** (NS/1H/HT/2H/LIVE; finished games excluded); also Manual entry, 🗓️ Past match (date picker, finished games only), 🔮 Future matches (next N days, one range request). When no provider returns fixtures the tab says so and falls back to manual entry instead of inventing a list.
- **🛡️ Safe matches** — scans up to **10 matches of the chosen day**, predicts each with data as of its kickoff, and ranks by **data quality first** (verified > cross-checked > single source), then by safety. If the exact day is genuinely empty it **auto-widens +2 days** through the same providers. Provider errors, rate limits and missing keys are reported explicitly instead of "no fixtures found". A clearly labelled **SAMPLE** list appears only when no source works at all. Responses are cached 10 minutes to respect the free limits.
- **💬 Ask** — 'Newcastle vs Everton', 'predict Arsenal vs Chelsea?', 'bet on X against Y' → prediction; "today's matches" / 'tomorrow' / '2026-11-05' → that day's fixture list; **'predict any 3 matches on 2026-11-05' / 'top 5 games tomorrow' → actually runs predictions for the top N matches of that day** (`wants_prediction` + `parse_count`).

## Configurable sources (edit in `data_fetcher_v4_3_2.py` → `VERIFIED_SOURCES`)

The providers that may be called "verified". Each is a documented, machine-readable JSON API.
Scraping targets such as forebet.com are deliberately excluded: scraped HTML breaks without
notice, may breach the site's terms, and hands number-extraction to an LLM (the exact failure
mode behind the false form warning).

| key | provider | good for | free tier |
| --- | --- | --- | --- |
| `football-data` | football-data.org | fixtures, results (major competitions) | free token, 10 req/min |
| `thesportsdb` | TheSportsDB | fixtures, results, team metadata (wider coverage, thinner detail) | free public key `3` |

`thesportsdb` works with **no configuration at all**; `football-data` needs a free token.

## Where do I put my football-data.org token?

Three places work — the app checks them in this order, so any one of them is enough:

| Where | Best for | How |
| --- | --- | --- |
| `.streamlit/secrets.toml` | running locally | copy the template, paste the value |
| Streamlit Cloud dashboard | the deployed app | **Settings → Secrets**, paste the same lines |
| environment variable | Render / Docker / CI | `export FOOTBALL_DATA_KEY=...` |

**Local, step by step:**

    cp .streamlit/secrets.example.toml .streamlit/secrets.toml
    # open .streamlit/secrets.toml and replace the placeholder:
    #   FOOTBALL_DATA_KEY = "your-real-token-here"
    streamlit run app.py

`secrets.toml` is **git-ignored**; `.streamlit/secrets.example.toml` is the committed
template (all placeholders, no real values). Never put the real token in the template.

**Streamlit Cloud:** open your app → **⋮ → Settings → Secrets**, then paste:

    FOOTBALL_DATA_KEY = "your-real-token-here"

Save, and the app reboots automatically. Secrets there are per-app and are *not* read from
the repo, which is exactly why the file must never be committed.

**Verify it — don't assume.** In the sidebar press **🔌 Test the open-data keys**. It makes
one real request and reports the literal answer, which distinguishes the three failures that
otherwise look identical:

- ✅ `football-data.org key works (12 competitions visible)` — you are done.
- ❌ `rejected the key (HTTP 401/403)` — mistyped, or the token is not active yet. Copy it
  again from **football-data.org/client/admin**; no spaces, and no quotes *inside* the value.
- ❌ `Rate limited (HTTP 429)` — the free tier allows 10 requests/minute; wait a minute.

A configured-but-broken key is worse than no key: the anchor silently returns nothing and
every pick quietly drops a tier. That button exists so you can tell the difference.

Knobs (env vars):

    FOOTBALL_DATA_KEY=...        # free token from football-data.org (optional but recommended)
    THESPORTSDB_KEY=3            # default: the free public key
    LLM_MIN_GAMES=3              # usable recalled games required before a prediction

Model lists (env-overridable, comma-separated, in preference order):

    GROQ_MODELS="openai/gpt-oss-120b,openai/gpt-oss-20b"
    GEMINI_MODELS="gemini-3.8-flash,gemini-3.5-flash-lite"

These are pinned on purpose: the free-tier Gemini pair is `gemini-3.8-flash` (primary) then
`gemini-3.5-flash-lite` (larger quota, used when the primary is rate-limited). Pinned IDs keep
a run reproducible, and a retired ID now fails loudly with the model name instead of silently.
The older IDs (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `gemini-2.5-*`) were retired
upstream in 2026 and returned HTTP 404 — which is what started the chain that ended in
fabricated numbers.

**Independent families matter.** Consensus only means something when the sources are actually
different models. Two passes of the same model agreeing with itself is not a cross-check.

### Local (your PC):
pip install -r requirements.txt --only-binary :all:
cp .streamlit/secrets.example.toml .streamlit/secrets.toml   # then fill in your keys
streamlit run app.py

### Turning off the failing Vercel checks

PRs on this repo show two red `Vercel – iszyodds` checks. They are **not caused by the code**:
they come from the Vercel **GitHub App**, which posts a status on every commit and tries to
build a Streamlit app as if it were a Node project. Because the checks are posted by the app
(`vercel[bot]`) rather than by a file in this repository, no commit can switch them off.

Remove them once, from the GitHub side:

1. **github.com/settings/installations** → find **Vercel** → *Configure*.
2. Either **Uninstall** it, or under *Repository access* choose **Only select repositories**
   and drop `Iszyodds`. Saving is enough — the next PR will not show the checks.
3. Optional: delete the stale project at **vercel.com** → project → *Settings* → *Delete*.

If "Vercel Preview Comments" still runs, untick it under
**github.com/settings/applications** → Vercel → *Repository access*.

This app deploys to **Streamlit Cloud**, which is where Streamlit apps actually run; Vercel
serves static sites and Node/serverless functions and cannot run `streamlit run app.py`.

### Deployment checks (run these before you redeploy)

    pip install -r requirements.txt
    python tests/test_deploy.py    # imports, declarations, no API-Football leftovers, trust ladder
    python tests/test_app.py       # the app really renders all six tabs

`tests/test_deploy.py` exists because a deployment once failed with:

    ImportError: cannot import name 'DataQualityError' from 'v3_logic'

That traceback pointed at `app.py`, but the cause was **stale files in the deployment**:
a new `app.py` running against an older `v3_logic.py`. The check fails the build instead of
the app. Fixing a deployment that already shows this error:

1. In Streamlit Cloud: **Reboot app** (or Manage app → Reboot). That is usually enough.
2. Still failing? **Clear cache**, or delete and redeploy the app, so the whole repo is
   re-cloned rather than reused.
3. Confirm the deployed branch is `master` and that its head is `e7a0c1f` or later.
4. `__pycache__/` is git-ignored, so stale bytecode is not the cause — it is stale files.

### Cloud (Streamlit Cloud / Render):
1. Push to GitHub
2. Add secrets in dashboard:
   FOOTBALL_DATA_KEY = "..."     # the open-data anchor (recommended: free, 10 req/min)
   GROQ_API_KEY = "gsk_..."      # one LLM family
   GOOGLE_API_KEY = "AIza..."    # a DIFFERENT LLM family (this is what cross-checking needs)
3. Deploy — the app uses Groq + Gemini for recall, with the open-data
   providers as the anchor. **No football-website API key is needed or read anywhere.**

### Safety:
- Recalled data is never shown as verified unless the open-data anchor confirms it
- `cross-checked` and `single source` results are badged and keep the capped stake
- **Two independent sources, not one chain.** Groq (`openai/gpt-oss-120b` -> `openai/gpt-oss-20b`) and Google Gemini (`gemini-3.8-flash` -> `gemini-3.5-flash-lite`) are asked *separately*, because agreement between different families is evidence and a failover chain never yields two opinions. Add `GOOGLE_API_KEY` (or `GEMINI_API_KEY`, an `AIza...` key from Google AI Studio) for the second source. Gemini Flash models are free with daily quotas (429 / RESOURCE_EXHAUSTED when exhausted, resets daily)
- Each Groq/Gemini free tier is exhaustible per model/org (HTTP 429, resets 00:00 UTC). The app falls back to the smaller model on 429 and shows a clear quota message. With only one key configured the app still works; recalled results are simply labelled `single source` instead of `cross-checked`
- **No local model.** The Ollama path was removed in v5.2.0: on a hosted deployment `localhost` is the server, not your machine, so the probe could only ever fail - it added a 2-second hang on every page load and a badge that was always red
- Verified = 2% SURE; no verified data = no prediction, 0% stake — bankroll protected

### Files:
- .streamlit/secrets.toml - private keys (in .gitignore, never commit)
- team_ids.json - cache saves provider calls
- flagged_matches.csv - auto logs matches that could not be predicted
- prediction_history.csv - auto logs predictions

### 🔐 Key hygiene:
Never commit keys. Keep them in `.streamlit/secrets.toml` (git-ignored) or in environment
variables, and set them per-environment (local, Streamlit Cloud, Render) in the
dashboard. If a key is ever exposed, revoke it in the provider dashboard and issue a new one.
Prefer keys with the narrowest scope and shortest lifetime that still do the job.
