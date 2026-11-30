# IszyPred v6.0.0 — deterministic predictions from verified data

Football predictions computed from real match statistics with a Poisson scoreline model.
Language models write prose. They do not produce fixtures, results, statistics or
probabilities.

> **What changed in v6.0.0.**
> The previous version asked language models for fixture lists, form and scores, then tried
> to police the answers with a consensus ladder. That is the wrong shape: a model that
> misremembers a fixture has no way to be corrected, and a match with one side unverified
> was dropped entirely. v6 inverts it. A provider (API-Football) supplies the data, a local
> database stores it canonically, a deterministic pipeline computes features, and a Poisson
> model produces the probabilities. The model's role shrinks to one optional paragraph,
> validated and clearly labelled.

---

## Reading the code (for learners)

Read the files in this order; each one only needs the ones before it.

| File | What it does | Why it exists |
|---|---|---|
| `provider_apifootball.py` | Talks to API-Football: fixtures, statistics, history, H2H, injuries, lineups | One place that knows the provider's JSON, headers, quota and errors |
| `canonical.py` | Stores fixtures/statistics in SQLite with a stable key | So a match has one identity, never a name matched by guesswork |
| `features.py` | Turns stored results into form numbers | Deterministic, weighted, and cut strictly before kickoff |
| `predictor.py` | Poisson scoreline model | The maths. No network, no model, no randomness |
| `explain.py` | Optional Gemini prose about finished numbers | Presentation only; cannot alter a probability |
| `validation.py` | The single gate: may this fixture be predicted? | One place for the status/flag/kickoff rules, so the UI and engine cannot disagree |
| `pipeline.py` | Sequences the above and guards the edges | Where sync, refresh and refusal decisions live |
| `backtest.py` | Scores the engine on stored results | So performance claims are measured, not asserted |
| `app.py` | The Streamlit UI | Formats results; computes nothing |

`legacy/` holds the previous engine, untouched, for comparison. Nothing imports it.

---

## How a prediction is produced

```
API-Football  ──▶  canonical store  ──▶  features  ──▶  Poisson model  ──▶  UI
 (fixtures,        (SQLite, UNIQUE       (windows 5/6/    (1X2, O/U, BTTS,      (labels
  results,          on provider+id,       10/15, recency   DC, scorelines,       + reasons)
  statistics)       change history)       weighted)        confidence)
                                                                 │
                                                     explain.py (optional)
                                                     prose about the numbers
```

### 1. The fixture comes from the provider

Every match has an API-Football fixture ID. If the provider does not have it, it is not
shown. There is no demo match list, no seeded team table, and no code path that constructs
a fixture from a name.

### 2. Stored once, canonically

Fixtures are keyed by `(provider, provider_fixture_id)`, so syncing the same day twice is a
no-op (`unchanged`). Two behaviours matter more than they look:

- **Reschedules** are recorded in `fixture_changes` with the old and new kickoff, instead of
  the row silently moving.
- **Contradictions** — the provider saying a different home team than it said before — flag
  the record (`suspended=1`) and leave the original intact. A flagged fixture produces no
  prediction until it is resolved. Overwriting it would mean the displayed match and the
  predicted match could drift apart.

### 3. Features are measured, never assumed

For each side the engine averages recent matches with a recency weight, over a window of 5,
6, 10 or 15 matches. The cutoff is applied in SQL (`kickoff_utc < before`), so no feature
can see the future — not by convention, but because the row is not returned.

Missing data stays missing. If the provider published shots for 2 of 5 matches, the shots
average uses 2 and reports `n_shots: 2`; it is not padded to 5 and not replaced with a
league average.

### 4. The model

Attack and defence strengths are ratios against the league's own scoring rate — not against
an invented constant. They build a scoreline probability matrix, and every market is a sum
over that matrix, which is why the markets are consistent with each other:

| Market | Derived as |
|---|---|
| Home / Draw / Away | Sum of the matrix in each region |
| Over / Under 1.5, 2.5, 3.5 | Sum below/above each goal total |
| Both teams to score | Sum where both sides score |
| Double chance 1X, 12, X2 | Two of the three regions (these sum to 200%, not 100%) |
| Correct score | The matrix cells themselves, ranked |

### 5. Small samples are shrunk

A ratio built from three matches is mostly noise, and multiplying attack by defence
compounds the error. The backtest caught this concretely: predictions of **91%** that came
true **33%** of the time. The fix is standard shrinkage toward the league average:

```
k = n / (n + 10)
strength = 1 + k × (raw_ratio − 1)
```

At 3 matches `k ≈ 0.23` (barely trusts the estimate); at 15 matches `k = 0.60`. The same
example now gives 51%.

### 6. Refusal is a feature

The engine declines rather than guesses, and says which input was missing:

- fewer than 3 qualifying matches for either side;
- no league baseline (fewer than 20 finished matches in the competition);
- the match is postponed, cancelled or already finished;
- the record is flagged as contradictory.

One side lacking data does not remove the fixture from a day card — that fixture gets a
stated reason while the others are still predicted. This is the specific bug v6 exists to
fix.

### 7. Language models only explain

`explain.py` receives a trimmed JSON payload of the *finished* result. The reply is checked
before display: any number not present in the payload marks it as hallucinated and the text
is discarded. With no key, the prediction is unchanged and the panel simply says so.

---

## Configuration

Copy the template and fill in the key:

```bash
cp .streamlit/secrets.example.toml .streamlit/secrets.toml
```

| Key | Required | Purpose |
|---|---|---|
| `API_FOOTBALL_KEY` | **yes** | Fixtures, results, statistics. Get one at [dashboard.api-football.com](https://dashboard.api-football.com/register) |
| `GOOGLE_API_KEY` | no | Optional AI summary. Get one at [aistudio.google.com](https://aistudio.google.com/apikey) |
| `FOOTBALL_DATA_KEY` | no | Secondary open-data source |
| `THESPORTSDB_KEY` | no | Secondary open-data source |

On Streamlit Cloud, paste the same `KEY = "value"` lines into **Settings → Secrets**.

### The free tier and quota

API-Football's free plan allows roughly 100 requests per day. The app is built around that:

- fixtures are cached for 5 minutes, static data for 24 hours;
- statistics already stored are **never** re-requested;
- a statistics request that came back empty is remembered, so a guaranteed failure is not
  retried;
- HTTP 429 is reported to the user instead of being retried into the ground;
- league-baseline backfill stops as soon as the baseline is satisfied.

The sidebar shows remaining quota, and "Test the connection" makes one real call.

---

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Tests

```bash
python tests/test_deploy.py      # imports, dependencies, architecture rules
python tests/test_pipeline.py    # provider -> store -> features -> prediction, end to end
python tests/test_markets.py     # per-market readiness and team fairness
python tests/test_models.py      # the four model families and the ensemble gate
python tests/test_app.py         # the Streamlit page actually runs
```

`test_pipeline.py` drives the whole system with a simulated provider that mirrors the real
JSON shape, status codes, `errors` object and quota headers. It covers idempotent sync,
conflict flagging, missing statistics, leakage prevention, all four refusal paths, quota
handling and the hallucination filter.

### Hosting

This is a Python/Streamlit application and is hosted on Streamlit, not Vercel. The repository
still has the Vercel GitHub App installed from an earlier experiment, so `vercel.json` turns
automatic deployments off: Vercel cannot build a Streamlit app, and every push was reporting a
failed check that had nothing to say about this code. Removing the Vercel app from the
repository is the real fix; the config file keeps the noise away until that happens.

---

## What this model does not do

Stated plainly, because a prediction app that oversells is worse than none:

- **Statistics are matched to the right team by id, not by position.** The provider
  labels each row with a team id; the client uses it, so a change in response ordering
  cannot silently swap a side's numbers.
- **It does not know team news.** Injuries and lineups are available from the provider in
  `provider_apifootball.py`, but they are not yet inputs to the model.
- **It does not suggest stakes.** A stake needs a real price and a measured edge; neither is
  invented here.
- **It does not use bookmaker odds**, so it makes no "value bet" claim.
- **Confidence is about completeness, not certainty.** A 60% favourite loses four times in
  ten.
- **No accuracy figure is claimed in this document.** Run the Backtest tab: it scores stored
  predictions chronologically against real results and reports log loss, Brier score and
  calibration. If a number is not produced there, it is not stated here.

---

## Repository layout

```
app.py                     Streamlit UI
pipeline.py                sync + predict orchestration
validation.py              the single predictability gate (Phase 8)
provider_apifootball.py    API-Football client (Transport, quota, mapping)
canonical.py               SQLite store: fixtures, statistics, changes, sync log
features.py                deterministic feature engineering
predictor.py               Poisson engine
explain.py                 optional Gemini prose, validated
backtest.py                chronological evaluation
legacy/                    the v5 engine, preserved and unused
tests/                     deploy guard, pipeline test, app test
```

`iszyodds.db` is created on first run and git-ignored: it is a cache that rebuilds itself.

---

## Key hygiene

- `secrets.toml` is git-ignored. Only `secrets.example.toml` with placeholders is committed.
- Keys are read from Streamlit secrets, then the environment, then the file — never written
  to disk by the app and never logged.
- If a key is ever exposed, rotate it at the provider. A key committed once should be
  treated as public forever, regardless of later deletions.
