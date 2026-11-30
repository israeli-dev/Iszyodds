# v6.0.0 — Technical Report

**Live Data Infrastructure & Deterministic Prediction Engine**
Repository `israeli-dev/Iszyodds` · branch `arena/6ebd028d-iszyodds` · base `ea0dcb9`

---

## 1. Summary

v6.0.0 replaces the architecture the project had been built on. Previously, language
models **were** the data source: a model was asked for a fixture, a result or a form
record, and its answer became the pick. A consensus ladder then tried to police those
answers after the fact.

That design fails in a specific, visible way. If a model misremembers a fixture there is
nothing to correct it against, and if one side of a match has no data the whole match is
dropped — even when the other side was fully verified. Both problems are structural; no
amount of extra prompting fixes them.

v6 inverts the flow:

```
API-Football ──▶ canonical store ──▶ features ──▶ Poisson model ──▶ UI
 (fixtures,       (SQLite, UNIQUE      (windows 5/6/  (markets,        (labels,
  results,         key, change          10/15,         scorelines,      reasons)
  statistics)      history)             recency)       confidence)
                                                             │
                                                  explain.py (optional)
                                                  prose about finished numbers
```

The model's role is reduced to one optional, validated paragraph that is generated *after*
the numbers are final and cannot alter them.

---

## 2. What was preserved

Phase 1 required the old engine to survive for comparison. It does, byte for byte, under
`legacy/`, and nothing imports it:

| Preserved file | Was |
|---|---|
| `legacy/prediction_engine_v4_legacy.py` | `v3_logic.py` |
| `legacy/data_fetcher_v5_llm_legacy.py` | `data_fetcher_v4_3_2.py` |
| `legacy/consensus_v5_legacy.py` | `consensus.py` |
| `legacy/sources_v5_open_data_legacy.py` | `sources.py` |

The four originals were then **removed from the repository root**. `test_deploy.py` asserts
they are absent, so the app cannot import the retired engine by accident.

---

## 3. Audit of the previous architecture

Seven findings drove the refactor. Each is a line of code, not an opinion.

| # | Finding | Evidence |
|---|---|---|
| 1 | LLMs *were* the data source | `parse_llm_lenient`, `parse_llm_fixtures`, `try_groq_only_lenient`, `try_gemini_only_lenient` in the v5 fetcher |
| 2 | One unverified side voided the whole match | The screenshot: Espanyol had no anchor, both models declined, so a match with Getafe 5/5 verified produced nothing |
| 3 | No canonical identity | Fixtures matched by normalised team **name** against a cached dict |
| 4 | No persistence, dedupe or quota control | A 10-minute in-process cache and nothing else |
| 5 | Invented fallbacks | `DEMO_MATCHES`, `synthetic_games()`, Elo defaulting to 1500 |
| 6 | The consensus ladder existed to police guesses | Its only purpose was arbitrating between model outputs |
| 7 | Tests were green but tested the design being replaced | Including a guard that *forbade* API-Football |

All seven are addressed. Findings 5 and 7 are worth noting because they cut against the
previous version's own tests: `DEMO_MATCHES` was a hardcoded fixture list rendered in the UI,
and the deploy guard asserted that no API-Football reference existed anywhere. Both are now
gone; the guard protects the inverse property.

---

## 4. Modules

### `provider_apifootball.py` — transport (467 lines)

One place that knows the provider's contract. Verified against the published v3
documentation:

- **Auth**: `x-apisports-key` header, GET only. The docs state non-GET requests and extra
  headers are rejected — worth knowing, since some HTTP libraries add them silently.
- **Endpoints**: `/status`, `/fixtures`, `/fixtures/statistics`, `/fixtures/headtohead`,
  `/teams`, `/injuries`, `/fixtures/lineups`.
- **Quota**: four headers in two pairs — `x-ratelimit-requests-limit`/`-remaining` for the
  day, `X-RateLimit-Limit`/`-Remaining` for the minute. Both are read. The docs warn that
  exceeding the per-minute rate can get a key blocked by their firewall, so the sidebar
  shows both.
- **`/status` is free** and returns `response` as an **object**, not a list like every other
  endpoint. Two bugs found by checking the docs: the client assumed a list (the quota panel
  would have been blank on the first real call) and was counting the free call against the
  session tally.
- **Error handling**: 401/403 (key rejected, no retry), 429 (quota, no retry — retrying
  cannot help), 5xx (retry with exponential backoff), and HTTP 200 carrying an `errors`
  object, which is how this provider reports many failures.
- **Failure cache**: a dead network costs ~6.3 s of retry and backoff per call, measured. A
  60-second negative cache stops one dead request from stalling every page rerun.

`map_status()` covers all twenty documented status codes. `fixture ids` are documented as
permanent, which is what makes the canonical primary key sound.

### `canonical.py` — the store

SQLite, primary key `(provider, provider_fixture_id)`. Tables: `fixtures`, `fixture_changes`,
`match_stats`, `sync_log`, `stats_attempts`.

Three behaviours matter more than they look:

1. **Idempotent upsert.** Re-syncing a day reports `unchanged`, not a duplicate row.
2. **Reschedules are recorded, not silently applied.** `fixture_changes` keeps the old and
   new value, so a moved kickoff leaves a trace.
3. **Contradictions are flagged, not overwritten.** If the provider says a different home
   team than it said before, the record is marked `suspended=1` and the original is kept.
   The fixture then produces no prediction. Overwriting would let the match on screen drift
   away from the match that was predicted.

`stats_attempts` records statistics requests that came back **empty**. An old match will
never grow statistics it never had, so re-asking every sync burns a fixed quota on a
guaranteed failure. This is the difference between a working 100-request day and one that
runs out.

### `features.py` — deterministic inputs

Windows of 5, 6, 10 and 15 matches, recency-weighted, calculated against league baselines.
The anti-leakage rule is enforced in SQL (`kickoff_utc < :before`), so a feature cannot see
the future even if a caller forgets: the row is not returned.

**Missing data stays missing.** Every metric carries its own sample count (`n_shots`,
`n_sot`, …). If shots were published for 2 of 5 matches, the average uses 2 and reports 2.
It is never padded to the window size and never replaced with a league average.

### `predictor.py` — the model

Poisson scoreline model. Attack and defence strengths are ratios against the league's own
scoring rate, combined into a scoreline matrix from which every market is summed — which is
why the markets are consistent with each other rather than computed independently.

| Market | Sum over |
|---|---|
| Home / Draw / Away | Three regions of the matrix |
| Over/Under 1.5, 2.5, 3.5 | Goal totals |
| Both teams to score | Cells where both score |
| Double chance 1X, 12, X2 | Two of three regions (these total 200%, not 100%) |
| Correct score | Ranked cells |

Output carries `model_version`, `generated_at`, `window`, expected goals, a completeness
figure with named missing inputs, and a feature snapshot.

### `explain.py` — the only place a model is allowed

Receives a trimmed JSON payload of the finished result. The reply is validated before
display: any number not present in the payload marks the text as hallucinated and it is
discarded. Failure is isolated — no key, quota exhausted, or an invented statistic all leave
the prediction untouched.

### `validation.py` — the central gate (Phase 8)

One question, one implementation: may this fixture be predicted? Status (allow-list of
`scheduled`/`live`), contradiction flags, a missing kickoff, and an already-recorded result
are all decided here. The pipeline, the UI and the backtest call the same function, so they
cannot drift into disagreeing about which matches are eligible — a class of bug that
produces no exception and no wrong number, just an interface that contradicts itself.
`test_deploy.py` asserts no other module redefines the rule.

### `pipeline.py` — sequencing and conflict prevention

Sync, refresh, feature-building and prediction in one order, with the guards that prevent a
stale or contradictory fixture from being predicted. The status check is an **allow-list**
(`scheduled`, `live`): the provider publishes twenty statuses and a deny-list would let
`awarded`, `walkover` or `interrupted` through to a prediction. An unrecognised code is
refused.

### `backtest.py` — evaluation

Chronological scoring against real results: accuracy, log loss, Brier score, calibration
buckets, per-outcome breakdown. No ROI — that needs real historical odds, and inventing them
would repeat the dishonesty this release removes.

---

## 5. A measured modelling failure, and the fix

The backtest was built before any claims were made, and it immediately found a real defect.

**Setup.** 220 simulated matches with known hidden team strengths, each matchday played
chronologically, predictions made only from prior matches.

**Before shrinkage.** On a 3-match window, a side scoring 1.67/game against one conceding
1.67/game produced:

```
lambda home = 2.79,  lambda away = 0.15  →  home win 91.2%
```

The cause is structural: attack multiplies defence, so two modest over-estimates compound.
Real backtest output showed predictions in the 80–100% bucket coming true **33.3%** of the
time — a calibration gap of −58 percentage points.

**Fix.** Standard shrinkage toward the league mean, weighted by evidence:

```
k = n / (n + 10)
strength = 1 + k × (raw_ratio − 1)
```

At 3 matches `k ≈ 0.23`; at 15 matches `k = 0.60`. The same example now yields 51.3%.

**After shrinkage**, on data with genuine signal (window 5, n = 160 predictions):

| Metric | Model | Uniform guess |
|---|---|---|
| Accuracy | 48.1% | 33.3% |
| Log loss | 1.0237 | 1.0986 |
| Brier score | 0.6116 | — |

The engine recovers real skill above a coin flip. On pure-noise data it correctly fails to
find signal, which is the honest result.

A note on window sizes: the synthetic test showed windows 10 and 15 producing identical
numbers. This was investigated rather than assumed to be a bug — `team_features()` returns
10 and 12 matches for those windows respectively, and in that particular dataset both
recency-weighted averages happen to land on 1.114. A coincidence, not a defect.

---

## 6. Verification

All three suites pass. They run with no network and no keys.

### `tests/test_pipeline.py` — 42 checks

Drives the full data path against a simulated provider that mirrors the real JSON shape,
status codes, `errors` object, quota headers, and the absence of fields the provider does
not publish.

| Group | Proves |
|---|---|
| 1–2 | Fixtures stored from provider ids; kickoff in UTC; re-sync is a no-op |
| 3 | Statistics already held are never re-requested; empty responses are not retried |
| 4 | Missing statistics stay NULL; shot averages use only matches that have them |
| 4b | League baseline backfills, then skips the network entirely on the second call |
| 5 | 1X2 sums to 1.000000; O/U and BTTS are complementary; identical inputs → identical output |
| 6 | Cutoff honoured — no match after the kickoff appears in any feature |
| 7 | The screenshot bug: unhealthy match refused with a reason while the healthy one still predicts |
| 8 | Postponed match refused |
| 9 | Network error and HTTP 429 surfaced; nothing invented for that day |
| 10 | Contradictory provider data flagged, original preserved, prediction blocked |
| 11 | Reschedule recorded with old and new kickoff |
| 12 | Fabricated numbers rejected by the explanation validator; truthful prose accepted |
| 13 | Legacy engine present and untouched |

### `tests/test_deploy.py`

Import surface, dependency declarations, and five architecture rules — including the
inverse of the old one: **no model endpoint may appear in the engine's modules**, and none
of them may import the explanation layer. Also asserts `DEMO_MATCHES`, `synthetic_games`,
`POPULAR_LEAGUES`, `DEFAULT_ELO` and seeded team ids are absent, and that the retired
modules cannot be imported from the root.

### `tests/test_app.py`

Boots the real Streamlit app and drives it: all five tabs render, every control runs, the
sidebar reports missing configuration, a seeded fixture loads by id and predicts end to end
with all required markets and scorelines on screen, and the day card still works from stored
data when the provider is unreachable — labelled as stale.

### Two bugs found while closing out the report

Writing up the limitations section prompted a re-read of `fixture_statistics()`, which
found a defect that no test had caught:

1. **Statistics were all attributed to the home team.** The side guard was
   `row.get("team", {}).get("id")`, which is always truthy, so the away side was never
   populated. The store then wrote a half-empty record with no error anywhere. Fixed by
   matching rows on the team id the response actually carries, which also makes the result
   independent of row order — verified by reversing the order in the test.

2. **A schema/constant drift with the same silent signature.** `STAT_COLUMNS` and the
   `CREATE TABLE` statement are two lists of the same names; adding a field to one produced
   `table match_stats has no column named ...` — but only on a database that already
   existed, after the request had been spent. There is now a migration on connect that adds
   missing columns in place, plus a deploy check that the two lists agree and that an
   older database is migrated rather than broken.

Both are the same class of failure: no exception, no wrong number to notice, just a record
that looks complete and is not. That is why they are regression-tested rather than merely
fixed.

### Live server

`streamlit run app.py` on `0.0.0.0:8501`, `/healthz` returns HTTP 200.

---

## 7. Limitations

Stated plainly, because an app that oversells is worse than none.

- **No team news.** Injuries and lineups are available in the provider client but are not
  yet model inputs. The model sees results and match statistics only.
- **No staking advice.** A stake needs a real price and a measured edge.
- **No odds, no "value bet" claim.**
- **Confidence is about completeness, not certainty.**
- **No accuracy figure is claimed in this report.** The numbers in §5 come from simulation
  with known ground truth, which is what they are for — validating the maths. Performance on
  real fixtures will be measured by the Backtest tab once a store of real results exists,
  and only then stated.
- **The sandbox had no network access**, so no live API-Football response was exercised
  here. The client is verified against the published contract (endpoints, parameters,
  response shapes, status codes, quota headers) and against stubbed fixtures that reproduce
  that contract. The first real call should be made with "Test the connection" in the
  sidebar.
- ~~`fixture_statistics()` home/away detection relies on response ordering~~ — **fixed**.
  The endpoint does label each row with a team id; the client was ignoring it. Worse, the
  guard it used instead (`row.get("team", {}).get("id")`) is always truthy, so *every* row
  was filed as the home side and the away side came back empty. Nothing raised: the store
  wrote a complete-looking record with half the statistics missing. Rows are now matched by
  team id against the canonical fixture, so response order is irrelevant, and a positional
  fallback is explicitly flagged as inferred. Covered by a regression test.

---

## 8. Configuration

| Key | Required | Purpose |
|---|---|---|
| `API_FOOTBALL_KEY` | **yes** | Fixtures, results, statistics |
| `GOOGLE_API_KEY` | no | Optional AI summary |
| `FOOTBALL_DATA_KEY` | no | Secondary open-data source |
| `THESPORTSDB_KEY` | no | Secondary open-data source |

`requirements.txt` is now `streamlit` and `requests`. `numpy` and `pandas` were required by
the v5 consensus engine; the Poisson calculation is closed-form and the containers are plain
dicts and lists, so they were removed rather than left in as unused weight.

`iszyodds.db` is git-ignored: it is a cache that rebuilds itself from the provider.
