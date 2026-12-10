# Stage numbering — read this first

Two sequences are in this file, and they used to collide. They no longer do.

| Label | What it is | Where it is defined |
|---|---|---|
| **Stage 1–5** | The plan's own stages, as written | `PLAN_v6.1.md` Part 4 (S1–S9) |
| **Stage E, F, G** | Work done *after* the plan completed, which extends one of its stages without being one of them | this file |
| **Gate S1–S5** | The plan's acceptance gates | `PLAN_v6.1.md` Part 5 |
| **Gate E, F, G** | The gates for the post-plan stages | this file |

The post-plan stages are lettered rather than numbered on purpose. They are not S6, S7 and
S8 of the plan — those three shipped long ago — and calling them that made "which stage are
we on?" unanswerable from the repository. A letter cannot be mistaken for the next number.

| Post-plan stage | Extends | Subject |
|---|---|---|
| **E** | S6 (Phase 10) | expected goals: stored, published-only, blend off by default |
| **F** | S4 (Phase 11) | the four readiness states, and what separates them |
| **G** | S8 (Phase 13) | league-season ingestion, so the backtest can score real football |

All nine plan stages (S1–S9) are complete. **The plan is finished**; E, F and G are
extensions, not outstanding stages.

---

# Stage 1 — Repository Audit and Baseline

**Repository:** `israeli-dev/Iszyodds`
**Baseline commit:** `ec525b5` (merge of PR #26, v6.2 stage 9)
**Date of audit:** 2026-12-05
**Scope:** Stage 1 only — audit, baseline, and the forecast-contamination test. No prediction
logic was rewritten.

---

## 1. Method

The audit read every Python module, the README, `PLAN_v6.1.md`, `REPORT_v6.md`,
`requirements.txt`, the database schema, the legacy implementation, the Gemini integration,
the API-Football integration and all eleven test files. Documentation was treated as a claim
to be checked against code, not as a description of it, and several claims did not survive
that check (§4).

The baseline was recorded by running the full suite before any modification.

---

## 2. Baseline test results

Before any change, on `ec525b5`:

| Suite | Checks | Result |
|---|---|---|
| `test_deploy` | all | PASS |
| `test_promotion` | 93 | PASS |
| `test_snapshots` | 59 | PASS |
| `test_calibration` | 75 | PASS |
| `test_eligibility` | 70 | PASS |
| `test_evidence` | 86 | PASS |
| `test_pipeline` | all | **FAIL** (§3, defect B1) |
| `test_markets` | all | PASS |
| `test_models` | 67 | PASS |
| `test_app` | all | PASS |

**Baseline was therefore not green.** `test_pipeline` failed on a clean checkout of `master`,
reproduced in a fresh clone with a fresh virtualenv, so it was a real defect and not an
artefact of this environment.

---

## 3. Defects found

### B1 — `test_pipeline` depended on the calendar (fixed in this stage)

`seed_league()` dated its 20-match league baseline relative to `datetime.now()`:

```python
day = (datetime.now(timezone.utc) - timedelta(days=day_offset)).date().isoformat()
```

On any date where `now - 4 days` equals `2026-12-01` — the date the test syncs — the
baseline fixtures were returned as that day's fixtures, and the assertion
`day["stored"] == 1` failed with `stored == 6`. The suite passed or failed depending on the
wall clock. It happened to pass when written and started failing four days later.

Two separate problems were layered here:

1. **A real test bug.** Dates derived from the clock make a test time-dependent.
2. **Dead code that still had teeth.** The block also populated `FakeProvider.baseline_days`,
   a day-walking shortcut consulted inside `fixtures_by_date()`. But
   `acquisition.build_league_baseline()` now calls `league_fixtures()` — one request, not
   twenty-one — so nothing consumed `baseline_days`. It could only cause harm, and did.

**Fixed** by seeding the baseline as ordinary fixtures on fixed 2026-09 dates, found by
`league_fixtures()` like any other row, and by deleting the `baseline_days` hook.

### B2 — the fake provider ignored `league_ids` (fixed in this stage)

`FakeProvider.fixtures_by_date()` accepted `league_ids` and discarded it, while
`provider_apifootball.fixtures_by_date()` sends `league=` and the API applies it. A fake that
is more permissive than the real client hides two classes of bug: a caller that never filters,
and a caller that filters wrongly. **Fixed** so the fake applies the same filter.

### B3 — the snapshot fingerprint hashed attached forecast fields (fixed in this stage)

`snapshots._stripped()` removed only `VOLATILE_FIELDS` and hashed everything else. The
prediction is blind to forecast fields (§6), but the *fingerprint* was not: attaching
`prediction` or `prob_1` to a feature set changed the hash while the published numbers stayed
identical. That makes the audit trail lie — it would record a different input question than
the one actually answered.

**Fixed** by stripping forecast-named fields recursively, using the shared vocabulary from
`canonical.py`. This removed nothing the maths reads, and is proven by the new test rather
than asserted.

### B4 — no forecast rejection existed anywhere (fixed in this stage)

Nothing in the codebase refused an external prediction. No scraper exists today, so nothing
was leaking — but `canonical.store_fixtures()` accepted a row with any extra keys, meaning
the first scraper written would have been able to store `prediction: "Home win"` and
`prob_1: 54` into the canonical store with no complaint, and no downstream code was in a
position to notice. This is the defect the assignment's central rule targets, and it is now
closed at both ingress points: fixtures and statistics (§5).

---

## 4. Documentation that did not match the code

Recorded because acting on any of these would have led to wrong decisions.

| Claim | Reality |
|---|---|
| `requirements.txt`: "Runtime dependencies of the **v6.0.0** engine" | Nine stages of work have shipped since; the header is stale. |
| README title: "IszyPred **v6.0.0**" | Same. `predictor.MODEL_VERSION` is still `"v6.0.0-poisson"` — arguably correct as a *model* version, since the Poisson maths has not changed, but it is not obvious and should be explained. |
| `PLAN_v6.1.md` Stage 8: shot/corner markets "cannot be scored ... needs the line defined in the market registry" | Corrected during Stage 9: there is no line to define because **no model exists** for those markets. `markets.py` assesses readiness and never computes a probability. |
| README implies nine markets are produced | Four are published. `markets.ISSUED` was added in Stage 9 to make this explicit; the README still does not mention it. |
| Index / module list | Correct. No module is unreferenced. |

---

## 5. What was already right (and must not be broken)

These are the load-bearing parts of the current system. Any later stage that touches them
needs to preserve the property described, not just the code.

| Property | Where | Why it matters |
|---|---|---|
| One prediction path | `pipeline.predict_fixture → features → predictor.predict` | No second engine can disagree with the first. |
| No LLM in any numerical path | `explain.py` consumes a finished prediction | The prose cannot change the number. |
| Runs with no API key | entire suite, 11 files | Determinism and testability both depend on it. |
| Structural honesty about markets | `markets.ISSUED` + two-column UI panel | The engine stopped advertising markets it cannot produce (Stage 9). |
| Immutable snapshots | `snapshots_no_update` / `snapshots_no_delete` triggers | History cannot be rewritten, including by raw SQL. |
| Gated promotion | `promotion.promote()` refuses unless the comparison recommends it | A model change cannot be made on vibes. |
| Provenance on every input | `evidence.py` | Published vs estimated is visible to the user. |
| Anti-leakage history filter | `features` / `acquisition` cutoffs | Walk-forward evaluation is only meaningful if this holds. |
| Missing ≠ zero | `eligibility.py` throughout | The original production bug was formed from this distinction. |

---

## 6. The forecast perimeter (delivered in this stage)

The assignment's central rule — *external websites provide evidence, not predictions* — needed
an enforceable boundary rather than a paragraph in the README. Three layers, each independently
tested in `tests/test_no_forecast_contamination.py` (**64 checks**):

**Layer 1 — vocabulary.** `canonical.is_forecast_field()` classifies a field name as a
forecast using markers (`forecast`, `predict`, `prob_`, `probability`, `tip`, `odds`, `bet`,
`confidence`, `winner`, `pick`, `selection`, `advice`) plus an explicit list for names that
carry no marker (`percent`, `comparison`, `predicts`, `win_or_draw`, `under_over`). An
`FORECAST_ALLOWED` set is checked **first**, because a gate that rejects real statistics is
as damaging as one that admits a forecast: `expected_goals`, `xg`, `xga`, `shots_total` and
`passes_total` all contain marker-like substrings and must pass.

**Layer 2 — ingress.** `canonical.reject_forecast_fields()` is enforced at **both** write
paths — `store_fixtures()` and `store_statistics()` — because a statistics block arrives from
a different endpoint than a fixture, and guarding one would leave the other open. A refused
row is counted under `forecast` in the sync log and is never written. Rejection is a refusal,
not a silent repair: a row that arrived with a forecast attached came from a pipeline that was
not separating statistics from opinions, so its other numbers have an unknown provenance too.

**Layer 3 — blindness (the claim that matters).** Filtering can be bypassed by a caller that
does not call the filter. So the test proves something stronger: the model's output does not
depend on forecasts at all. With forecast fields attached to the stored fixture, to the
feature set, and to the nested team blocks, `predictor.predict()` returns **identical**
probabilities and identical expected goals, and `snapshots.fingerprint()` returns an
**identical** hash. If a forecast were reaching the maths, adding one would move the answer.
It does not.

**Plus a structural check:** the five numeric modules (`predictor`, `features`, `models`,
`markets`, `calibration`) are scanned for any reference to an external forecast source or
forecast field name. This is what fails if a later stage imports a scraper straight into the
maths instead of through the gate.

**Plus the explanation layer:** `explain.validate_explanation()` already rejects prose that
introduces numbers not in the payload — including a quoted outside forecast, which is how
"Forebet gives this 71%" is caught.

### What this test does not claim

It does not prove a future scraper will be correct. It proves the contract is enforced at
every boundary that exists today, and it fails the moment a new data path appears that skips
the gate. That is the useful guarantee: contamination cannot happen *silently*.

---

## 7. File-by-file plan

`K` = keep unchanged. `M` = modified in Stage 1. `S` = simplify in a later stage.
`N` = new file in a later stage, **only if** the reason column justifies it.

### Acquisition and storage

| File | Lines | Current responsibility | Required changes | Reason |
|---|---|---|---|---|
| `provider_apifootball.py` | 699 | API-Football client: fixtures, stats, teams, H2H, lineups | `K` Stage 1. Later: pagination and rate-limit audit (§8). | Works, and the side-attribution bug is already fixed. |
| `acquisition.py` | 310 | Request budgeting, baseline + history prep | `K` | One-request baseline is the right design. |
| `canonical.py` | 562 | Schema, idempotent upserts, change history, observations | `M` forecast gate at both ingress points | B4. |
| `validation.py` | 112 | Status/validation helpers | `K` | Small and correct. |

### Data contract

| File | Lines | Current responsibility | Required changes | Reason |
|---|---|---|---|---|
| — | — | *No Pydantic schema exists.* | `N` `data_schema.py` in Stage 2 | The assignment requires one canonical validated contract. Today validation is spread across `canonical.py`, `validation.py` and `eligibility.py`. **This is a genuine architectural gap**, not duplication: nothing currently rejects a malformed statistic before it reaches the store. Introducing Pydantic is **one new dependency**, and the reason must be that hand-rolled validation has already produced defects (the side-attribution bug, the missing-vs-zero bug) — not that it is fashionable. |

### Features and maths

| File | Lines | Current responsibility | Required changes | Reason |
|---|---|---|---|---|
| `features.py` | 398 | Windowed aggregation, form, baseline, Elo | `S` Stage 5: exponential recency, opponent adjustment | **Correction to an earlier draft of this audit:** recency weighting *does* exist — `_weights()` applies linear weights from 1.0 down to `RECENCY_MIN_WEIGHT = 0.4` (line 156). What is missing is (a) *exponential* decay with a validated decay parameter (Priority B asks for evaluation by backtest; the current 0.4 floor is a constant nobody tuned), and (b) **any** opponent-strength adjustment (Priority D) — `grep` finds no such code. |
| `predictor.py` | 495 | Poisson maths, markets, completeness, refusal gate | `S` Stage E | `_strength()` already shrinks small samples correctly. Missing: xG integration. |
| `models.py` | 520 | Poisson, Dixon-Coles, Elo, baseline, ensemble | `K` Stage E | Four families exist and are compared; ensemble is gated. |
| `markets.py` | 300 | Readiness assessment, `ISSUED` set | `S` Stage F: independent eligibility (4 states vs current 4, naming differs) | Current 4 states are `READY / READY_WITH_LIMITATIONS / NOT_READY / ABSTAIN`; the assignment asks for `READY / LIMITED / INSUFFICIENT_DATA / UNAVAILABLE`. A rename with documentation, not a redesign. |
| `eligibility.py` | 261 | paired/sample fairness rules | `K` | Correct and well tested (70 checks). |
| `calibration.py` | 457 | Reliability, Brier, log loss, temperature gate | `K` Stage G | Correction is correctly *not* applied (measured worse). |
| `backtest.py` | 651 | Walk-forward scoring, per-market, per-outcome | `S` Stage G: the comparisons the assignment lists | Already does chronological, anti-leakage, per-market. Stage G added real-data ingestion, a working `limit`, and truncation reporting. The plan's `S10` was never defined and is not an outstanding stage. |
| `promotion.py` | 272 | Champion/challenger with rollback | `K` | Directly serves "replace champion only on demonstrated improvement". |
| `snapshots.py` | 311 | Immutable prediction records | `M` fingerprint ignores forecasts | B3. |
| `evidence.py` | 417 | Provenance and reconciliation | `K` | Serves Phase 5 requirements as-is. |

### Extraction and explanation

| File | Lines | Current responsibility | Required changes | Reason |
|---|---|---|---|---|
| `explain.py` | 206 | Gemini prose, number-fib validator | `K` Stage 1. Stage 4 will add structured extraction **beside** it. | Correctly optional. |
| — | — | *No statistical web extraction exists.* | `N` `providers.py` in Stage 3, `extraction.py` in Stage 4 | Required by the assignment. **Both are genuinely new capability**, not refactors. |

### Application

| File | Lines | Current responsibility | Required changes | Reason |
|---|---|---|---|---|
| `app.py` | 1101 | Streamlit UI, 5 tabs | `K` Stage 1. Stage 9 touches panels only. | 1101 lines is the largest file; it is presentation only and every function is called. Splitting it would be churn. |

### Legacy (untouched by design)

| File | Lines | Status |
|---|---|---|
| `legacy/consensus_v5_legacy.py` | 452 | `K` — reference only, imported by nothing |
| `legacy/data_fetcher_v5_llm_legacy.py` | ~1900 | `K` — the v5 LLM fetcher, kept for comparison |
| `legacy/prediction_engine_v4_legacy.py` | ~900 | `K` |
| `legacy/sources_v5_open_data_legacy.py` | ~500 | `K` |

The legacy code is **retained deliberately**: Phase 10 requires the new engine to be compared
against the old one, and `test_pipeline` asserts the legacy files still exist. Deleting them
would remove the only baseline the improvement claim can be measured against.

---

## 8. Dead code and simplification candidates

Measured, not guessed — functions with no caller anywhere including tests:

| Item | File | Recommendation |
|---|---|---|
| `reset_session_memo()` | `acquisition.py` | **Keep.** Called by nothing today but is the correct hook for tests; removing it would need re-adding. Documented as such. |
| `record_endpoint()` | `canonical.py` | **Candidate to remove** in Stage 2 if the sync log covers it. |
| `freshness()` | `canonical.py` | **KEEP — corrected in Stage 2.** The audit claimed `evidence.py` computes freshness. It does not: `evidence.py` contains no timestamp logic at all. The two things are different functions — `canonical.freshness()` answers a boolean question with a 30-minute threshold, `app.relative_age()` formats an age for a human. Merging them would put a policy threshold into a label. Both are now pinned by `test_data_schema`. |
| `unavailable_pairs()` | `eligibility.py` | **Candidate to remove** — superseded by `assess_all()`. |
| `market_names()` | `markets.py` | **Candidate to remove** — `MARKETS` keys are the names. |
| `ready_markets()` | `markets.py` | **Keep but deprecate** — superseded by `issued_markets()` in Stage 9, still the clearest name for "evidence sufficient". |
| `head_to_head()` | `provider_apifootball.py` | **Keep.** The assignment lists H2H as permitted data; the client method exists but no feature uses it yet. Wiring it in is Stage 5 work. |
| `reproducibility_report()` | `snapshots.py` | **Keep** — it is the human-readable form of `verify()`. |

**Not to be removed:** `legacy/`, `promotion.py`, `evidence.py`, `eligibility.py`. All four
serve a stated requirement.

**Duplicate-logic candidates — re-examined in Stage 2, and one was wrong.** The audit named
two: freshness in `canonical.py` and `evidence.py` (false — see the table above), and
missing-vs-zero expressed in `eligibility.py`, `features.py` and `evidence.py`. The second is
real, and it is the *right* answer rather than a defect: `eligibility.py` decides whether a
paired feature is usable, `features.py` computes a rate only from observed values, and
`evidence.py` classifies provenance. Three different questions that all depend on the same
distinction. Consolidating them into one helper was attempted and abandoned — the single
helper needed a `mode` flag for each caller, which is a worse interface than three small
functions that are each obvious at their call site.

---

## 9. Risk register for later stages

| Risk | Consequence | Mitigation |
|---|---|---|
| A scraper bypasses `reject_forecast_fields` | Forecast enters the model | Layer-3 blindness test fails immediately; structural scan of numeric modules |
| Pydantic rejects real provider rows | Engine refuses matches it has evidence for | `FORECAST_ALLOWED` precedent: validate against replayed real payloads, not invented ones |
| Recency weighting overfits the window | Backtest improves, live performance does not | Tune only by walk-forward, never on the evaluation set (Phase 9's own rule) |
| xG treated as available when absent | Fabricated numbers | Must stay `NULL`; goal-based fallback, never derived-and-labelled-xG |
| No live API access in this environment | All measurements are of a simulated league | Stated in every result; real-data re-run is the only thing that converts them |
| Nine markets, four models | UI promises things that do not exist (already fixed once) | `markets.ISSUED` stays the single source of truth for any count shown |

---

## 10. Stage 1 result

**Delivered**

* Full audit of 17 modules, 11 test suites, legacy code, schema, docs.
* Baseline recorded: **10 of 11 suites green, `test_pipeline` failing** on pristine `master`.
* Three defects fixed — B1 (calendar-dependent test), B2 (unfaithful fake), B3 (fingerprint
  hashed forecasts).
* B4 closed: forecast rejection enforced at both ingress points, with one shared vocabulary.
* New suite `tests/test_no_forecast_contamination.py` — **64 checks**, three independent
  layers, wired into CI as a policy gate that runs first.
* File-by-file plan (§7) and simplification candidates (§8), all justified by measurement.

**Test results after Stage 1**

| Suite | Result |
|---|---|
| `test_deploy` | PASS |
| `test_no_forecast_contamination` | **64 PASS** (new) |
| `test_promotion` | 93 PASS |
| `test_snapshots` | 59 PASS |
| `test_calibration` | 75 PASS |
| `test_eligibility` | 70 PASS |
| `test_evidence` | 86 PASS |
| `test_pipeline` | PASS (**was failing**) |
| `test_markets` | PASS |
| `test_models` | 67 PASS |
| `test_app` | PASS |

**Not started, by instruction:** Stages 2–10 *(as the instruction of the time numbered them; the plan actually defines S1–S9, and all nine have since shipped — see the numbering table at the top of this file)*. No prediction logic was modified; the Poisson
model, feature engineering and market maths are exactly as they were at `ec525b5`.

**Known limitations carried into Stage 2**

1. No Pydantic schema — validation is spread across three modules (§7).
2. Features use **linear** recency weights with a hand-chosen floor of 0.4, which has never
   been evaluated by backtest; opponent-strength adjustment (Priority D) is entirely absent.
3. Five of nine markets have no model behind them.
4. Every measurement in this project comes from a simulated league; no live provider call has
   ever been exercised in this environment.

---

# Stage 2 result — the canonical data contract

**One new module, one new dependency, one deliberate exception.**

## The dependency decision, on the record

`requirements.txt` said "the standard library" and explained why numpy and pandas were
removed. Adding an external library contradicts that, so the justification is concrete:

> hand-rolled validation has already produced two real defects in this codebase.

1. **Side attribution.** Provider statistics rows were filed by position rather than team id.
   A complete home row was written, the away row was silently empty, and nothing raised.
2. **Missing-vs-zero.** A team with no published corners was indistinguishable from a team
   that took none.

Both are unchecked dictionaries crossing a boundary. Pydantic checks exactly that, names the
failing field, and is deprecated nowhere. The exception is written into `requirements.txt`
itself, together with the escape route: if someone later wants it gone, the cost is
rewriting `data_schema.py` against `dataclasses`. **The contract is what matters, not the
library.**

## What the contract enforces

| Rule | Why it is here |
|---|---|
| Timestamps must be timezone-aware, normalised to UTC | A naive kickoff makes the anti-leakage cutoff wrong, and wrong in whichever direction the server sits |
| `provider_fixture_id` normalised to text | Stops `"3001"` and `3001` becoming two rows for one match |
| Home and away cannot be the same team | The guard the side-attribution bug needed |
| A scheduled fixture cannot carry a score | Contradiction, not data |
| Counts non-negative, ≤ 100 | A negative goal is a parsing error, not a result |
| xG ≤ 15 per match | An xG of 60 is a percentage from a different column, 15× too big for the model |
| `shots_on_target ≤ shots_total` | A violation means the two figures are not from one team |
| Percentages 0–100, with a possession floor of 1% | `0.54` sits inside 0–100 and passes a range check; a whole-match share below 1% does not occur |
| Both sides' possession must total ~100% | The pair is a self-checking measurement — two numbers that do not add up are not one match |
| Unknown fields rejected (`extra="forbid"`) | A field the schema does not know is a typo or a forecast that slipped past the earlier gate |
| `state` and `value` must agree in both directions | "observed" with no value, and "missing" with a value, are both contradictions |

## The zero/missing distinction, measured

This is the whole point of the stage, so it is asserted four ways rather than claimed once:

```
genuine zero corners      ACCEPT   stored as 0    is None? False
absent corners            ACCEPT   stored as None
field absent from payload ACCEPT   stored as None
classify(0)              -> OBSERVED, 0
classify(None)           -> MISSING,  None
classify(supported=False)-> UNSUPPORTED, None
classify(failed=True)    -> FAILED,   None
classify(NaN)            -> INVALID,  None
```

## Nothing real was broken

The schema is worthless if it rejects matches the engine could have predicted, so the first
test is that it accepts **everything the real mapper produces**: 70 of 70 rows from a
20-team league, 0 rejected.

## Both gates, in order

A payload can be *both* a forecast and malformed. The forecast gate answers first, so the
refusal names the policy reason rather than a field-shape reason. Measured through the
actual store:

| Payload | `forecast` | `invalid` | Inserted |
|---|---|---|---|
| valid row | 0 | 0 | **1** |
| naive timestamp | 0 | 1 | 0 |
| team vs itself | 0 | 1 | 0 |
| carries `prob_1` | **1** | 0 | 0 |

## Simplification: one audit claim withdrawn

The audit listed `canonical.freshness()` as a duplicate of an `evidence.py` implementation.
**That was wrong** — `evidence.py` contains no timestamp logic. `canonical.freshness()` is a
boolean with a 30-minute threshold; `app.relative_age()` formats a label for a human.
Merging them would put a policy threshold into a display string. Both are now pinned by test
so a future tidy-up cannot quietly break one.

The other duplicate — missing-vs-zero in `eligibility.py`, `features.py` and `evidence.py` —
was examined and left alone. A shared helper was attempted and needed a `mode` flag per
caller, which is a worse interface than three small functions that are each obvious where
they are used. Recorded rather than silently skipped.

## Test results

| Suite | Checks | Result |
|---|---|---|
| `test_data_schema` | **75** | PASS (new) |
| `test_deploy` | all | PASS |
| `test_no_forecast_contamination` | 64 | PASS |
| `test_promotion` | 93 | PASS |
| `test_snapshots` | 59 | PASS |
| `test_calibration` | 75 | PASS |
| `test_eligibility` | 70 | PASS |
| `test_evidence` | 86 | PASS |
| `test_pipeline` | all | PASS |
| `test_markets` | all | PASS |
| `test_models` | 67 | PASS |
| `test_app` | all | PASS |

**12 of 12 suites green.** `predictor.py`, `features.py`, `models.py`, `markets.py`,
`eligibility.py`, `calibration.py`, `backtest.py`, `app.py` and `legacy/` have an **empty
diff** against `af37a9d`: Stage 2 changed what can *enter* the system, not what it computes.

## Gate S2 — partially met, deliberately

* canonical schema prevents malformed data reaching the predictor — ✅ both ingress points
* missing statistics handled correctly — ✅ zero survives, absence stays absent
* timezone-aware timestamps — ✅ naive values refused
* one schema, not several — ✅ `data_schema.py`, with `canonical.py` still owning the DB

**Not done, and stated rather than implied:** `features.py` still builds its own dicts from
stored rows rather than constructing `MatchRecord` objects. The records are validated at the
store boundary, so malformed data cannot arrive, but the internal hand-off is not yet typed.
Doing that touches the numeric path, which this stage was scoped to avoid; it belongs with
the feature work in Stage 5, where `MatchRecord` is consumed anyway.

---

# Stage 3 result — statistical extraction and bounded pagination

## The part that is verified, and the part that is not

**Verified:** every rule about *what may be extracted*, and the whole pagination mechanism,
against captured fixtures and a replaced HTTP layer.

**Not verified:** the selectors against a live Forebet page. This environment has no route to
the site, so `ForebetAdapter.parse()` has never seen a real response. The `fetch` seam is
where a real implementation plugs in, and the parser does not need to change when it does —
but expect the selectors to need adjustment, because a real page carries advertising, cookie
banners and lazy-loaded sections that a captured sample does not. **The policy is what this
stage establishes; the selectors are provisional.**

## `may_fetch()` refuses by default

A source added without an explicit access decision is **not fetched**. `access_checked`
defaults to `False`, so a future adapter cannot quietly begin scraping something whose terms
nobody read. `providers.fetchable_sources()` currently returns `[]`.

This is the safe direction for a default to fail in, and it is deliberate: the alternative
default ("fetch unless told otherwise") fails silently and at scale.

## The dangerous case: a predicted score and a result are the same characters

The easy half of forecast rejection is refusing a column labelled "Prediction". The hard half
is a table like:

```
Match              Score
Arsenal vs Chelsea 2-1
Spurs vs Everton   1-1
```

No label says whether those are results or forecasts. A parser keyed on the *shape* of the
value would read them as results and train the model on somebody else's predictions — and
every number would still look plausible, so no downstream test would notice.

`_classify_heading()` returns `"result"`, `"prediction"` or `"ambiguous"`. An ambiguous
heading is **skipped and recorded**, never assumed. The fixture
`forebet_ambiguous_heading.html` exists solely to hold that line: it yields **zero**
statistics and two named ambiguous rows.

## Measured extraction

| Fixture | Statistics | Forecasts refused | Ambiguous |
|---|---|---|---|
| Mixed team page | **16** | **9** | 0 |
| Forecast-only page | 0 | 5 | 0 |
| Ambiguous score table | 0 | 0 | **2** |

The mixed page's 54% prediction, 1.85 odds and "high" confidence appear nowhere in the
extracted values — asserted by value, not only by field name, because a value that leaks
through a differently-named column is the failure mode a field-name check misses.

## A gap this stage found in its own contract

The extraction tests caught `TeamStatRecord` accepting **`possession: 0.54`** and
**`corners: -3`**. `MatchStats` validates field by field because it knows every field;
`TeamStatRecord` does not, because a source may call a statistic anything — so it had no
idea what a plausible value was.

Fixed with `STAT_BOUNDS`: bounds by statistic *family*, with `_per_game`/`_avg` suffixes
stripped so one rule covers `corners`, `corners_per_game` and `corners_avg`. A family not in
the table is left unbounded, because the wrong response to an unfamiliar name is to invent a
range for it.

This is the second time a test found a hole in a contract that read as complete. Both times
the hole was in the part the contract did not know about.

## Pagination: following pages, bounded

`league_fixtures()` used to read page 1 and *report* that more existed. Honest, and useless:
a baseline from a third of a league looks complete. Now `_get_pages()` follows
`paging.total` up to `MAX_PAGES = 5`.

| Case | Result |
|---|---|
| 3-page result | all 3 read, no reason reported |
| 8-page result | 5 read, reason says *"narrow the date range"* |
| failure on page 2 | page 1 kept, *"stopped after 1 page(s)"* |
| failure on page 1 | nothing returned, 0 pages claimed |
| 429 on page 2 | stops at 2 requests, **no retry** |

That last row matters: a 429 means the allowance is gone, so retrying cannot help before the
reset and the backoff loop would spend the user's time learning nothing. The test asserts the
exact call sequence `[1, 2]` rather than merely that it stopped.

## Test results — 13/13 suites green

| Suite | Checks | Result |
|---|---|---|
| `test_providers` | **117** | PASS (new) |
| `test_data_schema` | 75 | PASS |
| `test_no_forecast_contamination` | 64 | PASS |
| `test_promotion` | 93 | PASS |
| `test_snapshots` | 59 | PASS |
| `test_calibration` | 75 | PASS |
| `test_eligibility` | 70 | PASS |
| `test_evidence` | 86 | PASS |
| `test_models` | 67 | PASS |
| deploy, pipeline, markets, app | all | PASS |

`predictor.py`, `features.py`, `models.py`, `markets.py`, `eligibility.py`,
`calibration.py`, `backtest.py`, `app.py` and `legacy/` remain **unchanged**: three stages in,
nothing that computes a probability has been touched.

## Gate S3 — met for policy, partial for parsing

* Forebet statistics extracted, forecasts refused — ✅ against captured fixtures
* refusal recorded by name, not silently dropped — ✅
* ambiguous columns refused rather than guessed — ✅
* access policy checked before any fetch — ✅ (and currently refuses)
* pagination followed and bounded — ✅
* **parse verified against a live page** — ✗ impossible in this environment; stated in
  `providers.spec()["verified_against"]` so no reader can mistake the claim

---

# Stage 5 result — recency weighting and opponent adjustment

This is the first stage that changes what the model computes. Both changes are **off by
default**, and the historical behaviour is provably identical until a backtest says otherwise.

## Same weights, before and after

The historical linear decay was:
`1.0 − ((1.0 − 0.4) / (n − 1)) · i`

The new `_weights(n, scheme="linear")` produces **byte-identical** output for n = 2, 3, 5, 6,
10 and 15. Nothing that ran before this stage computes a different number unless somebody
calls `set_recency()` or `set_opponent_adjustment()`.

## Three recency schemes, because a control is required

| Scheme | n=5 |
|---|---|
| `none` | 1.0, 1.0, 1.0, 1.0, 1.0 |
| `linear` (default) | 1.0, 0.85, 0.70, 0.55, 0.40 |
| `exponential` (decay 0.8) | 1.0, 0.80, 0.64, 0.51, 0.41 |

`none` exists so "recency weighting helps" can be tested rather than assumed. Without a
control there is no way to distinguish a good weighting scheme from the absence of one.

**The floor matters more than it looks.** With a 15-match window and no floor, exponential
decay puts the oldest match at `0.8^14 = 0.044` — effectively zero. The window would claim
fifteen matches of evidence while the model used five, and every sample-size guard downstream
would be reading the wrong number. `RECENCY_FLOOR = 0.15` bounds it, and a test asserts the
floor binds.

## Opponent adjustment — the method, and what it deliberately avoids

For each historical match:

```
adjustment  = opponent's goals-conceded average / league average
adjusted GF = observed GF / adjustment      (goals vs a leaky side count less)
```

**It does not use the opponent's current rating.** That rating is computed from the same
matches, so an adjustment built from it would double-count the very performance being
adjusted. The opponent's conceded average is a property of the opponent alone — a single
application, not a loop.

Measured on the biased test league, for a strong team whose fixtures skew toward other strong
sides:

```
adjustment off : goals_for_per_game = 1.786
adjustment on  : goals_for_per_game = 1.570   (5 of 5 records adjusted)
```

## The defect this stage's own measurement found

The first walk-forward comparison returned **identical log loss** for "adjustment off" and
"adjustment on":

```
exponential 0.8                          log loss 0.8583
exponential 0.8 + opponent adjustment    log loss 0.8583   <- identical
```

The adjustment was a **silent no-op**. `features.match_record()` never recorded
`opponent_id`, so `_opponent_averages()` found no opponents, the report said *"no opponent has
a large enough sample to adjust by"* — which sounds like a data problem, not a wiring one —
and every record passed through unchanged.

A feature that is wired up but inert is worse than an absent one, because the report says it
ran. Fixed by recording `opponent_id` in `match_record()`, and pinned by four assertions in
section 11 that fail if the adjustment reports success without changing a published number.

## Measured: does either change help?

Walk-forward, 52 scored matches, one league, one window, identical cutoff for every
configuration:

| Configuration | Log loss | Brier | Accuracy |
|---|---|---|---|
| **no recency weighting (control)** | **0.8470** | **0.4788** | 63.5% |
| linear recency (current default) | 0.8563 | 0.4829 | 63.5% |
| exponential decay 0.8 | 0.8583 | 0.4843 | 63.5% |
| linear + opponent adjustment | 0.8671 | 0.4949 | 63.5% |
| exponential 0.8 + adjustment | 0.8683 | 0.4960 | 63.5% |

**Neither change improves the result, and both make it slightly worse.** Flat weighting beats
every recency scheme; adding the opponent adjustment on top makes things worse again. Accuracy
is identical across all five, which is the usual lesson: log loss discriminates where accuracy
cannot.

### Why this is reported rather than acted on

Three reasons the answer is *not* "revert and simplify":

1. **The league is a Poisson generator with fixed per-team multipliers.** In a world with no
   form drift, recency weighting can only add variance — there is nothing for it to track.
   The experiment is correct and its conclusion is about the generator.
2. **52 matches.** A log-loss spread of 0.011 across 52 predictions is well inside noise.
   The `promotion` gate would refuse to promote on it, and so should a reader.
3. **The mechanism is now testable.** Before this stage the 0.4 floor was an untuned constant
   and opponent adjustment did not exist. Now both can be evaluated against real fixtures with
   one call, which is the piece that was missing.

**The defaults are therefore unchanged:** linear recency, adjustment off. A model that has not
demonstrated improvement does not get to replace the champion — the same rule `promotion.py`
enforces for model families.

## Test results — 14/14 suites green

| Suite | Checks | Result |
|---|---|---|
| `test_features` | **57** | PASS (new) |
| `test_providers` | 117 | PASS |
| `test_data_schema` | 75 | PASS |
| `test_no_forecast_contamination` | 64 | PASS |
| `test_promotion` | 93 | PASS |
| `test_snapshots` | 59 | PASS |
| `test_calibration` | 75 | PASS |
| `test_eligibility` | 70 | PASS |
| `test_evidence` | 86 | PASS |
| `test_models` | 67 | PASS |
| deploy, pipeline, markets, app | all | PASS |

`predictor.py`, `models.py`, `markets.py`, `eligibility.py`, `calibration.py`,
`backtest.py` and `app.py` are **unchanged**. `features.py` is the only numeric module
touched, and its default path is bit-for-bit what it was.

## Gate S5 — mechanism met, improvement not demonstrated

* recency weighting configurable and validated by backtest — ✅ (the evaluation exists; the
  answer was "no improvement")
* opponent-strength adjustment implemented — ✅ and measured to be slightly harmful here
* small samples shrink toward average — ✅ unchanged from `_strength()`
* home/away separated — ✅ unchanged
* **demonstrated improvement** — ✗. On a simulated league with no form drift, recency
  weighting cannot help. Stated rather than dressed up.

---

# Closing Gate S2 — the record that actually flows

Stage 2 left one hole open and named it: `features.py` built its own dicts instead of
constructing `data_schema.MatchRecord`. The audit said the fix "belongs with the feature work
in Stage 5". Stage 5 shipped without it. This closes it.

## What was actually wrong

`MatchRecord` was **an orphan**. `grep` for construction sites across the repository returned
exactly one hit — inside its own test file. Stage 2's claim that the contract is "enforced at
every ingress" was true of the store boundary and false of the feature layer, and the
distinction matters: a schema that only a test constructs is documentation, not enforcement.

## Why it could not simply be swapped in

The two shapes disagree on names:

| `MatchRecord` (contract) | engine dict (every consumer) | consumers |
|---|---|---|
| `goals_scored` | `goals_for` | `aggregate`, `form_string`, app |
| `goals_conceded` | `goals_against` | `aggregate`, `form_string`, app |
| `home_or_away` | `venue` | `aggregate`, app |
| — | `points`, `win`, `draw`, `loss`, `clean_sheet`, `failed_to_score` | `aggregate`, `form_string` |
| — | `shots_conceded`, `shots_on_target_conceded`, `possession_conceded` | `predictor.py` reads `shots_conceded_per_game` |

A naive `MatchRecord(**rec).model_dump()` would have **silently deleted three fields**, and
`predictor.py`'s use of `has_defensive_detail` / `shots_conceded_per_game` would have fallen
back without raising anything. That is the same class of failure as the Stage 5 no-op: a
refactor that reads like a rename and behaves like a deletion.

## The shape of the fix

`MatchRecord` is extended with the defensive view it was missing —
`shots_conceded`, `shots_on_target_conceded`, `possession_opponent` — under the same bounds as
`MatchStats` (`MAX_COUNT`, and the 0-100 possession convention including the `0.54` refusal).
`features.match_record()` now **constructs and validates** one of these, then maps it into the
engine's historical names through a single `_ENGINE_NAMES` table. One object, one validation,
two views.

## Proving it changed nothing

A fixed 12-team synthetic store was scored before and after the change — four windows (5, 6,
10, 15) plus the opponent-adjusted path — and every leaf value of the resulting feature set
compared:

```
leaf values compared: 724
values that differ : 4
non-score differences: 0
```

**Every computed number is identical.** The four differences were mine, and they were a
regression I had just introduced: the contract stores goals as floats, so the human-readable
score line became `"0.0-2.0"`. Fixed by collapsing only the syntactic `.0` (`repr` minus a
trailing `.0`), which leaves fractional adjusted values byte-identical.

## What the new tests pin — 68 checks, up from 57

* a record the engine built **re-validates against the contract**
* the defensive fields survive the round trip (`shots_conceded == 8`, not `None`)
* a `0-1` possession value is **refused**, not stored and later read as 0.54%
* a negative corner count is refused
* a genuine zero is still zero, and aggregates to a real average of zero

Three mutations were applied to confirm the tests bite:

| Mutation | Result |
|---|---|
| drop the defensive fields from the record | **caught** — "shots conceded are carried, not dropped (None)" |
| weaken the 0-1 possession bound | **caught** — "a 0-1 possession value is refused" |
| (baseline, unmutated) | 68/68 pass |

## Gate S2 — now met

* one schema, not several — ✅ **`MatchRecord` is constructed on the production path**
* canonical schema prevents malformed data reaching the predictor — ✅ both ingress *and*
  the feature hand-off
* missing statistics handled correctly — ✅ unchanged
* timezone-aware timestamps — ✅ unchanged

**No longer partially met.** Nothing about the model changed: `predictor.py`, `models.py`,
`markets.py`, `eligibility.py`, `calibration.py`, `backtest.py` and `app.py` keep their
Stage 5 contents, and the defence above means they see exactly the numbers they saw before.

---

# Stage 4 result — Gemini-assisted statistical extraction

## What is verified, and what is not

**This must be read before any claim about Stage 4.** Every test in this stage drives the
module through an injected transport or through `accept()` directly. This sandbox has no
`GOOGLE_API_KEY`, no `GEMINI_API_KEY` and cannot reach `generativelanguage.googleapis.com`.

So the following is proven: the gating, the parsing, the allow-list, the data contract, the
refusal paths, the model fallback, and the guarantee that a missing key cannot affect a
prediction. What is **not** proven: whether a real Gemini call, given a real page, returns a
payload this module accepts. That is one untested seam, and it is untested for lack of a
credential — not for lack of an attempt. The stage report says so rather than implying
end-to-end confidence it has not earned.

To close it, one command (documented in the module docstring):

    python gemini_extract.py --html tests/fixtures/forebet_team_page.html

## The design: three layers, because a prompt is a request

    THE MODEL MAY ONLY RETURN MEASUREMENTS. EVERY VALUE IS CHECKED BY CODE THAT DID NOT
    BELIEVE A WORD OF IT. ANYTHING UNRECOGNISED IS DROPPED.

1. **The instruction** — statistics only; omit what the page does not show; JSON only.
2. **The shape gate** — a forecast key refuses the **whole reply**, before any value is read.
3. **The data contract** — every surviving value goes through `TeamStatRecord`, so the Stage 3
   bounds apply (`possession: 0.54` refused, negative corners refused, xG of 60 refused).

Refusing the whole reply rather than filtering the bad key is the deliberate choice. A model
that attached a prediction to its output demonstrated it does not separate measurement from
opinion; the rest of its numbers have unknown provenance, and the user would never see which
records were tainted.

## Two holes found in already-merged code

The extraction tests were written to attack the gate, and they found the gate was narrower
than it claimed — in `canonical.py`, which every store ingress has depended on since Stage 2.

### Hole 1 — the vocabulary was missing spellings

`FORECAST_MARKERS` contained `probability` but not `probabilities`, `prob_` missed
`probabilities` too, and `chance` was absent entirely. A site's "Chance" column and a plural
"Probabilities" block were both **accepted**, stored, and read as data.

Fixed by matching on the stem `probabilit` (covers singular, plural and adverb) and adding
`chance`. Widening a gate is how real data starts getting refused, so the escape hatch the
module already had — `FORECAST_ALLOWED`, checked first — was extended with this engine's own
market names. `double_chance` contains "chance" and is produced by our score matrix; it must
never be read as somebody else's forecast. All nine market names are asserted to survive.

### Hole 2 — the traversal was asymmetric, and the unguarded side is the common one

`_forecast_paths` refused a forecast key holding a **scalar**, but *recursed into* a forecast
key holding a dict or list. The reasoning was presumably that a forecast-named dict must be a
container of statistics. It is the opposite. The most common real shape is a forecast key
holding the forecast:

```python
{"probabilities": {"home": 0.5, "draw": 0.3, "away": 0.2}}   # accepted before this stage
{"tips": [{"home": 0.5}]}                                    # accepted before this stage
```

Both were passed through whole: the recursion found no forecast-named keys *inside* the dicts
and reported clean. Scalar forecasts were caught; the shape that actually arrives from a
predictions endpoint was not. Fixed by refusing any value under a forecast name, whatever its
type.

**Both holes were silent.** Nothing failed, nothing warned, and no existing test moved —
because the tests exercised the spellings and the shapes the gate already handled. That is the
case for testing the gate adversarially rather than testing that it rejects the examples the
author had in mind.

Mutation-verified:

| Mutation | Result |
|---|---|
| restore the recursive descent into forecast dicts | **caught** (2 failures) |
| remove the plural/chance widening | **caught** (5 failures) |

## The engine runs without it — demonstrated, not asserted

The assignment requires the system to run when Gemini is unavailable. That is a claim about the
engine with this module switched off, so the test builds a real store, predicts a fixture with
no key present, then asks the extractor and predicts again:

```
prediction            ok: True
1X2                   home 0.4217 / draw 0.2270 / away 0.3514
markets issued        1x2, btts, double_chance, total_goals
explanation           None
extraction            ok: False, "no GOOGLE_API_KEY configured"
prediction after      byte-identical
```

And structurally: `predictor.py`, `features.py`, `models.py`, `markets.py` and `backtest.py`
contain no reference to `gemini_extract` at all, so there is no import path by which an absent
extractor could reach the numeric code.

## Provenance: the source is the page, not the model

Extracted records are stored with `source = "gemini-extracted"`. The model transcribed; it did
not observe. Recording `"gemini"` would misattribute a measurement to a tool that cannot
measure anything, and the distinction matters when judging whether a number is trustworthy.

## Gate S4

* Gemini returns validated JSON only — ✅ two gates (shape, then `TeamStatRecord`)
* Gemini never predicts — ✅ refused by name, whole reply, mutation-tested
* Gemini does not calculate predictions — ✅ no numeric module references it
* failure never blocks a prediction — ✅ demonstrated end to end
* no invented statistics — ✅ allow-list plus contract bounds; drops are reported with reasons
* **live behaviour** — ✗ **not verified.** No credential, no network. Stated, not implied.

## Test results — 15/15 suites green

| Suite | Checks | Change |
|---|---|---|
| `test_gemini_extract` | **105** | new |
| `test_no_forecast_contamination` | **82** | 64 → 82 (the two holes) |
| `test_features` | 68 | — |
| `test_providers` | 117 | — |
| `test_data_schema` | 75 | — |
| `test_promotion` | 93 | — |
| `test_snapshots` | 59 | — |
| `test_calibration` | 75 | — |
| `test_eligibility` | 70 | — |
| `test_evidence` | 86 | — |
| `test_models` | 67 | — |
| deploy, pipeline, markets, app | all | — |

`predictor.py`, `features.py`, `models.py`, `markets.py`, `eligibility.py`, `calibration.py`,
`backtest.py`, `app.py` and `legacy/` are untouched. The only numeric-adjacent change is the
widened forecast gate, which is strictly more refusing than before and is proven not to catch
the engine's own vocabulary.

---

# Configuration and credentials — making the key actually work

Requested: the app must work once a Google/Gemini key is set, without any secret in the
repository. `secrets.toml` is git-ignored and a template is committed; that part was already
correct. What was NOT correct is what happened *after* a key was set.

## Three defects, all of which only appear once a key exists

This is the reason the previous stage passed every test and would still have failed for a
user: none of these can show up in an environment with no credential.

### 1. The `secrets.toml` parser could not tell a comment from a setting

`explain.py` and `provider_apifootball.py` each hand-rolled
`re.search(r'KEY\s*=\s*"([^"]+)"')`. Against a realistic file:

```toml
# GOOGLE_API_KEY = "commented-out-old-key"
GOOGLE_API_KEY = "AIzaTheRealKey"
```

the regex returned **`commented-out-old-key`**. A stale key left commented out above the live
one wins, and the failure surfaces as an HTTP 401 with no hint about why. The parser also
truncated any key containing an escaped character, because `[^"]+` knew nothing about escaping.

Replaced with `tomllib` (stdlib since 3.11), which is the actual TOML parser. There was never a
reason to approximate it.

### 2. Streamlit silently overwrote the real environment variable

**This is the worst of the three and it was in merged code.** Streamlit loads
`.streamlit/secrets.toml` INTO `os.environ` the first time `st.secrets` is read, overwriting
any same-named variable the process already had. Reproduced against master:

```
real env var at start: AIzaFromEnvironment
explain.gemini_key() : AIzaRealKey_With-Dash      <- the FILE's value
os.environ now       : AIzaRealKey_With-Dash      <- the env var has been replaced
```

So a container, a CI job, or a Streamlit Cloud deployment that set `GOOGLE_API_KEY` properly
would have it **silently replaced** by whatever a git-ignored local file happened to contain.
In a deployment the file does not exist, so this mostly bit developers and tests - but the
failure mode is a wrong credential with no error, which is the hardest kind to find.

Fixed by snapshotting the environment at import (`_ENVIRONMENT`), before anything can touch it.

### 3. `st.secrets` outside a runtime is a stale process-wide cache

Outside a real Streamlit app run, `st.secrets` is a file parser holding a cache that outlives
the directory it read. During testing it served the previous directory's key, so a
deliberately-malformed file still "yielded" a valid key. `st.secrets` is now consulted only
when `streamlit.runtime.exists()`; otherwise the file on disk, parsed fresh, is the authority.

### 4. The key leaked into error messages

With the key in a `?key=` query parameter, `requests`' own exception text quoted the full URL:

```
network error: HTTPSConnectionPool(host='generativelanguage.googleapis.com', ...)
  Max retries exceeded with url: /v1beta/models/gemini-3.8-flash:generateContent?key=AIza...
```

The credential, in a terminal, screenshot-able. Two independent fixes, because one is not
enough: the key now travels in the `x-goog-api-key` **header** (both forms are accepted by the
API; only the header keeps it out of the URL), and every outbound exception string passes
through `redact()`. Mutation-tested - removing either one re-introduces the leak.

## `config.py` — one place, documented precedence

    environment variable  >  .streamlit/secrets.toml  >  Streamlit Cloud secrets

Environment first because a container must win. The local file next because it is the
developer's copy. Streamlit last because there the file does not exist.

`explain.py`, `gemini_extract.py` and `provider_apifootball.py` now resolve through it, so
there is one order and one parser in the system instead of three copies that had already
drifted apart.

**Model names are configuration, not constants.** Google retires model IDs; a pinned string in
source turns a routine change into a code edit and reports the failure as a bare HTTP 404.
`GEMINI_MODELS="a,b"` overrides the list from the environment or the secrets file. The legacy
v5 module already did this correctly (`GEMINI_MODELS = _env_list(...)`); the current modules
had lost the behaviour.

## Two commands that answer "is my setup right?"

Both print no key, not even a prefix of one:

```
$ python config.py
  secrets file      : .streamlit/secrets.toml (absent)
  Gemini key        : NOT CONFIGURED
  Gemini models     : 2 configured
                      1. gemini-3.8-flash
                      2. gemini-3.5-flash-lite
  API-Football key  : NOT CONFIGURED
```

```
$ python gemini_extract.py --check      # one live call per model, once a key exists
live check : OK
  gemini-3.8-flash           answered
```

`--check` distinguishes the three failures that need different fixes: a rejected key (401), a
retired model ID (404, reported per model), and exhausted quota (429). An empty-but-valid reply
counts as **success** - the call worked and the model had nothing to report; treating that as
failure would make the check useless.

## The seam this closes

Stage 4 reported "no live Gemini call has ever been made" as its one unverified claim. That is
still true of this environment - there is no key here and no route to `googleapis.com` - but it
is no longer unanswerable: `--check` answers it in one command, and reports which of the three
failure modes applies.

## Tests

| Suite | Checks | Change |
|---|---|---|
| `test_config` | **35** | new |
| `test_gemini_extract` | **117** | 105 → 117 (redaction, header, live check) |
| every other suite | unchanged | 16/16 green |

Mutation-verified: reading live `os.environ` instead of the snapshot is caught (1 failure);
removing the header AND the redaction together re-introduces the leak; removing either alone
is caught by the corresponding assertion.

**No secret is hardcoded anywhere.** `test_config` scans every top-level module for
credential-shaped literals (`AIzaSy`, `sk-live`, `gsk_`) and fails if one appears.

---

# Stage E result — expected goals, published only

## The defect, before any new code

The audit noted "missing: xG integration". The reality was worse than a missing feature: xG was
being **silently discarded at four separate layers**, and every one of them looked like it was
working.

```
API-Football returns  {"type": "expected_goals", "value": "1.87"}
provider.STAT_KEYS    no entry            -> the field is dropped. No warning.
match_stats table     no xg column        -> nothing to store it in.
MatchStats            extra="forbid"      -> an unmapped xg key would reject the WHOLE block.
features.py           never mentions xG   -> the model could not have seen it.
```

The third line is the dangerous one. `MatchStats` forbids unknown fields, so a provider row that
included xG under a name the schema did not know would have caused statistics to be rejected —
and the failure would have looked like "the provider returned nothing for this match", which
sends a reader to the wrong place entirely.

The data contract already accepted xG for team statistics (`STAT_BOUNDS["xg"]`), and the
extraction allow-list already named it. Only the per-match path was closed, so xG could arrive
from a web page and never from the API.

## What it does now

xG is stored, carried through the record, aggregated with a sample count, and optionally
blended into the Poisson rate. Four rules, each with a test that fails if it is broken:

**NULL is not zero.** A provider that publishes no xG yields `xg_per_game: None`,
`n_xg: 0`, `has_xg: False`. A zero would be a claim that the team created nothing.

**It is never derived.** Nothing computes xG from shot counts. A manufactured xG is
indistinguishable from a measured one once it reaches the model, and the entire reason to
prefer xG is that it measures chances rather than outcomes. Mutation A replaced the xG list
with `shots * 0.12` and 5 checks failed.

**A sample is required.** Below `XG_MIN_SAMPLE = 3` the value is reported and not used, and
`n_xg` says why. Two matches of xG is noise with a decimal point.

**The blend is off by default.** `XG_BLEND = 0.0`, bounded at 0.75. There is no evidence in
this repository that blending xG improves a prediction, because no real match data has ever
been through this engine. The project's own rule is that a model which has not demonstrated an
improvement does not replace the champion, so `set_xg_blend()` exists to make the measurement
possible rather than to be used on faith.

## The property that mattered most

Every existing store has no xG in it. So the only thing this stage could not be allowed to do
is change a probability for those stores. A fixed league was scored before and after across
four windows:

```
before: 2189 bytes | after: 2189 bytes
IDENTICAL — every probability unchanged for a store with no xG
```

And the user is told what happened, rather than left guessing:

```
- shot data incomplete - rates based on goals only
- no published xG - rates based on goals only
- estimates shrunk toward the league average (k = 4/14, 5/15)
```

That middle line was initially missing. The first version only emitted an xG note when the
blend was switched on, which meant a published xG that was being ignored looked exactly like no
xG at all. A note is a statement of fact about what happened, so the state is now reported in
all three cases: published and used, published and ignored, not published.

## Migration

An existing `iszyodds.db` gains the two columns on connect through the mechanism already in
`canonical._migrate()`. Tested against a database built with the real pre-Stage-6 column list.

## Gate E

* xG used only where published — ✅ nothing derives it; a mutation proves the test bites
* NULL not zero — ✅ `None` / `n_xg=0` / `has_xg=False`
* opponent-adjusted attack/defence with shrinkage — ✅ unchanged from Stage 5, still off
* exponential recency validated by backtest — ✅ Stage 5: measured, **not** an improvement,
  so not enabled
* chronological Elo without leakage — ✅ unchanged (`models.build_elo_ratings`)
* **blend demonstrated to improve predictions** — ✗ **not attempted.** No real data exists to
  measure it, and inventing the measurement would be the same error as inventing the xG.

## Test results — 17/17 suites green

| Suite | Checks | Change |
|---|---|---|
| `test_xg` | **47** | new |
| `test_config` | 35 | — |
| `test_providers` | 117 | — |
| `test_gemini_extract` | 117 | — |
| `test_features` | 68 | — |
| `test_data_schema` | 75 | — |
| `test_no_forecast_contamination` | 82 | — |
| `test_promotion` | 93 | — |
| `test_snapshots` | 59 | — |
| `test_calibration` | 75 | — |
| `test_eligibility` | 70 | — |
| `test_evidence` | 86 | — |
| `test_models` | 67 | — |
| deploy, pipeline, markets, app | all PASS | — |

Four mutations confirm the new tests bite: manufacturing xG from shots (5 failures), treating
missing as zero (5), enabling the blend by default (6), and removing the contract bound (7).

Files touched: `canonical.py` (schema + `STAT_COLUMNS`), `data_schema.py` (bounds),
`provider_apifootball.py` (mapping), `features.py` (record + aggregate), `predictor.py` (blend).
`models.py`, `markets.py`, `eligibility.py`, `calibration.py`, `backtest.py` and `app.py` are
unchanged.

---

# Stage F result — four readiness states, and what separates them

## The defect: a vocabulary nobody could act on

The assignment asks for `READY / LIMITED / INSUFFICIENT_DATA / UNAVAILABLE`. The engine
spoke a five-word dialect of its own:

| Was | Written where | What it actually said |
|---|---|---|
| `READY` | markets.py | evidence complete |
| `READY_WITH_LIMITATIONS` | markets.py | evidence present, some optional missing |
| `ABSTAIN` | markets.py | too few matches |
| `NOT_READY` | markets.py | required evidence missing — **for any reason** |
| `PARTIALLY_READY` | markets.py | reported at MATCH level: "some of this fixture works" |

Two problems, and only one of them is about names.

**The names.** `READY_WITH_LIMITATIONS` is `LIMITED` spelled longer; `ABSTAIN` describes what
the engine does rather than what the market is. Renaming those is clerical.

**`NOT_READY` was two different facts wearing one word.** A market with two of the three
matches it needs, and a market whose provider has never published a corner count, both
reported `NOT_READY`. The first resolves itself in a fortnight. The second resolves itself
never. A user reading "not ready" cannot tell which one they are looking at, so the honest
advice — *wait* in one case, *stop waiting* in the other — was unavailable. That is the defect
the four-state vocabulary exists to fix, and it is the reason this stage is not a rename.

**`PARTIALLY_READY` was deleted rather than renamed.** It is not one of the four, and the
temptation was to map it onto `LIMITED`. That would have been a mistake: `LIMITED` is a
property of a MARKET (usable, but on incomplete inputs), while `PARTIALLY_READY` was a
property of a FIXTURE (some markets work, some do not). Those are not the same axis. Worse,
`PARTIALLY_READY` was true of almost every real fixture — a provider that publishes goals and
nothing else makes every fixture partially ready — so the state distinguished nothing while
looking informative. `assess_all()` now returns a `match_state` built from the same four
states, and the per-market `issued`/`state` columns carry the detail that the old word was
standing in for.

## The mapping, and the condition behind each

| Was | Now | Condition |
|---|---|---|
| `READY` | `READY` | every required input present and adequate, no optional missing |
| `READY_WITH_LIMITATIONS` | `LIMITED` | usable, but some optional evidence is missing |
| `NOT_READY` | `INSUFFICIENT_DATA` | a required input is missing but obtainable: thin sample, unusable baseline, or a paired feature held for one side only |
| `NOT_READY` | `UNAVAILABLE` | every required non-baseline feature is *"not published for either team"* — no amount of waiting changes it |
| `ABSTAIN` | `INSUFFICIENT_DATA` | `n < min_matches`; the assessment now also carries `needed = min_matches - n` |
| `PARTIALLY_READY` | — | deleted; the fixture answer is `match_state`, the detail is per market |

`assess_market()` gained two fields that make the distinction inspectable rather than
inferred from prose: `structural` (is this absence permanent?) and `needed` (how many more
matches would close the gap?). `side_missing` names the features that are one-sided, because
"nobody publishes shots" and "we hold no shots for the away team" block the same market for
different reasons.

## The bug in the first version of my own rule

The first cut of `match_state` was:

```python
elif any(m.get("structural") for m in by_market.values()):
    match_state = UNAVAILABLE
```

*Any* structural market made the whole fixture `UNAVAILABLE`. A fixture with two matches of
form and no shot statistics has one gap the calendar fixes and one it never will — and that
rule called it hopeless. It was the same class of error as the one this stage set out to
remove, pointing the other way: rather than telling the user to wait for something that will
never arrive, it told them not to wait for something that will arrive next week.

The rule is now `UNAVAILABLE` only when every blocked market is blocked permanently:

```python
permanent = [m for m in by_market.values() if m["state"] == UNAVAILABLE]
temporary = [m for m in by_market.values() if m["state"] == INSUFFICIENT_DATA]
match_state = UNAVAILABLE if permanent and not temporary else INSUFFICIENT_DATA
```

`tests/test_market_states.py` §9 fails on the old rule — mutation A, five failures.

## Gate F

| Fixture | Per-market outcome | `match_state` |
|---|---|---|
| goals + shots both sides, no corners | issued 1X2/DC/OU/BTTS `READY`; corners `UNAVAILABLE` (structural) | **READY** |
| goals only, both sides | issued markets `LIMITED` (shots optional) | **LIMITED** |
| 2 matches each, goals only | 1X2 `INSUFFICIENT_DATA` (`needed=1`); corners `UNAVAILABLE` | **INSUFFICIENT_DATA** |
| 6 matches each, no usable baseline | 1X2 `INSUFFICIENT_DATA` (`structural=False`) | **INSUFFICIENT_DATA** |
| 6 matches, shots for home only | shots `INSUFFICIENT_DATA`, `side_missing=["shots"]` | **LIMITED** (1X2 still issued) |
| no data at all | every market `UNAVAILABLE` | **UNAVAILABLE** |

The third row is the one worth looking at: two markets are blocked for two different reasons,
and the fixture is reported as the fixable one, because waiting does help with part of it.

Readiness is still not issuance. With full corner data `corners` is `READY` and `issued` is
`False` — no model computes it — and `test_market_states.py` §10 asserts that every issued
market is a subset of the ready ones and that the ready count exceeds it (9 vs 4).

## Test results — 18/18 suites green

| Suite | Checks | Change |
|---|---|---|
| `test_market_states` | **58** | new |
| `test_xg` | 47 | — |
| `test_gemini_extract`, `test_providers` | 117 each | — |
| `test_promotion` | 93 | — |
| `test_evidence` | 86 | — |
| `test_no_forecast_contamination` | 82 | — |
| `test_calibration`, `test_data_schema` | 75 each | — |
| `test_eligibility` | 70 | — |
| `test_features`, `test_models` | 68, 67 | — |
| `test_snapshots` | 59 | — |
| `test_config` | 35 | — |
| deploy, pipeline, markets, app | all PASS | — |

Four mutations of the new code, each caught:

| Mutation | Failures |
|---|---|
| A — `UNAVAILABLE` whenever anything is structural (the first-draft bug) | 5 |
| B — one-sided absence treated as structural | 2 |
| C — thin sample reported as `UNAVAILABLE` | 6 |
| D — readiness merged back into issuance | 5 |
| E — refusal path returns without the state or the table | 7 |
| F — the `UNAVAILABLE` advice replaced by the `INSUFFICIENT_DATA` advice | 1 |

Files touched: `markets.py` (states, `structural`/`needed`/`side_missing`, `match_state`),
`predictor.py` (uses `USABLE_STATES` instead of spelling the pair out), `app.py` (states read
from the registry, `render_coverage()` shared by both paths, the refusal path now explains
itself), `tests/test_app.py` (refusal-path checks), `tests/test_markets.py`, `tests/test_eligibility.py`,
`tests/test_calibration.py`, `tests/test_no_forecast_contamination.py` (fixture strings),
`tests/test_deploy.py` (vocabulary guards), `tests/test_market_states.py` (new),
`.github/workflows/deploy-checks.yml`. `models.py`, `eligibility.py`, `calibration.py`,
`backtest.py` and `legacy/` are unchanged.

## The hole the pre-merge check found

Asking "is this ready?" and then checking the *render path* rather than the model output
turned up something the suite could not see: `render_prediction()` returned immediately on a
refused fixture —

```python
if not prediction or not prediction.get("available"):
    st.warning(...)
    return                      # <- the coverage table lives below this line
```

— so the per-market table, the only place the four states reached a user, was drawn **only
for fixtures that produced a number**. Refusals are the common case. The whole point of
`INSUFFICIENT_DATA` versus `UNAVAILABLE` is to tell a user what to do when there is no
number, and the one screen where that matters never showed it. §9 of the new suite proves the
states are computed correctly; nothing proved they were *visible*.

The refusal path now renders the state, one sentence saying what to do about it, and the
per-market table:

> **What this means:** `INSUFFICIENT_DATA` — More matches will fix this. The detail column
> says how many for each market that is waiting on the calendar.

for a thin fixture, and

> **What this means:** `UNAVAILABLE` — This is not a shortage of history — the source does
> not publish the figures these markets need, so waiting will not change it.

with no data at all. Both sentences now have a test that fails without them (mutations E and
F below: 7 failures and 1 failure respectively). Mutation F is the interesting one — it
replaces the `UNAVAILABLE` sentence with the `INSUFFICIENT_DATA` one, which is precisely the
collapse this stage exists to prevent, and the suite catches it.

`render_coverage()` was extracted from `render_prediction()` so the table has one
implementation and can be called from both paths.

## What this stage does not claim

Renaming a state does not make a market predictable. `correct_score` and `team_goals` remain
registered but unmodelled — the deferred work — and still report `issued: False` with a reason
that says so. The four states make the engine's honesty legible; they add no accuracy, and
nothing here was measured against outcomes.

---

# Stage G result — a league season the backtest can actually score

## Why this stage exists

Every number this project has reported came from `tests/fake_provider.py`. Not because the
engine was unmeasured, but because `backtest.run()` is a **pure read of the store** — it never
calls the provider — and nothing could put a real season into that store. The only route in
was `pipeline.sync_day()` per calendar date: 380 Premier League matches spread over ~250
dates, hundreds of requests against a 100/day plan.

So the four mechanisms still switched off — recency, opponent adjustment, the xG blend, and
Gemini's live behaviour — were unmeasurable for a structural reason, not a mathematical one.

`provider.league_fixtures()` already answered a whole competition in one logical read, with
paging bounded at 5 calls. It was wired to the league *baseline* only. At 100 rows per page a
complete Premier League season is 5 pages, so the primitive was already sufficient; nobody had
connected it to the thing that needed it.

## What was built

`acquisition.build_league_history()` — one league-season into the store:

| Step | Requests |
|---|---|
| League fixtures, finished only | 1–5 |
| Statistics, 20 matches per batch (~300 finished) | ~15 |
| **Total for a whole season** | **16–21** |

Wrapped by `pipeline.sync_league_history()` and surfaced as a **"Load a league season first"**
expander in the Backtest tab. Verified against the shared fake: 300 matches stored, 600
statistics rows, 1.79 s, 16 requests.

The report states what it did not get: `complete` is False when the paging bound was hit,
`notes` carries the reason, and a re-run costs one request because everything already held is
skipped.

## Three defects found by building it

**1. Passing volume was rejected by the data contract — and it took everything with it.**

`MAX_COUNT = 100` was applied to every per-match count, including `passes_total`. A Premier
League side completes 400–600 passes. One bad field fails the whole `MatchStats` block, so
`store_statistics()` returned 0 for **every match in the league**. The statistics table stayed
empty, shots/corners/possession features were all `None`, and the engine refused matches it
had the data for.

This was invisible in production for a specific reason: the app fetches history one fixture at
a time, so a single empty statistics block looks like a provider that did not publish that
match. It only became visible when ingesting 300 matches at once and asking the store what it
held.

Fixed with a separate `MAX_PASSES = 2000`: realistic volume accepted, a season total (20,000)
still refused, and `MAX_COUNT` still applies to shots and corners.

**2. A failed store was reported as a success.**

`ensure_statistics()` called `canonical.store_statistics(...)` and incremented `stored` without
looking at the return value. With the passes bug active it reported `stored: 300` while the
table held zero rows. It now counts `refused` separately, marks the attempt `"refused"` rather
than `"empty"` — so a later run retries it, since the provider *did* publish those figures —
and sets `ok: False`.

**3. `backtest.run(limit=...)` was accepted, offered in the UI as "Max matches", and ignored.**

A user asking for 50 matches got the whole store. Now truncation is applied after the
chronological sort, so `limit=N` means the same experiment every run, and both the report and
`format_report()` say when a run was truncated — including on the branch where the run
produced nothing scoreable, which is where it matters most.

## What this does and does not settle

It makes a real measurement *possible*. It does not perform one: that needs a provider key and
outbound network, neither of which this sandbox has. A Premier League, 2025/26, one window, one
cutoff, eight configurations — that is the run that finally answers whether recency, opponent
adjustment and the xG blend help on real football rather than on a generator.

## Test results — 19/19 suites green

`test_ingest` adds 34 checks over seven sections: cost, and that it is ~24 requests rather than
380; the backtest scoring real stored matches; `limit` actually limiting; a re-run costing
nothing; a partial read never reported as complete; the budget honoured; and the passes bound
with statistics proven present in the table rather than merely counted.

Four mutations, all caught:

| Mutation | Failures |
|---|---|
| A — apply `MAX_COUNT` to passing volume again | 7 |
| B — ignore `store_statistics()`'s return value | 4 |
| C — ignore `limit` again | 1 |
| D — report a truncated read as complete | 2 |

`test_deploy.py` gained guards that a realistic passing volume passes the contract, that a
season total does not, and that `backtest.run` still truncates.

Files touched: `acquisition.py` (ingestion + refusal accounting), `pipeline.py` (wrapper),
`backtest.py` (`limit`, truncation reporting), `data_schema.py` (`MAX_PASSES`),
`provider_apifootball.py` (partial-read note), `app.py` (the button), `tests/test_ingest.py`
(new), `tests/test_deploy.py`, `.github/workflows/deploy-checks.yml`.
