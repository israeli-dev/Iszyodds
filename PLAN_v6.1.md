# v6.1 Audit and Migration Plan

**Directive:** Evidence-Driven Data Pipeline, Adaptive Statistical Prediction, AI-Assisted
Recovery and Model Intelligence
**Branch:** `arena/a735f992-iszyodds` from `30db009`

---

## Part 1 — Why the screenshot happened (root-cause audit)

The Day Card shows fourteen fixtures, **every one refused**, with the same message:
`home team has no qualifying matches; away team has no qualifying matches`. The sidebar
shows only **3 requests used** and 97 remaining. A shortage of quota or coverage cannot
explain that. It is a lookup bug, and it is the single highest-priority fix.

### Defect A1 — `last=` returns the *wrong* matches (critical)

`pipeline.sync_team_history()` calls `provider.team_fixtures(team_id, last=20, before=kickoff)`.

API-Football's `last` parameter means **the newest N fixtures in the season**, not "the most
recent N played". In November, for a team with a full run-in ahead, the newest 20 fixtures
are all scheduled. The client then applies its own anti-leakage filter
(`kickoff_utc < before`), which removes every one of them.

Measured with a faithful fake provider (16 played, 22 upcoming):

| Request | Rows returned | Finished | Home matches |
|---|---|---|---|
| `last=20, before=…` (current) | 0 | 0 | **0** → refused |
| `to=…` without `last` (fix) | 16 | 16 | **8** → predicts |

The anti-leakage filter was correct and did its job. It was handed a list of future
fixtures and correctly emptied it. The bug is that the *request* asked for the wrong set.

### Defect A2 — the league baseline is never obtainable (high)

`features.league_baseline()` requires **20** finished matches in the same league *and*
season. `sync_league_baseline()` walks back day by day calling
`fixtures_by_date(day, league_ids=[...])`, which returns **every** match on that date across
all competitions and then filters — an expensive way to collect one league's history, and it
abandons after 21 days with whatever it accumulated. For a league whose matches are spread
across dates this reliably fails.

The correct call is `GET /fixtures?league={id}&season={year}&to={date}`, which returns the
whole league's finished matches in **one** request.

### Defect A3 — history is not venue-balanced (medium)

The Poisson model compares home form against away form. A request that returns a flat list
of recent matches hands `features.team_features()` roughly half home and half away, so a
window of 5 often yields 2 home matches — below the 3-match minimum. Venue-specific windows
must be filled explicitly.

### Defect A4 — all-or-nothing prediction (high, strategic)

`predictor.predict()` requires both sides *and* the league baseline before returning
*anything*. So a missing corners dataset, or one side's thin history, suppresses the 1X2
prediction entirely. This is the "difficult to get complete data that leads to a prediction"
problem. The directive's Phase 8 and Phase 11 address it: markets must be evaluated
independently, and a market with sufficient evidence should proceed while an unrelated
market abstains.

### Defect A5 — no evidence accounting (strategic)

Observations are stored without provenance. There is no way to answer "which provider said
this, when, and was it validated?" — Phase 4 requires it, and Phase 12's reproducibility
requires it too.

---

## Part 2 — What is already sound (do not rebuild)

| Capability | Status | Note |
|---|---|---|
| Provider client, error/quota handling | Keep | Verified against the v3 docs, incl. `/status` shape and per-minute limits |
| Canonical fixture identity + UNIQUE key | Keep | Provider id is permanent per the docs |
| Conflict flagging, reschedule history | Keep | Correct behaviour, tested |
| Missing-stays-NULL feature contract | **Keep and extend** | This is the foundation of Phase 6 |
| Poisson engine + shrinkage | Keep | Shrinkage validated by backtest (91% → 51%) |
| Anti-leakage SQL cutoff | Keep | Correct; enforced at the query, not by convention |
| Explanation validator | Keep | Only LLM surface; already rejects invented numbers |
| Backtest metrics | Keep, extend | Add per-market and per-league breakdowns |

The directive says not to delete working logic without demonstrating the replacement is
better. Nothing above is being replaced; it is being extended.

---

## Part 3 — Target architecture (adapted to this repository)

The suggested tree is a full application skeleton. This repository is a single Streamlit
app with nine modules, and the directive explicitly says not to force a rewrite to match
directory names. The mapping is therefore by *responsibility*, not by path:

| Directive module | Lives in (v6.1) | Change |
|---|---|---|
| `data/providers/` | `provider_apifootball.py` | Extend: pagination, league-wide, venue-aware |
| `data/ingestion/` | **`acquisition.py`** (new) | Plan history/baseline retrieval, quota-aware |
| `data/normalization/` | `provider_apifootball.map_fixture` | Keep |
| `data/validation/` | `validation.py` | Extend: evidence states, reconciliation |
| `data/evidence/` | **`evidence.py`** (new) | Done — five classes, reconciliation, audit |
| `data/recovery/` | **`recovery.py`** (new) | Phase 5 bounded retrieval planner |
| `features/` | `features.py` | Extend: eligibility, sample quality |
| `features/feature_eligibility.py` | **`eligibility.py`** (new) | Done — Phase 7 fairness engine |
| `prediction/market_registry` | **`markets.py`** (new) | Phase 8 |
| `prediction/poisson.py` | `predictor.py` | Keep |
| `prediction/dixon_coles.py`, `elo.py`, `baseline.py` | **`models.py`** (new) | Phase 9 |
| `prediction/abstention.py` | **`readiness.py`** (new) | Phase 11 |
| `prediction/uncertainty.py` | `readiness.py` | Phase 10 outputs |
| `evaluation/` | `backtest.py` | Extend: per-market, model comparison |
| `storage/snapshots.py` | **`snapshots.py`** (new) | Phase 12 |
| `interface/` | `app.py` | Extend, keep visual identity |

New modules are added only where the responsibility has no home today. Existing modules
keep their names so the 800-line `app.py` and the three test suites continue to run.

---

## Part 4 — Execution order

Each stage ships with tests and is complete on its own. Nothing is left half-wired.

| Stage | Work | Why this order |
|---|---|---|
| **S1** ✅ | Acquisition repair: `to=`-bounded history, league-wide baseline, batched statistics, session memo | **Done.** See "Stage 1 result" below. |
| **S2** ✅ | Evidence layer + reconciliation (Phase 4) | **Done.** See "Stage 2 result". |
| **S3** ✅ | Eligibility / team fairness (Phase 7) | Symmetrical missing-data policy, sample-size fairness |
| **S4** ✅ | Market registry + readiness/abstention (Phases 8, 11) | **Done.** See "Stage 4 result". |
| **S5** ✅ | Model families: Dixon-Coles, Elo, baseline, validated ensemble (Phase 9) | **Done.** See "Stage 5 result". |
| **S6** ✅ | Calibration, uncertainty, disagreement (Phase 10) | **Done.** See "Stage 6 result". |
| **S7** ✅ | Snapshots + reproducibility (Phase 12) | **Done.** See "Stage 7 result". |
| **S8** ✅ | Backtest extension: per-market, champion/challenger (Phase 13) | **Done.** See "Stage 8 result". |
| **S9** ✅ | UI: readiness, per-market display, evidence panels (Phase 16) | **Done.** See "Stage 9 result". |

---

## Part 5 — Acceptance gates

A stage is not complete until its gate passes:

1. **S1 gate** — the screenshot scenario predicts. A fixture whose teams have a full season
   of history must produce a prediction with the league baseline present, using a bounded
   number of requests.
2. **S2 gate** — every stored observation can state its provider, endpoint, timestamps and
   validation status; conflicting values from two providers are preserved, not averaged.
3. **S3 gate** — removing one team's feature removes it for both; a better-documented team
   never receives an advantage; 3 matches are never treated as equivalent to 15.
4. **S4 gate** — a missing corners dataset suppresses only the corners market; 1X2 proceeds.
   Every market reports one of the four readiness states.
5. **S5 gate** — each model is independently reproducible from a frozen feature snapshot;
   the ensemble is only used where out-of-sample testing beats the best single model.
6. **S6 gate** — probabilities, data quality, uncertainty and disagreement are reported
   separately and are never conflated.
7. **S7 gate** — re-running a stored snapshot reproduces identical numbers.
8. **S8 gate** — no future-data leakage in any walk-forward evaluation.
9. **S9 gate** — every number on screen must have a model behind it. A market the evidence
   supports but no model computes is shown as such, never as available.

---

## Part 6 — Explicit non-goals for this pass

Stated so the scope cannot quietly expand:

- No full directory restructure. Modules are added where a responsibility has no home.
- No new data provider until its capabilities are verified. A provider added on reputation
  alone is a source of silent error.
- No LLM in any numerical path. Gemini may plan retrieval and explain results only, and the
  system must remain fully functional with no key configured.
- No ROI claims. Historical odds are not in the store, and inventing them would repeat the
  failure this project already corrected once.

---

## Stage 1 result

The screenshot is explained and fixed. Measured on a simulated 20-team league, 12 matchdays
played, one round to come — the same shape as a real late-November card:

| | Before | After |
|---|---|---|
| Fixtures predicted | **0 of 10** | **10 of 10** |
| Reason shown | "home team has no qualifying matches" ×10 | — |
| Data completeness | — | 100% on every fixture |
| Requests, cold | 40 (and still refused) | **36** |
| Requests, warm | 40 | **8** |

### What was wrong

`sync_team_history` asked for `last=20`. On API-Football that means *the newest twenty
fixtures in the season*, which mid-season are all scheduled. The client's anti-leakage
filter then correctly removed every one, and the team appeared to have no history at all.
Two further problems compounded it: the league baseline walked back one day per request and
usually never reached its 20-match threshold, and statistics were fetched one match at a
time.

### What changed

- **History is requested by date, not by count.** `team_fixtures(..., before=kickoff)`
  issues `to=<kickoff>`, which returns what was actually played.
- **League baseline is one request.** `league_fixtures(league, season, to=date)` returns the
  whole competition; the day-at-a-time walk is gone.
- **Statistics are batched.** The docs state `fixtures?ids=` (max 20) includes statistics
  inline. Sixteen per-match requests became one or two.
- **Venue split happens locally.** The model wants home form and away form separately; both
  come from one response, so the split costs nothing.
- **Session memo.** A team appearing twice on a card is fetched once.
- **The skip check requires statistics, not just fixtures.** Five stored matches with no
  statistics would have produced a confidently poor prediction instead of a refusal — the
  more dangerous failure of the two.

### Regression tests added

- `3b` reproduces the exact bug (`last=20` yields only future fixtures) and proves the
  bounded, venue-specific request fixes it.
- `4b` asserts the league baseline costs one request and is skipped entirely on a second call.
- The shared test fake now mirrors the real `last` truncation, which is why it now catches
  this class of bug instead of hiding it.

### A design flaw found while testing

`acquisition.py` bound the provider with `import provider_apifootball as provider`, a
module-level alias captured once at import. Tests substitute a fake by patching
`provider_apifootball`, so the fake was silently ignored and calls fell through to the real
HTTP client. Both modules now resolve the provider through the module object, and
`install_fake()` patches every consumer rather than only `pipeline`.

---

## Stage 4 result

The other half of the user's complaint — "it's difficult to get complete data that leads to
a prediction" — was architectural, not a data shortage. The engine had one switch: predict
everything, or refuse everything. A missing corners dataset suppressed the 1X2 line, which
never used corners.

### What changed

`markets.py` declares, for each market, what it requires, what merely improves it, and how
much history is enough. `predictor.predict()` now assesses every market independently and
returns a per-market verdict alongside the numbers.

Measured on a fixture where the provider publishes shots and possession but **no corners**:

| Market | Before | After |
|---|---|---|
| Match result (1X2) | refused with everything else | ✅ ready |
| Double chance | refused | ✅ ready |
| Over/Under 1.5, 2.5, 3.5 | refused | ✅ ready |
| Both teams to score | refused | ✅ ready |
| Correct score | refused | ✅ ready |
| Team goals | refused | ✅ ready |
| Total shots | refused | ⏸️ abstained (4 matches, needs 5) |
| Shots on target | refused | ⏸️ abstained |
| Corners | refused | ⏸️ abstained |

Six markets produced where the old design produced none, and the three that are missing are
named with their reason instead of being silently absent.

### Three bugs found while building it

1. **Readiness checked presence, not usability.** A league baseline with `available: True`
   and no goal averages was counted as ready, so the UI would have promised a 1X2 market the
   engine then refused with "league baseline unavailable". The registry now requires the
   numbers the model actually divides by.

2. **`acquisition.py` captured the provider in an import-time alias**, so a fake installed by
   patching the provider module was silently ignored and calls fell through to the real HTTP
   client. Both modules now resolve through the module object.

3. **The test fake mirrored the bug rather than the provider.** It applied `last` after
   filtering instead of at the query, which is why the suite stayed green while the app
   refused every match. It now truncates at the query, like the real API.

### Team fairness (Phase 7) is implemented, not just documented

A paired comparative feature is used only when **both** teams have it. With home shot data
present and away shot data missing, the shots market is refused — and refused identically
when the situation is mirrored. The better-documented team never gains an advantage, and
half a comparison is never presented as a comparison.

---

## Stage 5 result

The engine had one model. One model cannot disagree with itself, so the directive's required
"model disagreement" signal was structurally undefined — there was nothing to compare. Four
independent families now answer every fixture, and the engine reports all of them plus how
far apart they are.

### The four families, and why each one exists

| Model | What it uses | Why it is a genuinely different opinion |
|---|---|---|
| Poisson | goal rates, home/away strength, shrunk to league mean | the incumbent; scores treated as independent |
| Dixon-Coles | the same two rates | corrects a **measured** defect: independent Poisson under-rates 0-0 and 1-1 |
| Elo | results only | cannot be fooled by a quirk in the shot or possession features |
| Baseline | league frequencies, teams ignored | the floor — a model that cannot beat "the home side usually wins" has learned nothing |

Every model obeys one contract: it returns a distribution that sums to 1, or it returns
**nothing** with a stated reason. None of them substitutes a default for a missing input.

### The ensemble is measured, not assumed — and it is currently OFF

The directive is explicit that more models do not automatically mean better accuracy, and
`backtest.py` now settles the question with a paired test instead of an opinion. On a
simulated league of 20 teams over 60 matchdays (528 scored matches, walk-forward, no leakage):

| Model | Accuracy | Log loss | Brier |
|---|---|---|---|
| Elo | 46.0% | **1.0613** | **0.6394** |
| Baseline | 44.9% | 1.0698 | 0.6466 |
| Poisson | 42.8% | 1.0705 | 0.6467 |
| Dixon-Coles | 42.8% | 1.0724 | 0.6472 |
| *equal blend of all four* | — | 1.0585 | — |
| *equal blend of the best two* | — | 1.0559 | — |

Both blends beat the best single model on raw log loss — and **neither improvement is larger
than two standard errors** (0.0028 ± 0.0081 and 0.0054 ± 0.0062). So the ensemble is not
used. Reporting that honestly is the point: the blend *looks* better, and the test says the
difference is indistinguishable from luck on this sample. `ensemble()` defaults to returning
a single model and reports disagreement instead, and it **refuses** weights that name a model
which did not run.

The incumbent Poisson is still the headline number, because nothing has yet beaten it by a
margin that survives the test. Elo's lead here is a property of a synthetic league, not
evidence about real football.

### Disagreement is a real signal

On a worked fixture, adding Elo to the comparison moved agreement from **low** to
**moderate** (max spread across models 13.6 percentage points on the most contested outcome).
That is the intended behaviour: disagreement is surfaced as information about the fixture,
never averaged away to make one confident-looking number.

### Three bugs found while building it

1. **Dixon-Coles moved probability mass and never put it back.** The correction multiplicatively
   shifts four cells, and the docstring said "renormalises" while the code did not. The grid
   summed to 0.9982 at ρ = −0.11, so every 1X2 figure inherited that error. This is the
   failure mode where the comment is the only thing asserting the invariant.

2. **Elo abstained in the app while passing its own tests.** `build_elo_ratings()` required a
   `status` field, but the production query selects only the columns it needs and `status` is
   not one of them — so every row was discarded and Elo silently never ran. Tests supplied the
   field by hand and therefore never saw it. Measured before the fix: 31 finished matches in
   the store, 0 ratings produced.

3. **The shots-on-target refinement was a no-op that advertised itself.** It called
   `_strength()` without a sample size, and that function returns exactly `1.0` when the count
   is zero — so the adjustment never fired while the note claimed the rates had been adjusted.
   Fixed, and measured honestly: on a simulated league where shots carry more signal than
   goals, log loss moved 1.0781 → 1.0780. It is enabled because the note must be true, not
   because a gain is established. The note is now emitted only when a number actually moved.

### Gate S5 — met, with one qualification

* each model is independently reproducible from the same feature set — ✅ identical output on
  repeated runs, asserted in `tests/test_models.py`
* the ensemble is used only where out-of-sample testing beats the best single model — ✅ and
  the current verdict is *not justified*, which the code obeys rather than overrides

The qualification: the evidence above comes from simulated leagues, because the sandbox has no
outbound network and no live provider response has been exercised. The harness is real; the
verdict must be re-run on stored real results once the deployed app has them.

---

## Stage 2 result

Audit defect A5 said observations are stored without provenance. They were: a fixture row could
say what a score was, but not which provider published it, through which call, or whether
anything had checked it. A number with no provenance is indistinguishable from one that was
invented.

### The five evidence classes, and what makes them enforceable

| Class | Meaning |
|---|---|
| `VERIFIED_DIRECT` | the provider published this and it was stored unmodified |
| `VERIFIED_DERIVED` | computed from verified values by a rule that can be re-run |
| `ESTIMATED` | a model produced it — including our own Elo ratings |
| `UNAVAILABLE` | the source does not have it; the value is absent, not zero |
| `CONFLICTED` | two sources disagree and neither can be established as correct |

These are not a confidence score, and the difference is the point. A probability says how
likely an outcome is; an evidence class says how the input was obtained. Conflating them is
how "75% likely" gets misread as "75% reliable".

Three of the rules are enforced by the constructors rather than by convention, because a
convention is something a later edit can quietly ignore:

* `CONFLICTED` with fewer than two candidates raises — one value cannot conflict with itself
* `UNAVAILABLE` carrying a value raises — a missing number is not a zero
* two candidates holding the *same* value raise — that is corroboration, and mislabelling
  agreement as conflict would poison the record with false alarms

### Conflicting values are preserved, never averaged

`reconcile()` takes every source's view of one field and returns exactly one of: a verified
value (all agree), `UNAVAILABLE` (nobody has it), or `CONFLICTED` (they disagree). There is
no "prefer the first provider" branch and no mean. Two providers disagreeing about a score
does not make the truth halfway between them.

A conflicted value is not merely flagged, it is **unusable**: `is_usable(CONFLICTED)` is
`False`, so a disputed figure cannot reach the model at all.

### Nothing can upgrade a classification

The directive forbids a language model promoting its own output to verified. The guarantee
here is structural: there is no function in `evidence.py` that sets an evidence class, so
the explanation layer has no route to reclassify anything. `FEATURE_EVIDENCE` maps each input
to the strongest class it is *allowed* to claim — goals averages are
`VERIFIED_DERIVED`, and the Elo rating is `ESTIMATED`, because a rating we computed is a
defensible estimate and calling it verified would overstate what it is.

### Provenance is stored append-only, with its endpoint

A new `observations` table records one row per claim, keyed by provider and field. It is
**not** a column on `fixtures`, because a single column can hold only one answer — storing
evidence on the row would force a conflict to be resolved before it could be recorded, which
is the exact silent resolution this stage exists to prevent.

Measured behaviour:

| Action | Result |
|---|---|
| first sync, 2 observations | 2 written, 0 skipped |
| identical re-sync | 0 written, 2 skipped (no history inflation) |
| one value genuinely changes | 1 written, previous claim retained |
| history read back | 3 rows — the old value survives alongside the new |

Every row keeps its endpoint, class and timestamp, so a stored number can be traced to the
call that produced it.

### Interface

The prediction screen gains a "Where these numbers come from" panel: a count of how many
inputs are published or calculated, a table labelling each one, and a separate block listing
any source disagreement with both values shown. It sits behind an expander, carries no
specification text, and states the conflict rather than resolving it.

### Gate S2 — met

* every stored observation states its provider, endpoint and timestamp — ✅
* conflicting values from two providers are preserved, not averaged — ✅ asserted directly,
  including that no midpoint is ever produced

---

## Stage 3 result

The team-fairness rules were correct but they lived inside `markets.py`, tangled with the market
definitions. Two costs followed: the rules could only be read by reading market-readiness code,
and any other caller wanting the same answer would have had to copy them — and two copies of a
fairness rule drift. A drifted fairness rule is worse than a missing one, because it still
looks fair.

`eligibility.py` now owns the three rules and `markets.py` asks it rather than deciding.

| Rule | What it prevents |
|---|---|
| paired features are both-or-neither | comparing a measured attack against an unmeasured defence — half a calculation wearing a comparison's clothes |
| missing is not zero | "0 corners" and "no corners data" becoming the same number, one of which is a claim about a match |
| three matches are not fifteen | a thin sample carrying the same weight as a season |

### The asymmetry rule, asserted in both directions

If one side lacks a feature it is refused for **both**. `tests/test_eligibility.py` asserts the
mirrored case explicitly, because the mirrored case is the one that gets forgotten — the
fairness failure mode is a better-documented team quietly gaining an advantage from being
better documented, and it survives review precisely because one direction looks fine.

Verified end to end with one team's shot data suppressed at the provider:

| Side | Shots per game | Result |
|---|---|---|
| home | 13.0 | measured |
| away | `None` | no data |

| Market | Verdict |
|---|---|
| Match result (1X2) | ✅ ready, with shots noted as absent |
| Total shots | ⛔ `shots (not published for the away team)` |
| Shots on target | ⛔ `shots_on_target (not published for the away team)` |
| Corners | ⛔ `corners (not published for the away team)` |

The away side's missing data did not remove the home side's — it removed the comparison, which
is the honest outcome, and 1X2 still proceeded.

### Two bugs found while extracting it

1. **The refusal message could be read backwards.** It said `shots (away only)`, which parses
   equally as "only the away side has it" and "only the away side is missing it" — opposite
   meanings. A fairness message that can be misread is not a fairness message, so it now says
   `shots (not published for the away team)`. This was caught by writing the assertion, not by
   reading the code.

2. **`sample_size()` ignored availability.** A block marked `available: False` but still
   carrying its old counts reported a sample it did not have — the presence-versus-usability
   mistake again, one layer down. Fixed, and asserted.

### One implementation, enforced

`markets._has` and `markets._baseline_usable` are now delegates, not copies. A test asserts the
two layers agree on every paired feature across three fixtures; if either grows its own copy,
that test fails.

### Gate S3 — met

* removing one team's feature removes it for both — ✅ asserted symmetrically
* a better-documented team never receives an advantage — ✅ the rich-versus-poor case is
  refused and stays refused when mirrored
* 3 matches are never treated as equivalent to 15 — ✅ a feature's own sample count governs,
  and the smaller side governs

---

## Stage 6 result

The directive's rule is short and easy to agree with:

> Separate outcome probability from data quality, model uncertainty, disagreement and
> readiness; never call a 75% probability "75% confidence".

The engine was breaking it in its own output schema. A field named `confidence` was populated
by `confidence_label(completeness_pct, min_matches)` — a description of how much *input data*
was present, wearing the name of a statement about the *outcome*. The value was never wrong.
The name was, and the name is what a reader takes away. The interface compounded it with a
heading reading **"Confidence"** over a data-completeness figure.

### Five names, five claims

`calibration.py` reports them separately and `predictor.predict()` now returns them as an
`outlook` object. It deliberately contains no key called `confidence`:

| Reported | Answers |
|---|---|
| `probability` | what the model thinks will happen |
| `data_quality` | how much of the ideal input set was present, and how much is verified |
| `model_uncertainty` | how undecided the model is about *this* match |
| `disagreement` | how far the independent models are from each other |
| `readiness` | which markets the evidence supports |
| `calibration` | whether a stated probability can be read as a frequency |

The old `confidence` key survives as a documented alias for one release so an external reader
does not break, but nothing in this codebase reads it and it is not shown anywhere.

### Two measurements that changed the design

**Temperature scaling was fitted and rejected.** Best fit on the training half was T = 0.9;
applied to held-out matches it made log loss **worse** (1.0569 → 1.0606). A draw-shift
correction moved the held-out score by 0.0000. Neither is applied. A prettier reliability
diagram bought by making the held-out score worse is a regression dressed as a fix.

**Entropy is not fit to label uncertainty.** The first implementation banded uncertainty by
entropy, which labelled a 62% favourite "close" — because every realistic 1X2 distribution
sits between 0.92 bits (an 80% favourite) and 1.585 bits (three equal outcomes). A measure
that cannot separate its cases is not a useful label, however respectable it sounds. The level
now comes from the favourite's probability and the margin over the runner-up; entropy is still
reported, as a number, with no claim attached.

### A false alarm caught before it shipped

The first verdict logic flagged a bucket with **5 predictions** as a calibration failure. With
zero successes out of five, the standard error is exactly 0, so `gap > 2 × SE` reads as
certainty. A handful of matches had become a confident claim about the model.

Buckets now carry `enough_to_judge`, and a bucket below 30 predictions is excluded from the
verdict — which then says so explicitly: *"1 bucket(s) had too few predictions to judge
(70-80%)"*. Overall verdicts are refused below 100 scored matches.

### What the engine actually reports on a simulated league

| Bucket | n | Stated | Observed | Gap | Verdict |
|---|---|---|---|---|---|
| 30-40% | 164 | 38.1% | 29.9% | −8.2% | beyond noise |
| 40-50% | 361 | 44.1% | 40.4% | −3.6% | within noise |
| 50-60% | 163 | 54.3% | 46.0% | −8.3% | beyond noise |
| 60-70% | 39 | 63.1% | 46.2% | −17.0% | beyond noise |
| 70-80% | 3 | 75.4% | 33.3% | −42.0% | too few to judge |

Verdict: **OVER_CONFIDENT**. Correction gate: **not applied**. That is the honest position: a
real defect, measured, and a correction that did not survive testing, so the defect is
reported rather than papered over.

A separate measurement worth recording: draws are over-stated by about 1.7 points (0.2619
stated against 0.2448 observed). Small enough that correcting it did not improve log loss, so
it is documented in `calibration.spec()` rather than adjusted.

### Interface

The "Confidence" heading is gone, replaced by **"Data quality"** — which is what the number
under it always measured. Four new headline metrics sit side by side (model ambiguity, model
agreement, markets available, calibration) with an expander explaining why they are kept
apart. The CSV export column was renamed too, since a misnamed column outlives the screen it
came from.

### Gate S6 — met

* probabilities, data quality, uncertainty and disagreement are reported separately and never
  conflated — ✅ asserted at the output-shape level, including that no key is called
  `confidence`
* a probability is never presented as confidence — ✅ the word is gone from the output schema
  and the interface
* a correction is applied only where held-out testing shows it helps — ✅ and the current
  verdict is *nothing applied*, which the code obeys

---

## Stage 7 result

Audit found something worse than a defect: **no prediction was ever stored.** Every prediction
was computed on demand and thrown away. Nothing could answer *what did you say, and when?* —
which is the question every later stage depends on:

* S8's champion/challenger comparison cannot distinguish "the model improved" from "the model
  changed" if there is no record of what the old model said
* a user cannot prove they saw 62% last Tuesday
* the calibration work from S6 measures the *current* model, not the model that made any
  particular past prediction

### Determinism was already there; it had never been checked

Before building anything, the engine was run twice on identical inputs. Every field was
identical except `generated_at` — a timestamp, not a number. So "identical inputs produce
identical numbers" was true but unverified, and now it is a test.

### The fingerprint identifies the question, not the answer

A snapshot's identity is a SHA-256 over the inputs and the model versions. It deliberately
excludes `generated_at` and any cosmetic field, because a timestamp is not a number and
including it would make every re-run look like a new prediction. It deliberately includes
**every version string** that can change output:

| Included | Why |
|---|---|
| feature values, full precision | the actual inputs |
| window | a different window is a different question |
| `predictor`, `models`, `calibration` versions | a model change with no version bump is invisible otherwise |
| snapshot format | distinguishes "predates a field" from "corrupt" |

It excludes the output. If two identical questions ever disagree, that is a determinism bug
worth failing on — not a history worth accumulating.

### Immutability is enforced by the database, not by politeness

Application code is the wrong layer for "history must not change": the guarantee has to survive
a future caller, a migration script, or a well-meaning cleanup. Two SQLite triggers abort any
`UPDATE` or `DELETE` on the table:

```
UPDATE prediction_snapshots ... -> IntegrityError: snapshots are immutable
DELETE FROM prediction_snapshots ... -> IntegrityError: snapshots are immutable
```

The test bypasses the module entirely and issues raw SQL, because a guarantee that only holds
if everyone calls the nice function is a convention, not a guarantee.

### Measured behaviour

| Action | Result |
|---|---|
| first store | `created`, one row |
| identical store again | `existing`, still one row, original `created_at` preserved |
| different window | `created`, second row — a different question |
| unavailable prediction | `refused`, nothing written |
| re-run with same inputs | `MATCH` — reproduced exactly |
| re-run with one number altered | `MISMATCH`, both values recorded, **not** corrected |
| raw `UPDATE` / `DELETE` | blocked by the database |

### Interface

A "Prediction record" panel states whether this prediction was recorded, shows the first 16
characters of the record identity, and — on a second run — confirms that the stored numbers
reproduced exactly. A mismatch is shown as a warning with both values, never as a correction.

### Gate S7 — met

* re-running a stored snapshot reproduces identical numbers — ✅ asserted field by field,
  including that only the timestamp may differ
* history is never overwritten — ✅ enforced by database triggers and tested through raw SQL
* snapshots support version comparison — ✅ `compare_versions()` selects by model version

---

## Stage 8 result

### The gap: nine markets issued, one market measured

The engine produced 1X2, double chance, over/under, BTTS, correct score, team goals, shots,
shots on target and corners. The backtest scored **only 1X2**. The other eight were shipped
on the strength of the same scoreline matrix, which is a reason to expect them to work and
not evidence that they do.

A market that is never scored is a market nobody can trust, and "nobody has complained" is
not evidence.

### What is now scored, and what honestly is not

| Market | Status | Why |
|---|---|---|
| 1X2 | ✅ scored | three-way pick from the matrix |
| Double chance | ✅ scored | three overlapping selections |
| Total goals | ✅ scored | six selections across 1.5/2.5/3.5 |
| Both teams to score | ✅ scored | binary |
| Team goals | ⛔ not issued | the engine computes no probability for it yet |
| Correct score | ⛔ not issued | the matrix has it, but no per-scoreline market is published |
| Shots, shots on target, corners | ⛔ needs a line | see below |

The shot and corner markets are deliberately **not** scored. Scoring them needs a threshold
("over 9.5 corners"), and the engine does not publish one. Inventing a default line would
score the model against a bet nobody was offered, and a number produced that way would look
like evidence while being an artefact of a choice made inside the scorer.

### Measured per-market performance (simulated league, 525 matches)

| Market | n | Accuracy | Mean stated | Brier | Gap |
|---|---|---|---|---|---|
| 1X2 | 525 | 40.8% | 45.3% | 0.2416 | **−4.5%** |
| Double chance | 525 | 72.8% | 75.2% | 0.1988 | −2.4% |
| Total goals | 525 | 73.7% | 78.8% | 0.1983 | **−5.1%** |
| Both teams to score | 525 | 54.5% | 55.7% | 0.2508 | −1.2% |

All four are over-stated, and total goals is the worst offender at 5.1 points. This is
consistent with the Stage 6 calibration finding rather than a new problem — the same
over-confidence showing up in each market the matrix generates. Accuracy alone is reported
next to Brier on purpose: double chance's three overlapping selections sum to 2, so "right
72.8% of the time" says very little without knowing what probability was claimed.

### Champion/challenger, and why accuracy is the wrong yardstick

Accuracy cannot tell a well-calibrated model from one that always says 51%. Promotion is
decided on **log loss** — the probability given to what actually happened — with the same
two-standard-error bar used by the ensemble and calibration gates, so there is one number to
explain rather than three.

Measured behaviour:

| Comparison | Result |
|---|---|
| identical models | `KEEP_CHAMPION`, improvement 0.0000 |
| genuinely worse challenger | `KEEP_CHAMPION`, improvement −0.0174 vs SE 0.0231 |
| only 40 matches | `UNDECIDABLE` — "a promotion decision needs 100" |
| genuinely better challenger | `PROMOTE`, improvement > 2 × SE |

### Promotion is gated, and rollback actually works

`promote()` refuses to write anything unless the comparison recommends it, so a caller
cannot promote "because it looks better". The refusal was tested in both forms — worse
challenger and undecidable comparison — and in both cases the history stayed empty.

Rollback is the part that is usually skipped, so it is tested as a full cycle: promote,
rollback, confirm the previous champion is restored, confirm the **promotion is still in the
log**. A rollback that erased its own history would be indistinguishable from a promotion
that never happened, which is precisely the audit failure this stage exists to prevent.

The log is append-only JSONL, one record per line, and is gitignored — it records which model
was serving when, which differs per deployment and must never be merged between them.

### Gate S8 — met, with one honest limitation

* no future-data leakage in the walk-forward evaluation — ✅ the existing cutoff discipline
  is unchanged; every market is scored on the same walk-forward predictions
* per-market scoring — ✅ four markets scored, five explicitly reported as not scorable
* champion/challenger with rollback — ✅ gated on a paired significance test, rollback
  tested as a cycle

The limitation: the shot and corner markets still cannot be scored, and the reason is larger
than a missing threshold — the engine has **no model for them at all**. `markets.py` assesses
their readiness but never computes a probability. This was established during Stage 9, which
corrected an assumption made here: there is no line to define, because there is no number to
put a line on. Building those models is future work; Stage 9 makes the interface say so
instead of implying the markets exist.

---

## Stage 9 result

### The defect this stage found

Building the UI panels revealed that the interface had been **promising coverage the engine
does not provide**. With every statistic present, the market coverage panel reported nine
markets ready and the summary metric read `8/9`, `9/9` depending on corners — while only four
markets had a probability anywhere in the prediction.

The measurement, on a real fixture from the test store:

| | Before | After |
|---|---|---|
| `markets_ready` (evidence) | 8 markets | 8 markets (unchanged - the evidence *is* there) |
| `markets_issued` (published) | *did not exist* | **4 markets** |
| Summary metric | `8/9` | **`4/9`** |
| Coverage panel | "✅ ready" for five markets with no number | "no model yet" |

The five affected markets are correct score, team goals, total shots, shots on target and
corners. Their *evidence* is sufficient; their *model* does not exist. Those are different
facts and the interface was reporting only the first as if it were the second.

### The fix: name the difference instead of blurring it

`markets.ISSUED` now lists the markets the engine actually publishes a probability for, and
`assess_market()` annotates every market with `issued`. Three consequences:

* **`markets_issued`** is carried in the prediction payload. Any "N of M available" claim is
  now built from it.
* **The coverage panel has two columns.** "Evidence" (is the data there?) and "Probability"
  (is there a number?). A market can be `✅ ready` under the first and `no model yet` under
  the second, and the reason text says so explicitly.
* **The denominator is the whole registry.** Counting published markets against *issued*
  markets would print `4/4`, which looks like complete coverage. It prints `4/9`.

`match_state` also changed meaning: it now requires at least one **issued** market, so a
fixture whose only supportable markets are unmodelled ones reports NOT_READY. A state that
said "ready" with nothing to show would be the same lie in a different place.

### The per-market scoreboard, now visible

Stage 8 computed `by_market` and nothing displayed it. The Backtest tab now renders it:

| Market | Matches | Pick correct | Average stated | Gap | Brier |
|---|---|---|---|---|---|
| Match result (1X2) | 530 | 43.6% | 45.3% | −1.7% | 0.2491 |
| Double chance | 530 | 72.5% | 74.8% | −2.3% | 0.2020 |
| Over/Under goals | 530 | 79.8% | 80.3% | −0.5% | 0.1601 |
| Both teams to score | 530 | 58.3% | 56.7% | +1.6% | 0.2440 |

Unscored markets appear in their own expander with the reason, rather than being absent from
a table the user would read as complete.

### Gate S9 — met

* readiness displayed per market, distinguishing evidence from publication — ✅
* per-market performance displayed — ✅
* evidence panels present: provenance, model comparison, calibration, prediction record — ✅

The remaining gap is not a UI problem: shots, shots-on-target and corners still have no
model. Displaying them honestly is what this stage can do; building them is future work, and
a panel that hid the difference would have made that work look already done.
