"""
Smoke test - actually runs the Streamlit app and drives its tabs.
===============================================================

`tests/test_deploy.py` proves the imports line up; this proves the app *runs*. Streamlit's
AppTest executes app.py the way the server does, so a broken widget, a bad format string or
an exception inside a tab fails the build instead of the deployment.

The sandbox has no outbound network, so every check here is written to hold BOTH ways:
with a provider key and without one. The app must degrade honestly - a stated reason on
screen - rather than crash or invent a fixture.

Run:  python tests/test_app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def run_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()


def button(at, label):
    return [b for b in at.button if b.label == label]


def frame_text(at) -> str:
    """Every cell of every rendered dataframe, untruncated.

    `str(df.value)` elides wide frames with "...", so a check against it can pass while the
    column it is looking for is missing. Reading the cells directly avoids that.
    """
    parts = []
    for df in at.dataframe:
        val = df.value
        try:
            for col in list(val.columns):
                parts.extend(str(v) for v in val[col].tolist())
        except Exception:                      # not a frame we can iterate - fall back
            parts.append(str(val))
    return " ".join(parts)


def _render_refusal(at=None, result=None, date=None):
    """Drive the REAL render_prediction over a refused payload inside the app's runtime.

    Rendering only the refusal path keeps the check about the sentences, not about
    rebuilding a fixture. The function under test is the same one the app calls.
    """
    import datetime as _dt
    import app as _app

    script = str(ROOT / "tests" / "_refusal_page.py")
    Path(script).write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import app, json, os\n"
        f"result = json.loads(os.environ['REFUSAL_RESULT'])\n"
        # render_prediction takes the PIPELINE payload, which nests the predictor output.
        "app.render_prediction({'prediction': result}, {'home_team': 'Home FC', 'away_team': 'Away FC'})\n",
        encoding="utf-8")
    import json
    import os
    os.environ["REFUSAL_RESULT"] = json.dumps(result, default=str)
    try:
        return AppTest.from_file(script, default_timeout=120).run()
    finally:
        Path(script).unlink(missing_ok=True)


def seed_store():
    """Put a complete, predictable match into the store so the render path has real data.

    Kept deliberately small: one upcoming fixture, five finished matches per side, and a
    league sample big enough for a baseline. Enough for the engine to answer, no more.
    """
    import canonical

    def row(fid, h, a, hn, an, kick, status, hg=None, ag=None):
        return {"provider": "api-football", "provider_fixture_id": str(fid), "league_id": 140,
                "league_name": "Test League", "season": 2026, "home_team_id": h,
                "away_team_id": a, "home_team": hn, "away_team": an, "kickoff_utc": kick,
                "status": status, "status_short": "FT" if status == "finished" else "NS",
                "home_goals": hg, "away_goals": ag}

    data = []
    for i in range(6):
        data.append(row(8100 + i, 541, 7000 + i, "Home FC", f"H{i}",
                        f"2026-10-{i * 3 + 1:02d}T19:00:00+00:00", "finished",
                        2 if i % 2 else 1, i % 2))
    for i in range(6):
        data.append(row(8200 + i, 7100 + i, 536, f"A{i}", "Away FC",
                        f"2026-10-{i * 3 + 2:02d}T19:00:00+00:00", "finished",
                        i % 2, 1 if i % 3 else 2))
    for i in range(22):
        data.append(row(8300 + i, 7300 + i, 7400 + i, f"L{i}", f"M{i}",
                        f"2026-09-{i + 1:02d}T18:00:00+00:00", "finished", 1 + i % 3, i % 2))
    data.append(row(8500, 541, 536, "Home FC", "Away FC",
                    "2026-12-19T20:00:00+00:00", "scheduled"))
    canonical.store_fixtures(data)
    for fid in list(range(8100, 8106)) + list(range(8200, 8206)):
        canonical.store_statistics(fid, {
            "home": {"shots_total": 12, "shots_on_target": 5, "possession": 54},
            "away": {"shots_total": 9, "shots_on_target": 3, "possession": 46}})
    return "2026-12-19"


def main() -> int:
    print("=== the app renders ===")
    at = run_app()
    check(not list(at.exception),
          "app loads without exceptions"
          if not list(at.exception)
          else f"app raised: {[str(e.value)[:160] for e in list(at.exception)]}")
    check(len(at.tabs) == 5, f"five tabs present (found {len(at.tabs)})")
    # The data-mode toggle was removed deliberately; a regression would bring it back.
    check(len(at.sidebar.radio) == 0, "no data-mode toggle in the sidebar")
    check(len(at.tabs) == 5 and len(at.dataframe) >= 0, "tab set matches the v6 layout")
    check(len(at.sidebar.button) >= 1, "sidebar offers a connection test")

    print("\n=== the sidebar is honest about missing configuration ===")
    # No key in CI, so the app must SAY so rather than pretend it has data.
    sidebar_errors = [e.value for e in at.sidebar.error] + [e.value for e in at.error]
    check(any("API-Football" in e for e in sidebar_errors),
          "missing provider key is reported on screen")

    print("\n=== every tab reacts without exploding ===")
    for label in ("Build card", "Run backtest", "Test the connection"):
        at2 = run_app()
        found = button(at2, label)
        check(bool(found), f"'{label}' control exists")
        if found:
            found[0].click().run()
            check(not list(at2.exception),
                  f"'{label}' runs without exceptions"
                  if not list(at2.exception)
                  else f"'{label}' raised: {[str(e.value)[:160] for e in list(at2.exception)]}")
            # With no provider configured the app must explain, not fabricate.
            messages = ([e.value for e in at2.error] + [w.value for w in at2.warning]
                        + [i.value for i in at2.info])
            check(any("provider" in m.lower() or "quota" in m.lower() or "no key" in m.lower()
                      or "nothing" in m.lower() or "run a backtest" in m.lower()
                      for m in messages),
                  f"'{label}' gives a stated reason when there is no data")

    print("\n=== a real fixture renders end to end ===")
    fixture_day = seed_store()
    at3 = run_app()
    at3.radio(key="mode").set_value("Fixture ID").run()
    at3.text_input(key="fid_input").set_value("8500")
    load = button(at3, "Load fixture")
    check(bool(load), "fixture can be loaded by id")
    if load:
        load[0].click().run()
        headings = [s.value for s in at3.subheader]
        check(any("Home FC vs Away FC" == h for h in headings),
              f"fixture header renders from provider data ({headings[:3]})")
        run = button(at3, "Run prediction")
        check(bool(run), "prediction control appears once a fixture is loaded")
        if run:
            run[0].click().run()
            check(not list(at3.exception),
                  "prediction runs without exceptions"
                  if not list(at3.exception)
                  else f"raised: {[str(e.value)[:200] for e in list(at3.exception)]}")

            metrics = {m.label: m.value for m in at3.metric}
            for label in ("Home win", "Draw", "Away win", "Inputs present"):
                check(label in metrics, f"'{label}' is displayed ({metrics.get(label)})")

            # A probability must be a percentage, not a raw 0-1 float leaking to the UI.
            if "Home win" in metrics:
                check(metrics["Home win"].endswith("%"), "probabilities render as percentages")

            # Every market the spec requires must be on screen.
            market_text = " ".join(str(df.value) for df in at3.dataframe)
            for market in ("over 1.5", "over 2.5", "over 3.5", "Both teams to score"):
                check(market in market_text, f"'{market}' market is shown")
            # Scorelines too.
            check(any("Scoreline" in str(df.value) for df in at3.dataframe),
                  "scoreline table is shown")

            # The model comparison panel: independent methods must be visible, not hidden
            # behind the single number the app reports.
            model_frames = [df.value for df in at3.dataframe
                            if "Model" in str(getattr(df.value, "columns", []))]
            check(bool(model_frames), "model comparison table is shown")
            if model_frames:
                shown = " ".join(str(v) for v in model_frames[0].values.flatten())
                for family in ("Poisson", "Dixon-Coles"):
                    check(family in shown, f"'{family}' appears in the comparison")
            # The provenance panel: a user must be able to see which inputs are published
            # and which are estimated.
            # Selected by the "Input" column: the market-coverage table also has a "Status"
            # column, so matching on that alone silently tests the wrong table.
            evidence_frames = [df.value for df in at3.dataframe
                               if "Input" in str(getattr(df.value, "columns", []))]
            check(bool(evidence_frames), "input provenance table is shown")
            if evidence_frames:
                ev_text = " ".join(str(v) for v in evidence_frames[0].values.flatten())
                check("Published" in ev_text or "Calculated" in ev_text,
                      "provenance table distinguishes published from estimated inputs")
                check("Estimated" in ev_text,
                      "estimated inputs are labelled as such, not merged with verified ones")

            markdown_all = " ".join(str(m.value) for m in at3.markdown)

            # Probability and data quality must be separate on screen, with separate words.
            # The old design headed this block "Confidence", which let a statement about the
            # inputs read as a statement about the outcome.
            check("Data quality" in markdown_all,
                  "the input-quality block is headed by what it measures")
            check("Confidence" not in markdown_all,
                  "nothing on screen calls input completeness 'confidence'")
            metric_labels = [m.label for m in at3.metric]
            check("Model ambiguity" in metric_labels,
                  f"model ambiguity is shown separately ({metric_labels})")
            check("Models agree" in metric_labels,
                  "model agreement is shown separately")
            check("Calibration" in metric_labels,
                  "calibration is shown separately")

            # Every prediction is recorded, and the record says so.
            record_text = " ".join(str(m.value) for m in at3.markdown)
            check("Recorded" in record_text or "Already recorded" in record_text,
                  "the prediction record is visible on screen")
            check("Markets published" in metric_labels,
                  "market readiness is shown separately")
            # The panel must not claim a market is available when no model produces it.
            # "Evidence" and "Probability" are two different columns for exactly this reason.
            check("Probability" in markdown_all or "no model yet" in markdown_all,
                  "readiness distinguishes evidence from a published number")
            # No instruction or specification text in the UI.
            check("Phase" not in markdown_all and "directive" not in markdown_all.lower(),
                  "no spec text leaks into the interface")

    print("\n=== a REFUSED fixture still explains which of the four states applies ===")
    # The refusal is the common case, and "no prediction" is true but useless. Stage 7's four
    # states exist so a refused fixture can say whether to come back later (INSUFFICIENT_DATA)
    # or to stop waiting (UNAVAILABLE). Before this check the table carrying them was drawn
    # only for fixtures that HAD a prediction - so the vocabulary never reached a user at the
    # moment it mattered.
    import pipeline
    import predictor
    import markets as _mk

    def _blk(n=2):
        return {"available": n > 0, "n": n,
                "goals_for_per_game": 1.3 if n else None,
                "goals_against_per_game": 1.1 if n else None,
                "shots_per_game": None, "shots_on_target_per_game": None,
                "corners_per_game": None}

    thin = {"home": _blk(2), "away": _blk(2),
            "league_baseline": {"available": True, "matches": 40, "home_goals_avg": 1.5,
                                "away_goals_avg": 1.2, "total_goals_avg": 2.7}}
    refused = predictor.predict(thin, window=5)
    check(refused["available"] is False, "two matches of form is refused")
    check(refused["match_state"] == _mk.INSUFFICIENT_DATA,
          f"and the refusal says the gap is temporal ({refused['match_state']})")

    at5 = run_app()
    import datetime as _dt
    at5.date_input(key="day_date").set_value(_dt.date(2026, 12, 19)).run()
    at5 = _render_refusal(at5, refused)
    text5 = " ".join(str(m.value) for m in at5.markdown)
    text5 += " " + " ".join(str(w.value) for w in at5.warning)
    check("INSUFFICIENT_DATA" in text5,
          f"the refusing screen names the state ({text5[:200]})")
    check("More matches will fix this" in text5,
          "and says what the user should do about it")
    # The per-market table lands in a dataframe, not in markdown - so it has to be read
    # where it actually goes. A check on the markdown alone passed while the table was absent.
    frames5 = frame_text(at5)
    check("not enough data yet" in frames5,
          f"the per-market table renders the same state ({frames5[:180]})")
    check("unavailable" in frames5,
          "and distinguishes it from the markets that are permanently absent")
    check("will not change it" not in text5,
          "it does NOT tell the user to stop waiting - more history does help here")

    hopeless = predictor.predict({"home": _blk(0), "away": _blk(0),
                                 "league_baseline": {}}, window=5)
    check(hopeless["match_state"] == _mk.UNAVAILABLE,
          f"with nothing published the state is UNAVAILABLE ({hopeless['match_state']})")
    at6 = _render_refusal(run_app(), hopeless, date=_dt.date(2026, 12, 19))
    text6 = " ".join(str(m.value) for m in at6.markdown)
    text6 += " " + " ".join(str(w.value) for w in at6.warning)
    check("UNAVAILABLE" in text6, "the hopeless case names its state")
    check("waiting will not change it" in text6,
          "and says so plainly, which is the sentence the old vocabulary could not produce")
    frames6 = frame_text(at6)
    check("unavailable" in frames6,
          "and every market is shown as unavailable rather than as pending")

    print("\n=== the day card works from stored data when the provider is down ===")
    at4 = run_app()
    import datetime
    at4.date_input(key="day_date").set_value(datetime.date(2026, 12, 19)).run()
    build = button(at4, "Build card")
    if build:
        build[0].click().run()
        check(not list(at4.exception),
              "day card runs without exceptions"
              if not list(at4.exception)
              else f"raised: {[str(e.value)[:200] for e in list(at4.exception)]}")
        card_metrics = [m.label for m in at4.metric]
        check("Home win" in card_metrics,
              "stored fixtures still produce a card when the provider is unreachable")
        warnings = " ".join(w.value for w in at4.warning)
        check("Could not refresh" in warnings or "Working from" in warnings,
              "stale data is labelled rather than presented as fresh")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL APP CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
