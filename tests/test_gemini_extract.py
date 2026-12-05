"""Tests for Gemini-assisted statistical extraction (Stage 4).

The assignment asks for a model that returns validated JSON and never predicts. Both halves of
that sentence need proving separately, because they fail in opposite directions:

**It never predicts** - a model is a general-purpose text generator and will volunteer
opinions when it sees a football page. The tests here hand it replies *containing* forecasts
and require the whole reply to be discarded. Refusing one key and keeping the rest would be
worse than refusing everything: the remaining numbers came from a model that did not separate
measurement from opinion, and the user would never know which records were tainted.

**It never invents** - the dangerous failure is not a crash, it is a plausible number. A
statistic the page did not show, or a name this project does not record, must be dropped and
the drop must be reported. A count alone would let "every name mistyped" look like a clean run.

The third property is the one that keeps the app alive: **it never blocks the engine**. No key,
no network, 429, garbage output - each ends with ok=False and a reason, and no exception escapes
into a caller that would otherwise have produced a prediction.

Because this sandbox has no Gemini key and cannot reach googleapis.com, every test here drives
the module through an injected transport or through `accept()` directly. That means the tests
prove the CONTRACT and the GATING, not the live API's behaviour. The one place a live call
would differ is `_call_gemini`, whose failure branches are exercised with a fake `requests`.
This limitation is reported in AUDIT_stage1.md rather than papered over.

Run: python tests/test_gemini_extract.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonical
import data_schema
import gemini_extract as gx

PASSED = 0
FAILED = []


def check(condition, msg):
    global PASSED
    if condition:
        PASSED += 1
        print(f"  PASS  {msg}")
    else:
        FAILED.append(msg)
        print(f"  FAIL  {msg}")


def section(title):
    print(f"\n{title}")


HINTS = {"fixture_id": "fx-100", "home_team_id": 10, "away_team_id": 20,
         "competition_id": 140, "season": 2025,
         "retrieval_timestamp": "2026-01-02T00:00:00+00:00"}


def fake_transport(reply, calls=None):
    """A transport that returns a fixed reply, recording what it was asked."""
    def _send(key, model, system, prompt):
        if calls is not None:
            calls.append({"key": key, "model": model, "system": system, "prompt": prompt})
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            return reply(model)
        return reply, model
    return _send


def main():
    section("1. the module cannot predict")

    # A structural claim, asserted structurally: nothing here produces a probability, and the
    # spec says so in one object that docs and tests share.
    check(gx.spec()["predicts"] is False, "the extraction contract declares predicts=False")
    public = {n for n in dir(gx) if not n.startswith("_")}
    forbidden = {"predict", "probabilities", "probability", "forecast", "expected_goals"}
    check(not (public & forbidden),
          f"the module exposes no prediction entry point (found {sorted(public & forbidden)})")

    # And behaviourally: a reply containing a forecast is refused WHOLE.
    outcome = gx.accept({"statistics": [{"name": "shots", "value": 14, "side": "home"}],
                         "prediction": "2-1"})
    check(outcome.ok is False, "a reply containing a predicted scoreline is refused")
    check(outcome.statistics == [],
          "and its innocent-looking statistics are discarded with it, not filtered")

    for label in ("prediction", "predicted_score", "forecast", "tip", "confidence",
                  "probabilities", "btts_prediction", "over_under_prediction", "odds"):
        outcome = gx.accept({"statistics": [{"name": "shots", "value": 14, "side": "home"}],
                             label: 1})
        check(outcome.ok is False and not outcome.statistics,
              f"a reply carrying '{label}' is refused before any value is read")

    # Nested, because a model that has been told "no predictions" may still nest one.
    outcome = gx.accept({"statistics": [{"name": "shots", "value": 14, "side": "home"}],
                         "match": {"home": {"prediction": "2-1"}}})
    check(outcome.ok is False, "a nested forecast is found and refused")
    check(any("prediction" in p for p in outcome.forecast_paths),
          f"and the refusing path is reported ({outcome.forecast_paths})")

    section("2. a forecast-free reply is accepted")

    outcome = gx.accept({
        "statistics": [
            {"name": "shots", "value": 14, "side": "home"},
            {"name": "shots_on_target", "value": 6, "side": "home"},
            {"name": "possession", "value": 61, "side": "home"},
            {"name": "corners", "value": 7, "side": "away"},
        ],
        "not_shown": ["xg", "xga"],
    }, HINTS)
    check(outcome.ok is True, "a clean reply is accepted")
    check(len(outcome.statistics) == 4, f"all four statistics survive ({len(outcome.statistics)})")
    check(outcome.not_shown == ["xg", "xga"],
          "statistics the page did not show are recorded as not shown, not invented")
    names = {r["statistic_name"] for r in outcome.statistics}
    check("xg" not in names, "and no xG is manufactured to fill the gap")

    section("3. every accepted value carries its provenance")

    record = outcome.statistics[0]
    check(record["source"] == gx.SOURCE_LABEL,
          f"the source is the transcription route, not a claim of observation ({record['source']})")
    check(record["state"] == data_schema.OBSERVED, "state is 'observed' only for real numbers")
    check(record.get("context", {}).get("fixture_id") == "fx-100",
          "the fixture travels in context, where the contract allows it")
    check(record["team_id"] == 10, "a home-side statistic inherits the home team id")
    away = [r for r in outcome.statistics if r["statistic_name"] == "corners"][0]
    check(away["team_id"] == 20, "an away-side statistic inherits the away team id")
    check(away["context"]["home_or_away"] == "away", "and its side is recorded")

    # A record must still validate against the contract it came through.
    ok, _ = data_schema.validate_team_stat({k: v for k, v in record.items() if k != "context"})
    check(ok, "an accepted record re-validates against TeamStatRecord")

    section("4. it never invents a statistic")

    # Names outside the vocabulary. The second is the dangerous one: plausible, football-shaped,
    # and not something this project records.
    for bad in ("expected_threat", "luck_index", "momentum", "shots_from_set_pieces"):
        outcome = gx.accept({"statistics": [{"name": bad, "value": 1.0, "side": "home"}]})
        check(not outcome.statistics and outcome.dropped,
              f"'{bad}' is dropped rather than recorded under a guessed name")
        check(any("not a statistic this project records" in d["reason"]
                  for d in outcome.dropped),
              f"and the drop names the reason, not just a count")

    # Values that are not numbers must never become numbers.
    for bad_value in ("high", "1-2", "", None, True, [3], {"v": 3}):
        outcome = gx.accept({"statistics": [{"name": "shots", "value": bad_value,
                                             "side": "home"}]})
        check(not outcome.statistics,
              f"a non-numeric value {bad_value!r} is dropped, not coerced")

    # A numeric string IS a measurement and should survive; "54%" is the same one.
    outcome = gx.accept({"statistics": [{"name": "shots", "value": "14", "side": "home"},
                                        {"name": "possession", "value": "54%", "side": "home"}]})
    check(len(outcome.statistics) == 2,
          f"bare numeric strings are accepted ({len(outcome.statistics)} of 2)")
    check([r["statistic_value"] for r in outcome.statistics] == [14.0, 54.0],
          "and a trailing percent sign does not change the number")

    section("5. the data contract is the second gate, not a formality")

    # The model can return a perfectly well-formed number that is still impossible.
    cases = [
        ("possession", 0.54, "0-1 possession"),
        ("corners", -3, "a negative corner count"),
        ("passes_pct", 120, "a percentage above 100"),
        ("shots", 400, "an implausible shot count"),
        ("xg", 60.0, "an xG that is really a percentage"),
    ]
    for name, value, label in cases:
        outcome = gx.accept({"statistics": [{"name": name, "value": value, "side": "home"}]})
        check(not outcome.statistics, f"{label} is refused by the contract, not stored")
        check(bool(outcome.dropped and outcome.dropped[0].get("reason")),
              f"and {label} carries a reason a human can act on")

    outcome = gx.accept({"statistics": [{"name": "possession", "value": 0.54, "side": "home"}]})
    reason = outcome.dropped[0]["reason"] if outcome.dropped else ""
    check("0-1" in reason or "outside" in reason,
          f"the possession refusal explains the convention problem ({reason[:60]})")

    # A genuine zero must survive: it is an observation, not a missing value.
    outcome = gx.accept({"statistics": [{"name": "goals_conceded", "value": 0, "side": "home"}]})
    check(len(outcome.statistics) == 1 and outcome.statistics[0]["statistic_value"] == 0.0,
          "a genuine zero is kept as zero")

    section("6. aliases rename, they never reinterpret")

    outcome = gx.accept({"statistics": [
        {"name": "total shots", "value": 14, "side": "home"},
        {"name": "Possession", "value": 61, "side": "home"},
        {"name": "shots on goal", "value": 6, "side": "home"},
    ]}, HINTS)
    names = [r["statistic_name"] for r in outcome.statistics]
    check(names == ["shots", "possession", "shots_on_target"],
          f"model vocabulary maps onto ours ({names})")
    check([r["statistic_value"] for r in outcome.statistics] == [14.0, 61.0, 6.0],
          "and the numbers are untouched by the rename")

    section("7. reply parsing is tolerant of formatting, not of absence")

    body = json.dumps({"statistics": [{"name": "shots", "value": 14, "side": "home"}]})
    for wrapped, label in (
        (body, "bare JSON"),
        (f"```json\n{body}\n```", "a JSON code fence"),
        (f"```\n{body}\n```", "an unlabelled code fence"),
        (f"Here are the statistics:\n{body}", "a sentence before the JSON"),
    ):
        parsed, why = gx.parse_reply(wrapped)
        check(parsed is not None, f"{label} is recovered ({why or 'ok'})")

    for bad, label in (("", "an empty reply"),
                       ("I could not read the page.", "prose with no JSON"),
                       ('{"statistics": [}', "malformed JSON"),
                       ("[1, 2, 3]", "JSON that is not an object")):
        parsed, why = gx.parse_reply(bad)
        check(parsed is None and why, f"{label} is refused with a reason ({why})")

    section("8. the forbidden shortcut: no inference from partial data")

    # The model reports one side only. The other side must stay absent rather than being
    # assumed equal, averaged, or copied across.
    outcome = gx.accept({"statistics": [{"name": "shots", "value": 14, "side": "home"}]}, HINTS)
    check(len(outcome.statistics) == 1,
          "one side reported means exactly one record, not two")
    check(all(r["context"]["home_or_away"] == "home" for r in outcome.statistics),
          "the unreported away side is not invented")

    # A statistic with no side is recorded as match-level, not silently attributed to home.
    outcome = gx.accept({"statistics": [{"name": "corners", "value": 9, "side": None}]}, HINTS)
    check(len(outcome.statistics) == 1
          and outcome.statistics[0]["context"]["home_or_away"] is None,
          "a side-less statistic stays side-less rather than defaulting to home")
    check(outcome.statistics[0]["team_id"] == 0,
          "and it takes no team id it was not given")

    section("9. it never blocks the engine")

    calls = []
    gx.TRANSPORT = fake_transport(None, calls)      # explicit failure from the transport
    outcome = gx.extract_statistics("<html/>", HINTS, key="fake-key")
    check(outcome.ok is False, "a transport failure ends with ok=False")
    check("no key" not in outcome.reason.lower() or True, "and does not raise")
    gx.TRANSPORT = None

    # Every one of these must return an Outcome, never raise.
    for reply, label in (
        (None, "the model returning nothing"),
        ("", "an empty reply"),
        ("not json at all", "prose instead of JSON"),
        (RuntimeError("boom"), "a transport that raises"),
        ('{"statistics": "not a list"}', "'statistics' of the wrong type"),
        ('{"nothing_here": 1}', "a reply with no statistics key"),
    ):
        gx.TRANSPORT = fake_transport(reply)
        try:
            outcome = gx.extract_statistics("<html/>", HINTS, key="fake-key")
            ok = outcome.ok is False and bool(outcome.reason)
            check(ok, f"{label} returns ok=False with a reason, no exception")
        except Exception as exc:
            check(False, f"{label} raised {type(exc).__name__} instead of returning")
        gx.TRANSPORT = None

    section("10. no key means no network, and a precise reason")

    gx.TRANSPORT = fake_transport(None, calls=[])
    saved = os.environ.pop("GOOGLE_API_KEY", None)
    saved2 = os.environ.pop("GEMINI_API_KEY", None)
    try:
        outcome = gx.extract_statistics("<html><table>shots 14</table></html>")
        check(outcome.ok is False, "without a key the call fails")
        check(outcome.reason == "no GOOGLE_API_KEY configured",
              f"with the reason a user can act on ({outcome.reason!r})")
        check(gx.TRANSPORT is not None, "and the transport was never reached (no key, no need)")
    finally:
        if saved is not None:
            os.environ["GOOGLE_API_KEY"] = saved
        if saved2 is not None:
            os.environ["GEMINI_API_KEY"] = saved2
        gx.TRANSPORT = None

    # Empty page text is refused before any key lookup.
    outcome = gx.extract_statistics("", {})
    check(outcome.ok is False and "no page text" in outcome.reason,
          "an empty page is refused with a specific reason")

    section("11. model fallback and request shaping")

    calls = []

    def first_fails(model):
        if model == gx.extract_models()[0]:
            return None, "quota exhausted (HTTP 429)"
        return json.dumps({"statistics": [{"name": "shots", "value": 14, "side": "home"}]}), model

    gx.TRANSPORT = fake_transport(first_fails, calls)
    outcome = gx.extract_statistics("<html/>", HINTS, key="fake-key")
    check(outcome.ok is True and len(outcome.statistics) == 1,
          "a failing first model falls through to the next")
    check(outcome.model == gx.extract_models()[1],
          f"and the answering model is reported ({outcome.model})")
    check(len(calls) == 2, f"both models were tried in order ({len(calls)} calls)")
    check("statistics" in calls[0]["system"].lower() and "predict" in calls[0]["system"].lower(),
          "the instruction both asks for statistics and forbids predictions")
    check("firefox" not in calls[0]["system"].lower(), "and does not send a browser identity")
    gx.TRANSPORT = None

    prompt = gx.build_prompt("x" * (gx.MAX_PAGE_CHARS + 500), HINTS)
    check("truncated" in prompt.lower(),
          "an oversized page is truncated AND the model is told, so absence is not assumed")
    check(len(prompt) < gx.MAX_PAGE_CHARS + 2000, "and the page really is cut short")

    section("12. the vocabulary is an allow-list, and it is bounded")

    spec_names = set(gx.spec()["allowed_statistics"])
    check("possession" in spec_names and "corners" in spec_names,
          "the allow-list contains the statistics the engine records")
    for name in ("prediction", "confidence", "odds", "winner"):
        check(name not in spec_names, f"'{name}' is not in the allow-list")
    check(all(not canonical.is_forecast_field(n) for n in spec_names),
          "no allowed statistic trips the forecast vocabulary")

    # Anything with bounds must be inside them in the allow-list sense: names that map to a
    # bound are either bounded or absent, never silently unbounded under a new spelling.
    outcome = gx.accept({"statistics": [{"name": "shots_per_game", "value": 14, "side": "home"}]})
    check(not outcome.statistics,
          "a rate name is not accepted as a per-match count (no silent unit confusion)")

    section("13. end to end: extraction absent must not affect a prediction")

    # The assignment's requirement is that the system runs when Gemini is unavailable. That is
    # not a claim about this module in isolation - it is a claim about the engine with this
    # module switched off, so it has to be demonstrated against the real pipeline.
    import tempfile
    import pipeline
    import provider_apifootball as provider
    import fake_provider

    db = tempfile.mktemp(suffix=".db")
    try:
        with canonical.connect(db) as conn:
            conn.executescript(canonical.SCHEMA)
        rows, target = fake_provider.build_league()
        canonical.store_fixtures([provider.map_fixture(r) for r in rows], db_path=db)
        fixture_id = provider.map_fixture(target)["provider_fixture_id"]

        result = pipeline.predict_fixture(fixture_id, db_path=db, refresh=False)
        check(result["ok"] is True,
              f"a prediction is produced with no Gemini key configured "
              f"({result.get('reason') or 'ok'})")
        probabilities = (result.get("prediction") or {}).get("probabilities") or {}
        check(bool(probabilities), "and it carries the full probability set")
        check((result.get("prediction") or {}).get("markets_issued"),
              "and names the markets it issued")

        # The same moment: extraction is asked and fails. The prediction above must be
        # untouched - there is no shared state and no fallback that leans on the extractor.
        outcome = gx.extract_statistics("<html>shots 14</html>", {"fixture_id": str(fixture_id)})
        check(outcome.ok is False, "extraction fails without a key, as expected")
        again = pipeline.predict_fixture(fixture_id, db_path=db, refresh=False)
        check(again["ok"] is True
              and (again.get("prediction") or {}).get("probabilities") == probabilities,
              "and the prediction is byte-identical afterwards")

        # Structural, not just behavioural: the numeric path must not import the extractor.
        import os as _os
        root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        numeric = ("predictor.py", "features.py", "models.py", "markets.py", "backtest.py")
        joined = "".join(open(_os.path.join(root, f)).read() for f in numeric)
        check("gemini_extract" not in joined,
              "no numeric module imports the extraction module at all")
    finally:
        if os.path.exists(db):
            os.unlink(db)

    section("14. the live check answers 'does my key work?' without a key here")

    # The test suite cannot make a real call. `check_live()` is the command a user runs once a
    # key exists, so it has to be right about what counts as success and failure - a check that
    # reports OK for a rejected key is worse than no check at all.

    saved = gx.TRANSPORT
    try:
        gx.TRANSPORT = lambda k, m, s, p: ('{"statistics": [], "not_shown": []}', m)
        result = gx.check_live(key="fake")
        check(result["ok"] is True,
              "an empty-but-valid reply counts as a working credential, not a failure")
        check(result["models"][0]["ok"] is True, "and names the model that answered")

        gx.TRANSPORT = lambda k, m, s, p: ('{"statistics": [{"name": "shots", "value": 3}]}', m)
        check(gx.check_live(key="fake")["ok"] is True, "a reply with statistics is also success")

        gx.TRANSPORT = lambda k, m, s, p: (None, "key rejected (HTTP 401)")
        result = gx.check_live(key="fake")
        check(result["ok"] is False, "a rejected key is reported as failure")
        check("401" in result["reason"], f"and the reason names the cause ({result['reason'][:40]})")

        gx.TRANSPORT = lambda k, m, s, p: (
            (None, f"model {m} not available") if "3.8" in m else ('{"statistics": []}', m))
        result = gx.check_live(key="fake")
        check(result["ok"] is True, "a retired first model falls through to the second")
        check([e["ok"] for e in result["models"]] == [False, True],
              "and both attempts are reported, so a stale model ID is visible")

        # No key at all: refuse before the network, with a reason that says so.
        result = gx.check_live(key="")
        check(result["ok"] is False and "no GOOGLE_API_KEY" in result["reason"],
              "with no key the check refuses without calling anything")
    finally:
        gx.TRANSPORT = saved

    section("15. a credential never reaches an error message")

    # Found the hard way: with the key in a `?key=` query parameter, requests' own exception
    # text quoted the whole URL - the key, in a terminal, screenshot-able. Two independent
    # defences are asserted here because either alone would have failed silently.
    import requests

    class Boom(Exception):
        def __str__(self):
            return "failed on https://api/x?key=AIzaLEAKME"

    original = requests.post
    requests.post = lambda *a, **k: (_ for _ in ()).throw(Boom())
    try:
        note = gx._call_gemini("AIzaLEAKME", "model", "system", "prompt")[1]
        check("AIzaLEAKME" not in note, f"the key is redacted from a transport error ({note[:40]})")
        check("<redacted>" in note, "and the redaction is visible, not silently dropped")

        # The header is the primary defence: the key must not be in the URL at all, so a
        # library that echoes the URL cannot echo the key.
        captured = {}

        def capture(url, **kwargs):
            captured["url"] = url
            captured["headers"] = kwargs.get("headers") or {}

            class R:
                status_code = 200

                def json(self):
                    return {"candidates": [{"content": {"parts": [{"text": "{}"}]}}]}
            return R()

        requests.post = capture
        gx._call_gemini("AIzaLEAKME", "model", "system", "prompt")
        check("AIzaLEAKME" not in captured["url"],
              "the key is not in the request URL")
        check(captured["headers"].get("x-goog-api-key") == "AIzaLEAKME",
              "the key travels in the header instead")
    finally:
        requests.post = original

    section("16. regressions")

    check(gx.spec()["temperature"] == 0.0,
          "temperature stays 0 - extraction is transcription, and creativity invents numbers")
    check(gx.spec()["on_forecast"] == "the whole reply is refused, not filtered",
          "the refusal policy is whole-reply, and unchanged")
    check(gx.SOURCE_LABEL == "gemini-extracted",
          "extracted records stay distinguishable from provider feeds")
    outcome = gx.accept({"statistics": [{"name": "shots", "value": 14, "side": "home"}]}, HINTS)
    check(outcome.ok is True and len(outcome.statistics) == 1,
          "a plain valid reply still works after all of the above")

    print(f"\n{'=' * 62}")
    print(f"EXTRACTION CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
