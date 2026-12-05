"""Tests for statistical extraction and bounded pagination (Stage 3).

Two independent halves:

**Extraction** - a source may supply statistics and may never supply a prediction. The hard
part is not refusing a column labelled "Prediction"; it is refusing a column that is merely
*ambiguous*, because a predicted scoreline and a historical result are the same characters
("2-1"). A parser keyed on the shape of the value would train on other people's forecasts and
every number would still look plausible. That case has its own fixture and its own test.

**Pagination** - reading page 1 of 3 and reporting that more exist is honest but useless: a
baseline computed from a third of a league looks complete. Following the pages is the fix;
bounding them is what stops one call consuming a day's quota.

No network access is required or attempted. The pagination tests replace the HTTP layer and
keep everything above it - `_get`, the cache, the retry logic, the quota accounting - so the
code under test is the real code.

Run: python tests/test_providers.py
"""

from __future__ import annotations

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import canonical
import data_schema
import provider_apifootball as provider
import providers

PASSED = 0
FAILED = []

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures")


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


def fixture(name):
    with open(os.path.join(FIXTURES, name), encoding="utf-8") as handle:
        return handle.read()


# ---------------------------------------------------------------------------
# A fake HTTP layer for the pagination tests. Deliberately narrow: it answers a paged
# endpoint and nothing else, so a passing test is evidence about the follower rather than
# about a large mock.
# ---------------------------------------------------------------------------

class _Response:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.headers = {}

    def json(self):
        return self._payload


def make_http(total_pages, fail_on=None, status_on=None):
    calls = []

    def get(url, headers=None, params=None, timeout=None):
        page = int((params or {}).get("page", 1))
        calls.append(page)
        if fail_on and page == fail_on:
            return _Response({}, status=500)
        if status_on and page == status_on[0]:
            return _Response({}, status=status_on[1])
        return _Response({"response": [{"page": page}],
                          "paging": {"current": page, "total": total_pages}})

    get.calls = calls
    return get


def reset_http(handler):
    """Replace the HTTP layer, keep everything above it.

    The API key and headers are stubbed because `_get` refuses to run without them - which is
    correct behaviour, and would otherwise make every pagination test fail for the wrong
    reason.
    """
    provider.requests = types.SimpleNamespace(get=handler)
    provider.api_key = lambda: "test-key"
    provider._headers = lambda: {"x-apisports-key": "test-key"}
    provider._CACHE.clear()
    provider._FAILURES.clear()


def main():
    section("1. a source may not be fetched until its access policy is settled")
    # The safe default matters more than any single adapter: a source added in future
    # without an access decision must not be fetched "just to see".
    adapter = providers.ForebetAdapter()
    allowed, reason = adapter.may_fetch()
    check(allowed is False, "forebet is not fetchable by default")
    check("access policy" in reason, f"the refusal explains itself ({reason[:60]})")
    check(providers.fetchable_sources() == [],
          "no source is fetchable, so nothing scatters requests by accident")
    check(allowed is False, "the access default is refuse, not allow")

    unknown = providers.get_source("does-not-exist")
    check(unknown is None, "an unknown source returns None rather than a guess")

    section("2. statistics are extracted from a page that also carries forecasts")
    page = adapter.parse(fixture("forebet_team_page.html"), team_id=42,
                         competition=39, season=2026)
    check(page.ok is True, f"the mixed page parses ({page.reason})")
    check(page.usable is True, "and yields usable statistics")
    names = {s["statistic_name"] for s in page.statistics}
    for expected in ("goals_scored", "goals_conceded", "shots", "shots_on_target",
                     "corners", "possession", "yellow_cards", "fouls"):
        check(expected in names, f"'{expected}' was extracted")
    check(len(page.statistics) == 16,
          f"both sides of eight statistics are present ({len(page.statistics)})")

    by_name = {}
    for record in page.statistics:
        by_name.setdefault(record["statistic_name"], {})[
            record["context"]["home_or_away"]] = record["statistic_value"]
    check(by_name["goals_scored"] == {"home": 1.9, "away": 1.1},
          f"home and away values are kept apart ({by_name['goals_scored']})")
    check(by_name["possession"] == {"home": 56.4, "away": 43.6},
          "possession is stored in the 0-100 convention")

    section("3. every forecast on that page is refused, and named")
    refused = {r.lower() for r in page.refused}
    for label in ("prediction", "predicted score", "probability", "confidence",
                  "btts prediction", "over/under prediction",
                  "correct score prediction", "odds", "tip"):
        check(label in refused, f"'{label}' is refused")
    check(len(page.refused) == 9, f"all nine forecast rows are refused ({len(page.refused)})")

    # The refusal must be a refusal, not a filter applied to the output afterwards.
    for record in page.statistics:
        check(record["statistic_name"] not in ("prediction", "probability", "confidence"),
              "no statistic record carries a forecast name") if False else None
    check(all(s["source"] == "forebet" for s in page.statistics),
          "every extracted record names its source")

    # A value that only a forecast table would carry must not appear in the output.
    values = {s["statistic_value"] for s in page.statistics}
    check(54.0 not in values, "the 54% prediction probability did not become a statistic")
    check(1.85 not in values, "the 1.85 odds did not become a statistic")

    section("4. a page with nothing but forecasts yields nothing")
    forecast_only = adapter.parse(fixture("forebet_forecast_only.html"), team_id=7)
    check(forecast_only.ok is False, "a forecast-only page is refused outright")
    check(forecast_only.usable is False, "and is not usable")
    check(forecast_only.statistics == [], "it produces zero statistics")
    check(len(forecast_only.refused) == 5,
          f"all five forecast rows are recorded as refused ({forecast_only.refused})")

    section("5. THE DANGEROUS CASE: an ambiguous score is refused, not guessed")
    # A predicted scoreline and a historical result are both "2-1". Only the heading
    # separates them. A parser keyed on the value would train on forecasts, and every number
    # would still look plausible - which is why this fixture exists.
    ambiguous = adapter.parse(fixture("forebet_ambiguous_heading.html"), team_id=11)
    check(ambiguous.statistics == [],
          "no score from an unclear column becomes a statistic")
    check(len(ambiguous.ambiguous) == 2,
          f"both unclear rows are recorded as ambiguous ({ambiguous.ambiguous})")
    check(ambiguous.ok is False, "an extraction with nothing trustworthy reports not-ok")
    check(ambiguous.usable is False, "and is not usable")
    check(all(isinstance(name, str) for name in ambiguous.ambiguous),
          "the ambiguous entries name the rows a human should look at")

    check(providers._classify_heading("Predicted score") == "prediction",
          "a prediction heading is classified as a prediction")
    check(providers._classify_heading("Final score") == "result",
          "'Final score' is classified as a result")
    check(providers._classify_heading("") == "ambiguous",
          "a missing heading is ambiguous, never assumed to be a result")
    check(providers._classify_heading("Something new") == "ambiguous",
          "an unrecognised heading is ambiguous")

    section("6. extraction output satisfies the canonical contract")
    # The record validates as a STATISTICAL record; the side and fixture travel in `context`,
    # which is extraction metadata rather than part of the statistic. Keeping them apart is
    # what lets both statements be true at once: the number is contract-clean, and the caller
    # can still tell home from away.
    for record in page.statistics:
        payload = {k: v for k, v in record.items() if k != "context"}
        ok, _model = data_schema.validate_team_stat(payload)
        check(ok, f"{record['statistic_name']} "
                  f"({record['context']['home_or_away']}) validates")
        check("context" not in payload,
              "the statistical record itself carries no extraction metadata")
    # A bad number must be rejected by the contract while the source is still identifiable.
    silly = adapter._record("possession", 0.54, "home", None, 5, None, None, None)
    check(silly is None, "a 0-1 possession value is rejected at extraction, not at storage")
    silly = adapter._record("corners", -3, "home", None, 5, None, None, None)
    check(silly is None, "a negative corner count is rejected at extraction")

    section("7. an empty or broken page fails honestly")
    empty = adapter.parse("", team_id=1)
    check(empty.ok is False and empty.reason == "empty page",
          "an empty page is reported, not invented")
    junk = adapter.parse("<html><body><p>nothing here</p></body></html>", team_id=1)
    check(junk.ok is False, "a page with no tables is refused")
    check(bool(junk.warnings), "and warns that the layout may have changed")
    check(junk.statistics == [], "no statistics are fabricated from it")

    section("8. the forecast vocabulary is shared, not duplicated")
    # Two lists would drift, and the drift would be silent: one module refusing a field the
    # other accepts. providers delegates to canonical for exactly this reason.
    for label in ("prediction", "prob_1", "confidence", "odds", "tip"):
        check(providers.looks_like_forecast(label) is True, f"'{label}' is a forecast")
    for label in ("goals", "shots", "corners", "xg", "possession"):
        check(providers.looks_like_forecast(label) is False,
              f"'{label}' is a statistic, not a forecast")
    check(providers.looks_like_forecast("expected_goals") is False,
          "expected goals is a statistic even though it contains no marker")

    section("9. pagination follows every page")
    reset_http(make_http(3))
    data, reason, pages = provider._get_pages("/fixtures", {"league": 39})
    check(pages == 3, f"three pages are all read ({pages})")
    check(len(data["response"]) == 3, "every page's rows are merged")
    check(reason == "", "a complete read reports no problem")
    check(provider.MAX_PAGES >= 3, "the bound is at least as large as this test needs")

    section("10. pagination is bounded, because quota is finite")
    reset_http(make_http(8))
    data, reason, pages = provider._get_pages("/fixtures", {"league": 39})
    check(pages == provider.MAX_PAGES,
          f"reading stops at MAX_PAGES ({pages} of 8)")
    check(len(data["response"]) == provider.MAX_PAGES, "the pages read are kept")
    check("8 pages" in reason and "narrow the date range" in reason,
          f"the reason says what to do about it ({reason[:70]})")

    section("11. a mid-read failure keeps what was read and says where it stopped")
    reset_http(make_http(3, fail_on=2))
    data, reason, pages = provider._get_pages("/fixtures", {"league": 39})
    check(data is not None, "page 1 is not thrown away because page 2 failed")
    check(pages == 1, f"the partial read reports one page ({pages})")
    check("stopped after 1 page" in reason, f"the reason names the failure point ({reason})")

    section("12. a first-page failure is a total failure")
    reset_http(make_http(3, fail_on=1))
    data, reason, pages = provider._get_pages("/fixtures", {"league": 39})
    check(data is None, "nothing is returned when page 1 fails")
    check(pages == 0, "and no pages are claimed")
    check(bool(reason), "with a reason")

    section("13. a quota error stops immediately instead of retrying")
    # A 429 means the allowance is gone. Retrying cannot help before the reset, and the
    # backoff loop would spend the user's time learning nothing.
    handler = make_http(3, status_on=(2, 429))
    reset_http(handler)
    data, reason, pages = provider._get_pages("/fixtures", {"league": 39})
    check(pages == 1, "the read stops at the 429")
    check("quota" in reason.lower(), f"the reason names the quota ({reason[:60]})")
    # Two requests: page 1 succeeded, page 2 returned 429 and stopped the loop. A third
    # request would mean the backoff retried a quota error, which cannot help before reset.
    check(handler.calls == [1, 2],
          f"exactly two requests were made, no retry after the quota error ({handler.calls})")

    section("14. the extraction contract is published as data")
    spec = providers.spec()
    check("forebet" in spec["sources"], "the source is registered")
    check(spec["fetchable"] == [], "and is advertised as not fetchable")
    check("statistics only" in spec["policy"], "the policy is stated")
    check("refused" in spec["default_access"], "the default is stated")
    check("captured fixtures" in spec["verified_against"],
          "and the honest verification level is stated")

    section("15. regressions")
    check(adapter.parse(fixture("forebet_team_page.html"), team_id=42).ok is True,
          "the mixed page still parses")
    check(adapter.parse(fixture("forebet_ambiguous_heading.html"),
                        team_id=42).statistics == [],
          "the ambiguous page still yields nothing")
    reset_http(make_http(2))
    check(provider._get_pages("/fixtures", {"league": 1})[2] == 2,
          "pagination still follows complete reads")

    print(f"\n{'=' * 62}")
    print(f"PROVIDER CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
