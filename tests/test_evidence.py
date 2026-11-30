"""Tests for the evidence layer: provenance, the five classes, and reconciliation.

What must hold, and why each one matters:

* a field the provider never sent is UNAVAILABLE, never zero
* two sources that agree are corroboration; two that disagree are CONFLICTED, and the
  original values are kept - never averaged into a number no source ever stated
* an ESTIMATED value (our Elo rating) is never described as verified, and nothing in the
  module can promote one class to another
* stored observations are append-only, with the endpoint that produced them, so history
  cannot be rewritten to look tidier than it was

Run: python tests/test_evidence.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import canonical
import evidence as ev

PASSED = 0
FAILED = 0


def check(label, condition, detail=""):
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  PASS  {label}")
    else:
        FAILED += 1
        print(f"  FAIL  {label}" + (f"  [{detail}]" if detail else ""))


def section(title):
    print(f"\n{title}")


def rejects(fn, why):
    """A constructor must refuse a claim that cannot be true."""
    try:
        fn()
        return False
    except ValueError:
        return True


# ------------------------------------------------------------- 1. the five classes
section("1. The five evidence classes are fixed and ranked")

check("exactly five classes", len(ev.EVIDENCE_CLASSES) == 5, str(ev.EVIDENCE_CLASSES))
for name in ("VERIFIED_DIRECT", "VERIFIED_DERIVED", "ESTIMATED", "UNAVAILABLE",
             "CONFLICTED"):
    check(f"{name} exists", name in ev.EVIDENCE_CLASSES)
    check(f"{name} has a human label", bool(ev.LABELS.get(name)))

check("every class has a trust rank", all(c in ev.TRUST_ORDER for c in ev.EVIDENCE_CLASSES))
check("direct outranks derived",
      ev.rank(ev.VERIFIED_DIRECT) > ev.rank(ev.VERIFIED_DERIVED))
check("derived outranks estimated", ev.rank(ev.VERIFIED_DERIVED) > ev.rank(ev.ESTIMATED))
check("estimated outranks conflicted", ev.rank(ev.ESTIMATED) > ev.rank(ev.CONFLICTED))
check("unavailable is the floor", ev.rank(ev.UNAVAILABLE) == 0)

# ------------------------------------------------------- 2. claims cannot be false
section("2. An observation cannot make a claim that is not true")

check("CONFLICTED with one candidate is refused",
      rejects(lambda: ev.Observation("x", 1, ev.CONFLICTED), "no rival"))
check("UNAVAILABLE carrying a value is refused",
      rejects(lambda: ev.Observation("x", 0, ev.UNAVAILABLE), "zero pretending to be absent"))
check("an invented class name is refused",
      rejects(lambda: ev.Observation("x", 1, "PROBABLY_FINE"), "unknown class"))
check("agreeing sources are not a conflict",
      rejects(lambda: ev.conflicted("x", [{"value": 1}, {"value": 1}]), "false alarm"))
check("a real conflict is accepted",
      not rejects(lambda: ev.conflicted("x", [{"value": 1}, {"value": 2}]), "genuine"))

# ---------------------------------------------------- 3. absent is not zero
section("3. A missing value is absent, never zero")

missing = ev.direct("corners", None, provider="api-football", endpoint="/fixtures/statistics")
check("a None passed as direct becomes UNAVAILABLE", missing.evidence_class == ev.UNAVAILABLE)
check("and carries no value", missing.value is None)
check("a missing value is not usable", missing.usable is False)
check("zero would have been a published value",
      ev.direct("corners", 0).evidence_class == ev.VERIFIED_DIRECT)
check("zero is usable", ev.direct("corners", 0).usable is True)
# The distinction the whole module exists for:
check("missing and zero are different observations",
      ev.direct("corners", None).evidence_class != ev.direct("corners", 0).evidence_class)

# ------------------------------------------------- 4. reconciliation is honest
section("4. Reconciliation keeps disagreement instead of averaging it")

a = ev.direct("home_goals", 2, provider="api-football", endpoint="/fixtures?id=1")
b = ev.direct("home_goals", 2, provider="football-data", endpoint="/matches/1")
c = ev.direct("home_goals", 3, provider="thesportsdb", endpoint="/events/1")

agree = ev.reconcile("home_goals", [a, b])
check("two sources agreeing yields a verified value", agree.evidence_class == ev.VERIFIED_DIRECT)
check("the agreed value is that value", agree.value == 2)
check("agreement is recorded as corroboration", "corroborated" in (agree.note or ""))

disagree = ev.reconcile("home_goals", [a, b, c])
check("disagreeing sources yield CONFLICTED", disagree.evidence_class == ev.CONFLICTED)
check("a conflicted value is not presented as a number", disagree.value is None)
check("a conflicted value is not usable", disagree.usable is False)
check("every candidate is kept", len(disagree.candidates) == 3, str(len(disagree.candidates)))
check("the candidates carry their providers",
      {x["provider"] for x in disagree.candidates} ==
      {"api-football", "football-data", "thesportsdb"})
# The specific forbidden behaviour: 2 and 3 must not become 2.5 (or the mean of 2,2,3).
check("the disagreement is NOT averaged into a midpoint",
      all(x["value"] in (2, 3) for x in disagree.candidates) and disagree.value is None)

empty = ev.reconcile("corners", [])
check("no sources yields UNAVAILABLE", empty.evidence_class == ev.UNAVAILABLE)
check("no sources yields no value", empty.value is None)

all_missing = ev.reconcile("corners", [ev.unavailable("corners"), ev.unavailable("corners")])
check("sources that all lack the field yield UNAVAILABLE",
      all_missing.evidence_class == ev.UNAVAILABLE)

# Agreement should not downgrade the better evidence.
mix = ev.reconcile("x", [ev.estimated("x", 5), ev.direct("x", 5)])
check("agreement keeps the stronger class rather than the weaker one",
      mix.evidence_class == ev.VERIFIED_DIRECT, mix.evidence_class)

check("weaker() picks the lower-ranked class",
      ev.weaker(ev.VERIFIED_DIRECT, ev.ESTIMATED) == ev.ESTIMATED)
check("weaker() is symmetric",
      ev.weaker(ev.ESTIMATED, ev.VERIFIED_DIRECT) == ev.weaker(ev.VERIFIED_DIRECT,
                                                                ev.ESTIMATED))

# --------------------------------------------- 5. no path upgrades a classification
section("5. Nothing can upgrade a classification (the anti-LLM rule)")

check("there is no function that sets a class",
      not [n for n in dir(ev) if n.startswith(("set_", "upgrade", "promote"))])
check("the usable set is a fixed tuple", isinstance(ev.USABLE, tuple))
check("CONFLICTED can never be fed to the model", ev.is_usable(ev.CONFLICTED) is False)
check("UNAVAILABLE can never be fed to the model", ev.is_usable(ev.UNAVAILABLE) is False)
check("ESTIMATED is usable but is not claimed as verified",
      ev.is_usable(ev.ESTIMATED) and ev.ESTIMATED not in (ev.VERIFIED_DIRECT,
                                                          ev.VERIFIED_DERIVED))
check("the Elo rating is classified as ESTIMATED",
      ev.classify_feature("elo") == ev.ESTIMATED)
check("goals averages are DERIVED, not claimed as raw",
      ev.classify_feature("goals_for_per_game") == ev.VERIFIED_DERIVED)

# ------------------------------------------------------- 6. the record and its summary
section("6. The record answers 'what do we actually know?'")

record = ev.EvidenceRecord(fixture_id="1")
record.add(ev.direct("home_goals", 2, provider="api-football", endpoint="/fixtures?id=1"))
record.add(ev.estimated("home.elo", 1560.0, note="rating"))
record.add(ev.unavailable("home.corners", note="not published"))
record.add(ev.conflicted("away_goals", [{"value": 1, "provider": "a"},
                                        {"value": 2, "provider": "b"}]))

check("a conflicted field returns no value", record.value("away_goals") is None)
check("a usable field returns its value", record.value("home_goals") == 2)
check("a missing field returns the caller's default", record.value("nope", "d") == "d")

summary = record.summary()
check("the summary counts every field", summary["total"] == 4, str(summary["total"]))
check("the summary flags the conflict", summary["has_conflict"] is True)
check("the summary counts the conflict", summary["conflicted"] == 1)
check("the summary counts the gap", summary["unavailable"] == 1)
# verified_share must count only DIRECT + DERIVED: the Elo estimate is not verified.
check("verified share excludes estimates",
      abs(summary["verified_share"] - 0.25) < 1e-9, str(summary["verified_share"]))

conflicts = record.conflicts()
check("conflicts() surfaces the disagreement", len(conflicts) == 1)
check("conflicts() names the field", conflicts[0]["field"] == "away_goals")
check("conflicts() keeps both candidates", len(conflicts[0]["candidates"]) == 2)

check("usable_fields() excludes the conflicted and the missing",
      set(record.usable_fields()) == {"home_goals", "home.elo"},
      str(record.usable_fields()))

# --------------------------------------- 7. audit_feature_set describes real inputs
section("7. A real feature set is described accurately")


def team(g, a, n=6, shots=4.0):
    return {"available": True, "n": n, "goals_for_per_game": g, "goals_against_per_game": a,
            "shots_per_game": 12.0, "shots_on_target_per_game": shots, "n_sot": n,
            "possession_avg": 52.0, "points_per_game": 1.5, "win_pct": 50.0,
            "corners_per_game": 5.0}


fs = {"fixture_id": "77", "home": team(1.8, 0.9), "away": team(1.0, 1.4),
      "home_team_id": 50, "away_team_id": 51,
      "league_baseline": {"available": True, "matches": 60,
                          "home_goals_avg": 1.52, "away_goals_avg": 1.18},
      "elo": {50: 1560.0, 51: 1470.0}}
audit = ev.audit_feature_set(fs)

check("the fixture id is carried", audit.fixture_id == "77")
check("both sides are audited", "home.goals_for_per_game" in audit.observations
      and "away.goals_for_per_game" in audit.observations)
check("the baseline is audited", "baseline.home_goals_avg" in audit.observations)
check("elo is audited as an estimate",
      audit.observations["home.elo"].evidence_class == ev.ESTIMATED)
check("goal averages are audited as derived",
      audit.observations["home.goals_for_per_game"].evidence_class
      == ev.VERIFIED_DERIVED)
check("no spurious conflicts in a consistent feature set",
      audit.summary()["conflicted"] == 0)

# A side with no history must appear as UNAVAILABLE, not vanish from the audit.
absent = ev.audit_feature_set({"fixture_id": "78", "home": {"available": False},
                               "away": team(1.0, 1.4), "home_team_id": 1,
                               "away_team_id": 2, "league_baseline": {"available": False}})
check("a side with no history is reported as unavailable, not omitted",
      absent.observations["home.goals_for_per_game"].evidence_class == ev.UNAVAILABLE)
check("no elo ratings are reported as unavailable rather than assumed",
      absent.observations["home.elo"].evidence_class == ev.UNAVAILABLE)
check("the audit of an empty set does not raise", ev.audit_feature_set({}) is not None)
check("an audit with no inputs has no conflicts",
      ev.audit_feature_set({}).summary()["has_conflict"] is False)

# ------------------------------------------- 8. provenance is stored, not rewritten
section("8. Stored provenance is append-only and carries its endpoint")

db = "/tmp/test_evidence_store.db"
if os.path.exists(db):
    os.unlink(db)

first = ev.EvidenceRecord(fixture_id="900")
first.add(ev.direct("home_goals", 2, provider="api-football",
                    endpoint="/fixtures?id=900", observed_at="2026-11-28T10:00:00+00:00"))
first.add(ev.direct("away_goals", 1, provider="api-football",
                    endpoint="/fixtures?id=900", observed_at="2026-11-28T10:00:00+00:00"))

written, skipped = canonical.store_observations("900", list(first.observations.values()),
                                               db_path=db)
check("a first sync writes every observation", (written, skipped) == (2, 0),
      f"{written}/{skipped}")

again_w, again_s = canonical.store_observations("900", list(first.observations.values()),
                                                db_path=db)
check("a repeat sync does not duplicate identical claims", (again_w, again_s) == (0, 2),
      f"{again_w}/{again_s}")

changed = ev.EvidenceRecord(fixture_id="900")
changed.add(ev.direct("home_goals", 3, provider="api-football",
                      endpoint="/fixtures?id=900", observed_at="2026-11-29T10:00:00+00:00"))
changed_w, _ = canonical.store_observations("900", list(changed.observations.values()),
                                            db_path=db)
check("a genuinely changed value is always written", changed_w == 1, str(changed_w))

history = canonical.observations_for("900", db_path=db)
check("history is append-only: the old claim survives", len(history) == 3, str(len(history)))
check("the change is visible as two claims for one field",
      [r["value"] for r in history if r["field"] == "home_goals"] == ["2", "3"],
      str([r["value"] for r in history if r["field"] == "home_goals"]))
check("every stored claim keeps its endpoint",
      all(r["endpoint"] == "/fixtures?id=900" for r in history))
check("every stored claim keeps its class",
      all(r["evidence_class"] == ev.VERIFIED_DIRECT for r in history))
check("every stored claim has a timestamp", all(r["observed_at"] for r in history))

# A conflict must be storable and readable without being resolved.
conf = ev.EvidenceRecord(fixture_id="901")
conf.add(ev.conflicted("home_goals", [{"value": 1, "provider": "api-football"},
                                      {"value": 4, "provider": "football-data"}],
                       provider="api-football", endpoint="/fixtures?id=901",
                       note="two providers disagree"))
canonical.store_observations("901", list(conf.observations.values()), db_path=db)
stored_conflict = canonical.observations_for("901", db_path=db)
check("a conflict is stored with its class", stored_conflict[0]["evidence_class"]
      == ev.CONFLICTED, str(stored_conflict[0]["evidence_class"]))
check("a stored conflict holds no resolved value", stored_conflict[0]["value"] is None)
check("a stored conflict keeps its explanation", bool(stored_conflict[0]["note"]))

if os.path.exists(db):
    os.unlink(db)

# ------------------------------------------- 9. behaviour that must never regress
section("9. Regressions")

check("a conflict is never silently resolved by reconcile()",
      ev.reconcile("x", [ev.direct("x", 1), ev.direct("x", 2)]).value is None)
check("reconcile() never returns the mean of disagreeing values",
      ev.reconcile("x", [ev.direct("x", 1), ev.direct("x", 3)]).value is None)
check("an estimate is never relabelled as verified by corroboration",
      ev.reconcile("x", [ev.estimated("x", 5), ev.estimated("x", 5)]).evidence_class
      == ev.ESTIMATED)
check("absent is still absent after reconciliation",
      ev.reconcile("x", [ev.unavailable("x")]).value is None)

print(f"\n{'=' * 60}")
print(f"EVIDENCE CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
