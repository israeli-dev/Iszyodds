"""Tests for immutable prediction snapshots and reproducibility.

The directive's Phase 12 requires that identical inputs and model version produce identical
numbers, and that history is never overwritten. Those are two different guarantees and both
are tested here, because each can fail while the other holds:

* determinism can hold while history is overwritten (the numbers are stable, but you can no
  longer prove what was said last week)
* history can be append-only while the numbers drift (nothing is lost, but nothing is
  reproducible either)

The immutability tests go through the DATABASE rather than the module, because a guarantee
that only holds if everyone calls the nice function is not a guarantee.

Run: python tests/test_snapshots.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import canonical
import predictor
import snapshots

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


def team(goals=1.8, against=0.9, n=6):
    return {"available": True, "n": n, "goals_for_per_game": goals,
            "goals_against_per_game": against, "shots_per_game": 12.0,
            "shots_on_target_per_game": 4.0, "n_sot": n, "possession_avg": 52.0,
            "points_per_game": 1.5, "win_pct": 50.0}


def feature_set(**overrides):
    fs = {"fixture_id": "1", "window": 5, "home_team_id": 50, "away_team_id": 51,
          "home": team(1.8, 0.9), "away": team(1.0, 1.4),
          "league_baseline": {"available": True, "matches": 60,
                              "home_goals_avg": 1.52, "away_goals_avg": 1.18},
          "elo": {50: 1560.0, 51: 1470.0}}
    fs.update(overrides)
    return fs


DB = os.path.join(tempfile.gettempdir(), "test_snapshots.db")
if os.path.exists(DB):
    os.unlink(DB)


# ------------------------------------------------------- 1. the fingerprint
section("1. The fingerprint identifies the question, not the answer")

fs = feature_set()
fp = snapshots.fingerprint(fs)

check("a fingerprint is a stable hex string",
      isinstance(fp, str) and len(fp) == 64 and all(c in "0123456789abcdef" for c in fp))
check("the same inputs give the same fingerprint", fingerprint_same := (fp == snapshots.fingerprint(dict(fs))))

# A volatile timestamp must not change the identity, or every re-run becomes a new prediction.
with_ts = feature_set()
with_ts["as_of"] = "2026-11-30T20:00:00+00:00"
check("a timestamp does not change the fingerprint", fp == snapshots.fingerprint(with_ts))

both_volatile = feature_set()
both_volatile["generated_at"] = "2026-11-30T21:00:00+00:00"
both_volatile["stored_at"] = "2026-11-30T21:00:00+00:00"
check("no volatile field changes the fingerprint", fp == snapshots.fingerprint(both_volatile))

# A real input change must change it.
changed = feature_set()
changed["home"] = team(1.9, 0.9)
check("changing an input changes the fingerprint", fp != snapshots.fingerprint(changed))
changed_window = feature_set(window=10)
check("changing the window changes the fingerprint", fp != snapshots.fingerprint(changed_window))
changed_baseline = feature_set(league_baseline={"available": True, "matches": 60,
                                                "home_goals_avg": 1.6, "away_goals_avg": 1.2})
check("changing the baseline changes the fingerprint",
      fp != snapshots.fingerprint(changed_baseline))

# A model version bump must change it even though no input did.
bumped = dict(snapshots.model_versions())
bumped["models"] = "v99.0-imaginary"
check("a model version bump changes the fingerprint",
      fp != snapshots.fingerprint(fs, versions=bumped))
bumped_cal = dict(snapshots.model_versions())
bumped_cal["calibration"] = "v99.0-imaginary"
check("a calibration version bump changes the fingerprint",
      fp != snapshots.fingerprint(fs, versions=bumped_cal))

check("every version that can change output is in the fingerprint",
      set(snapshots.model_versions()) >= {"predictor", "models", "calibration"},
      str(sorted(snapshots.model_versions())))
check("an empty feature set still has an identity",
      isinstance(snapshots.fingerprint({}), str))

# ---------------------------------------------------- 2. determinism
section("2. Identical inputs produce identical numbers")

p1 = predictor.predict(feature_set(), window=5)
p2 = predictor.predict(feature_set(), window=5)

check("the prediction is available", p1.get("available") is True, str(p1.get("reason")))
check("probabilities are identical across runs",
      p1["probabilities"] == p2["probabilities"])
check("the model comparison is identical across runs", p1["models"] == p2["models"])
check("disagreement is identical across runs", p1["disagreement"] == p2["disagreement"])
check("the evidence audit is identical across runs", p1["evidence"] == p2["evidence"])
check("the outlook is identical across runs", p1["outlook"] == p2["outlook"])

# generated_at differs, and that is the only thing that should.
volatile = [k for k in p1 if p1.get(k) != p2.get(k)]
check("only the timestamp differs between runs",
      set(volatile) <= set(snapshots.VOLATILE_FIELDS),
      f"differing: {volatile}")

# --------------------------------------------------- 3. store is idempotent
section("3. Storing is idempotent and never overwrites")

status1, snap1 = snapshots.store("1", fs, p1, db_path=DB)
check("the first store creates a snapshot", status1 == "created", status1)
check("the snapshot is returned", snap1 is not None)
check("the snapshot records its fingerprint", snap1["fingerprint"] == fp)
check("the snapshot records the versions used", bool(snap1["versions"]))
check("the snapshot records the inputs", bool(snap1["features"]))
check("the snapshot records the headline numbers", "probabilities" in snap1["headline"])

status2, snap2 = snapshots.store("1", fs, p1, db_path=DB)
check("storing the same question again does not create a second row", status2 == "existing")
check("the original created_at is preserved", snap1["created_at"] == snap2["created_at"])
check("only one snapshot exists", snapshots.count(db_path=DB) == 1,
      str(snapshots.count(db_path=DB)))

# A different question IS a different snapshot.
fs_other = feature_set(window=10)
p_other = predictor.predict(fs_other, window=10)
status3, _ = snapshots.store("1", fs_other, p_other, db_path=DB)
check("a different window creates a second snapshot", status3 == "created")
check("the store now holds two snapshots", snapshots.count(db_path=DB) == 2)

# Nothing to store -> refuse rather than write an empty row.
status4, snap4 = snapshots.store("1", fs, {"available": False}, db_path=DB)
check("an unavailable prediction is refused", status4 == "refused")
check("a refusal returns no snapshot", snap4 is None)
check("a refusal writes nothing", snapshots.count(db_path=DB) == 2)

# ------------------------------------------------------- 4. verify
section("4. Re-running reproduces the stored numbers, or says why not")

match = snapshots.verify("1", fs, predictor.predict(feature_set(), window=5), db_path=DB)
check("an unchanged re-run matches", match["status"] == "MATCH", match["status"])
check("a match names the snapshot it matched", bool(match.get("created_at")))
check("a match explains itself", bool(match.get("reason")))

# The failure this exists to catch: numbers changed without the version changing.
tampered = predictor.predict(feature_set(), window=5)
tampered = json.loads(json.dumps(tampered))
tampered["probabilities"]["home_win"] = round(tampered["probabilities"]["home_win"] + 0.02, 6)
mismatch = snapshots.verify("1", fs, tampered, db_path=DB)
check("a changed number is a MISMATCH", mismatch["status"] == "MISMATCH", mismatch["status"])
check("the mismatch names the field that changed",
      "probabilities" in (mismatch.get("differences") or {}),
      str(list((mismatch.get("differences") or {}))))
check("the mismatch records both values",
      "stored" in mismatch["differences"]["probabilities"]
      and "recomputed" in mismatch["differences"]["probabilities"])
check("a mismatch is explained, not silently corrected",
      "differs" in mismatch.get("reason", ""))

# A question never asked.
unknown = snapshots.verify("1", feature_set(window=99), p1, db_path=DB)
check("an unknown question is NO_SNAPSHOT", unknown["status"] == "NO_SNAPSHOT")

# --------------------------------------- 5. immutability enforced by the database
section("5. The database itself refuses to rewrite history")

with canonical.connect(DB) as conn:
    triggers = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'")}
check("an update-blocking trigger exists", "snapshots_no_update" in triggers, str(triggers))
check("a delete-blocking trigger exists", "snapshots_no_delete" in triggers, str(triggers))

# Deliberately bypass the module: if the guarantee depends on calling store(), it is not a
# guarantee, it is a convention.
blocked_update = False
try:
    with canonical.connect(DB) as conn:
        conn.execute("UPDATE prediction_snapshots SET headline='tampered' "
                     "WHERE fingerprint=?", (fp,))
        conn.commit()
except sqlite3.IntegrityError:
    blocked_update = True
check("a raw UPDATE is rejected by the database", blocked_update)

blocked_delete = False
try:
    with canonical.connect(DB) as conn:
        conn.execute("DELETE FROM prediction_snapshots WHERE fingerprint=?", (fp,))
        conn.commit()
except sqlite3.IntegrityError:
    blocked_delete = True
check("a raw DELETE is rejected by the database", blocked_delete)

stored_after = snapshots.get(fp, db_path=DB)
check("the stored snapshot survived both attempts", stored_after is not None)
check("the stored numbers were not altered",
      stored_after["headline"] == snap1["headline"],
      "the stored headline changed")

# ----------------------------------------------- 6. history and comparison
section("6. History accumulates per fixture and supports comparison")

history = snapshots.for_fixture("1", db_path=DB)
check("both snapshots for the fixture are returned", len(history) == 2, str(len(history)))
check("history is ordered oldest first",
      history[0]["created_at"] <= history[1]["created_at"])
check("history for an unknown fixture is empty",
      snapshots.for_fixture("does-not-exist", db_path=DB) == [])

# Champion/challenger: snapshots are attributable to a model version.
same_version = snapshots.compare_versions(predictor.MODEL_VERSION,
                                          predictor.MODEL_VERSION, db_path=DB)
check("snapshots can be selected by model version", len(same_version) == 2,
      str(len(same_version)))
none_version = snapshots.compare_versions("v0.0-nothing", "v0.0-nothing", db_path=DB)
check("an unrecorded version selects nothing", none_version == [])

# ------------------------------------------------------------ 7. the contract
section("7. The snapshot contract is published as data")

spec = snapshots.spec()
check("the format is versioned", bool(spec["format"]))
check("the versions are listed", set(spec["versions"]) >= {"predictor", "models", "calibration"})
check("the excluded fields are published, not implied",
      "generated_at" in spec["excluded_from_fingerprint"])
check("immutability is stated as a property of the store",
      "immutable" in spec["immutability"].lower() or "inserted" in spec["immutability"].lower())

# ------------------------------------------------------------ 8. regressions
section("8. Regressions")

check("a timestamp still does not create a new snapshot",
      snapshots.fingerprint(feature_set()) == fp)
with canonical.connect(DB) as _conn:
    _triggers = {r["name"] for r in _conn.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger'")}
check("history is still append-only (database trigger)",
      "snapshots_no_update" in _triggers and "snapshots_no_delete" in _triggers)
check("re-running an unchanged fixture still matches",
      snapshots.verify("1", fs, predictor.predict(feature_set(), window=5),
                       db_path=DB)["status"] == "MATCH")
check("a changed number is still a MISMATCH, never an overwrite",
      snapshots.verify("1", fs, tampered, db_path=DB)["status"] == "MISMATCH")

if os.path.exists(DB):
    os.unlink(DB)

print(f"\n{'=' * 60}")
print(f"SNAPSHOT CHECKS PASSED: {PASSED}   FAILED: {FAILED}")
print("=" * 60)
sys.exit(1 if FAILED else 0)
