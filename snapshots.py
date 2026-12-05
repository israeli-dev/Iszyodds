"""
snapshots.py - predictions that cannot change after the fact.
=============================================================

WHY A SNAPSHOT AT ALL
---------------------
A prediction that can be recomputed is a prediction that can quietly become a different
prediction. If the numbers in the app are always "whatever the model says right now", then:

* a user who saw 62% last Tuesday cannot prove they saw it
* a backtest cannot distinguish "the model was wrong" from "the model was changed"
* a model comparison cannot tell an improvement from a redefinition
* and nobody can answer the simplest audit question there is: *what did you say, and when?*

So every prediction is written once, with everything needed to reproduce it, and never
modified. That is the whole idea, and the rest of this module exists to make it enforceable
rather than aspirational.

THE FINGERPRINT
---------------
A snapshot's identity is a SHA-256 over the *inputs and the model versions* - not over the
prediction. Two runs that used different data, or a different model version, are different
snapshots even if they happen to produce the same numbers, because the numbers agreeing was
a coincidence and the provenance differs.

What the fingerprint deliberately excludes:

* `generated_at` - a timestamp is not a number, and including it would make every re-run a
  "different" prediction even when nothing changed
* anything cosmetic - display labels, ordering, wording

What it deliberately includes:

* every model version string, because an ensemble that changed its rho has not changed its
  inputs and would otherwise look identical
* the feature values the model actually consumed, to full precision

IMMUTABILITY IS ENFORCED IN THREE PLACES
----------------------------------------
1. the database: a snapshot row is only ever INSERTed, never UPDATEd
2. the API: `store()` refuses to write a snapshot whose fingerprint already exists
3. the database again: a trigger aborts any UPDATE or DELETE on the table, so a future
   caller that bypasses this module still cannot rewrite history
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import canonical

#: Bumped when the *format* of a snapshot changes (not when the model changes). A reader
#: can then tell "this snapshot predates field X" from "this snapshot is corrupt".
SNAPSHOT_FORMAT = "v6.2-snapshot-1"

#: Fields that are allowed to differ between two runs of identical inputs. Anything not in
#: this list must be identical for the fingerprint to match.
VOLATILE_FIELDS = ("generated_at", "as_of", "snapshot_id", "stored_at")


try:
    import canonical as _forecast_gate          # one vocabulary, defined in canonical.py
except Exception:                               # pragma: no cover - import-cycle guard
    _forecast_gate = None


def _canonical_json(value):
    """Stable JSON: sorted keys, no whitespace, so equal data always hashes equally."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def model_versions():
    """Every version string that can change a prediction.

    Collected in one place on purpose. A version that is not in here is a version that a
    snapshot cannot detect, and an undetectable model change is how a backtest starts
    measuring two different things without anyone noticing.
    """
    import calibration
    import models
    import predictor

    return {
        "predictor": predictor.MODEL_VERSION,
        "models": models.ENSEMBLE_VERSION,
        "calibration": calibration.CALIBRATION_VERSION,
        "snapshot_format": SNAPSHOT_FORMAT,
    }


def _stripped(feature_set, _depth=0):
    """The feature set with volatile fields removed, at full precision.

    Also removes any external FORECAST field, recursively. The prediction must not depend on
    a forecast, so the record of what was asked must not either: if a future extraction stage
    attaches a site's prediction to the feature set, the fingerprint would change while the
    published numbers did not - and a fingerprint that tracks the forecast is an audit trail
    that lies about what the answer was based on.

    Numeric modules never read these keys, so this removes a record of something unused
    rather than anything the maths sees. The invariant is tested directly: attaching forecast
    fields must not change `fingerprint()`.
    """
    if not isinstance(feature_set, dict):
        return {}
    _is_forecast = getattr(_forecast_gate, "is_forecast_field", None)
    out = {}
    for key, value in feature_set.items():
        if key in VOLATILE_FIELDS:
            continue
        if _is_forecast is not None and _is_forecast(key):
            continue
        out[key] = _stripped(value, _depth + 1) if isinstance(value, dict) else value
    return out


def fingerprint(feature_set, versions=None):
    """A stable identity for one prediction's inputs and model versions.

    Note what is NOT hashed: the output. A fingerprint identifies the *question asked*, and
    two identical questions must always produce the same answer. If they do not, that is a
    determinism bug and `verify()` will say so - which is a far more useful failure than a
    fingerprint that silently tracks the drift.
    """
    payload = {
        "format": SNAPSHOT_FORMAT,
        "versions": versions or model_versions(),
        "window": (feature_set or {}).get("window"),
        "features": _stripped(feature_set),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def reproducibility_report(prediction, versions=None):
    """Everything a later reader needs to reproduce, or to explain why they cannot.

    Separated from the probabilities because the two answer different questions: the
    probabilities say what was predicted, this says what would have to be true for the
    prediction to come out the same again.
    """
    prediction = prediction or {}
    return {
        "format": SNAPSHOT_FORMAT,
        "versions": versions or model_versions(),
        "model_version": prediction.get("model_version"),
        "window": prediction.get("window"),
        "reproducible": True,
        "note": "identical stored inputs and model versions produce identical numbers",
    }


def _headline(prediction):
    """The small set of numbers a snapshot is *about*.

    Kept narrow on purpose. A snapshot that stored the entire prediction dict would be
    harder to compare and easier to quietly extend; these are the fields a person reads, and
    they are the fields an audit asks about.
    """
    prediction = prediction or {}
    probabilities = prediction.get("probabilities") or {}
    outlook = prediction.get("outlook") or {}
    return {
        "probabilities": {k: probabilities.get(k) for k in
                          ("home_win", "draw", "away_win", "over_2.5", "btts_yes")
                          if k in probabilities},
        "match_state": prediction.get("match_state"),
        "markets_ready": prediction.get("markets_ready") or [],
        "data_quality_level": prediction.get("data_quality_level"),
        "uncertainty_level": (outlook.get("model_uncertainty") or {}).get("level"),
        "disagreement_level": (outlook.get("disagreement") or {}).get("level"),
    }


# ------------------------------------------------------------------ storage

def store(fixture_id, feature_set, prediction, db_path=None, provider="api-football"):
    """Persist one prediction. Idempotent on the fingerprint, and never overwrites.

    Returns (status, snapshot) where status is "created", "existing" or "refused":

    * "created"  - a new snapshot was written
    * "existing" - this exact question was already snapshotted; the stored one is returned
    * "refused"  - there was nothing to store (no prediction, or no available result)

    The "existing" case is the important one. Re-running a fixture must NOT create a second
    snapshot even if the new numbers differ, because that difference is either a bug or a
    model change, and both need to be surfaced rather than silently accumulated as history.
    """
    if not prediction or not prediction.get("available"):
        return "refused", None

    fp = fingerprint(feature_set)
    versions = model_versions()
    headline = _headline(prediction)
    payload = {
        "fingerprint": fp,
        "fixture_id": str(fixture_id),
        "provider": provider,
        "versions": versions,
        "format": SNAPSHOT_FORMAT,
        "window": (feature_set or {}).get("window"),
        "features": _stripped(feature_set),
        "headline": headline,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    existing = get(fp, db_path=db_path)
    if existing:
        return "existing", existing

    with canonical.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO prediction_snapshots "
            "(fingerprint, fixture_id, provider, format, versions, window, features, "
            " headline, created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (fp, str(fixture_id), provider, SNAPSHOT_FORMAT,
             _canonical_json(versions), payload["window"],
             _canonical_json(payload["features"]),
             _canonical_json(headline), payload["created_at"]),
        )
    return "created", payload


def get(fp, db_path=None):
    """One snapshot by fingerprint, or None."""
    with canonical.connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM prediction_snapshots WHERE fingerprint=?", (fp,)
        ).fetchone()
    return _row_to_dict(row)


def for_fixture(fixture_id, db_path=None, provider="api-football"):
    """Every snapshot ever taken for a fixture, oldest first.

    More than one is normal and expected: the data changes as matches are played, so the
    same fixture asked at two different times is two different questions.
    """
    with canonical.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_snapshots WHERE fixture_id=? AND provider=? "
            "ORDER BY created_at ASC, id ASC",
            (str(fixture_id), provider),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count(db_path=None):
    with canonical.connect(db_path) as conn:
        return conn.execute("SELECT COUNT(*) AS n FROM prediction_snapshots").fetchone()["n"]


def _row_to_dict(row):
    if row is None:
        return None
    out = dict(row)
    for key in ("versions", "features", "headline"):
        if isinstance(out.get(key), str):
            try:
                out[key] = json.loads(out[key])
            except (ValueError, TypeError):
                pass
    return out


# ------------------------------------------------------------------ verification

def verify(fixture_id, feature_set, prediction, db_path=None, provider="api-football"):
    """Re-run a prediction and check it matches what was stored.

    This is the function that makes "identical inputs give identical numbers" a claim that
    can be tested rather than asserted. Three outcomes:

    * NO_SNAPSHOT     nothing was ever stored for this question
    * MATCH           the stored numbers are reproduced exactly
    * MISMATCH        they are not, and the differing fields are named

    A MISMATCH is never auto-corrected. It means either the stored snapshot is corrupt, the
    model changed without a version bump, or the inputs changed imperceptibly - and each of
    those needs a person, not a silent rewrite.
    """
    fp = fingerprint(feature_set)
    stored = get(fp, db_path=db_path)
    if not stored:
        return {"status": "NO_SNAPSHOT", "fingerprint": fp,
                "reason": "no snapshot exists for these inputs and model versions"}

    current = _headline(prediction)
    differences = {}
    for field, old in (stored.get("headline") or {}).items():
        new = current.get(field)
        if new != old:
            differences[field] = {"stored": old, "recomputed": new}

    if not differences:
        return {"status": "MATCH", "fingerprint": fp,
                "created_at": stored.get("created_at"),
                "reason": "the recomputed prediction is identical to the stored one"}

    return {"status": "MISMATCH", "fingerprint": fp,
            "created_at": stored.get("created_at"),
            "differences": differences,
            "reason": "the recomputed prediction differs from the stored one; the model "
                      "or the inputs changed without the version changing"}


def compare_versions(old_version, new_version, db_path=None):
    """Champion/challenger plumbing: which snapshots belong to which model version?

    A snapshot carries the versions it was produced under, so two model versions can be
    compared on the same fixtures without re-running anything - which is what makes a
    promotion decision auditable after the fact.
    """
    with canonical.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM prediction_snapshots ORDER BY created_at ASC"
        ).fetchall()
    out = []
    for row in rows:
        snap = _row_to_dict(row)
        versions = snap.get("versions") or {}
        if versions.get("predictor") in (old_version, new_version):
            out.append(snap)
    return out


def spec():
    """The snapshot contract, as data."""
    return {
        "format": SNAPSHOT_FORMAT,
        "versions": model_versions(),
        "excluded_from_fingerprint": list(VOLATILE_FIELDS),
        "immutability": "snapshots are inserted once; the database rejects update and delete",
    }
