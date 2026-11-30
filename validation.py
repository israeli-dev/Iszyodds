"""
validation.py - the single gate a fixture must pass before it may be predicted.
==============================================================================

WHY THIS IS ITS OWN MODULE
--------------------------
Every rule that decides "can this match be predicted?" used to be written where it was
convenient: one check in the pipeline, one in the UI, one in the backtest. That is how the
two sides of a system begin to disagree - the app shows a match as predictable while the
engine refuses it, or the reverse, and neither file looks wrong on its own.

So the rules live here, once, as data and one function. Everything that asks the question
calls `check_fixture()`:

    pipeline.predict_fixture()   refuses to compute
    pipeline.predict_day()       filters the card
    app.py                       decides what to list
    backtest.py                  decides what to score

The rules
---------
1. STATUS      Only a match that has not started can carry a pre-match prediction.
               Written as an ALLOW-LIST. The provider publishes twenty status codes and a
               deny-list would let any forgotten code through; an unknown code is refused.

2. FLAGGED     A fixture the store has marked as contradictory (the provider said a
               different home team than before) is excluded until a human resolves it.
               Predicting it would mean predicting a match that is not the match on screen.

3. KICKOFF     A match with no kickoff time cannot be scheduled, cached or displayed
               honestly, so it is refused rather than defaulted to "now".

4. RESULT      A match with goals recorded has an outcome; predicting it again would be
               reporting a known result as a forecast. (The backtest reaches these through
               its own path, which is deliberate - it is scoring history, not predicting.)

Every refusal returns a reason written for a person, not a status code, because the UI
shows it verbatim.
"""

from __future__ import annotations

#: Only these statuses can carry a pre-match prediction. `live` is included because a match
#: in progress still has an outcome to come, and the pre-match model is the honest base for
#: it. Everything else is either decided or not going to be played as scheduled.
PREDICTABLE_STATUSES = ("scheduled", "live")

#: Human wording for the provider's non-predictable statuses, so the UI never shows a bare
#: internal code. Straight from the API-Football documentation's status table.
STATUS_LABELS = {
    "finished": "finished",
    "postponed": "postponed",
    "cancelled": "cancelled",
    "abandoned": "abandoned",
    "suspended": "suspended",
    "interrupted": "interrupted",
    "awarded": "awarded by the competition (not played)",
    "walkover": "a walkover (not played)",
    "unknown": "of unknown status",
}


def status_label(status):
    """The readable form of a status, falling back to the raw value."""
    return STATUS_LABELS.get(status, status or "unknown")


def check_fixture(fixture, require_upcoming=True):
    """Can this fixture be predicted? Returns (ok, reason).

    `require_upcoming` exists for one reason: the backtest scores matches that HAVE
    finished, and it must be able to ask "is this record sound?" without being told the
    match is over. Everything that produces a forecast leaves it at the default.
    """
    if not fixture:
        return False, "fixture not found"

    kickoff = fixture.get("kickoff_utc")
    if not kickoff:
        return False, "fixture has no kickoff time, so it cannot be placed in time"

    if fixture.get("suspended"):
        note = fixture.get("conflict_note") or "conflicting provider data"
        return False, f"record flagged for review: {note}"

    status = fixture.get("status")
    if require_upcoming:
        if status not in PREDICTABLE_STATUSES:
            return False, f"match is {status_label(status)} - no pre-match prediction is valid"
        if fixture.get("home_goals") is not None or fixture.get("away_goals") is not None:
            # Belt and braces: a record can carry goals while its status lags behind.
            return False, "match already has a recorded result"

    return True, ""


def predictable(fixture):
    """Boolean convenience wrapper for filtering lists."""
    return check_fixture(fixture)[0]


def filter_predictable(fixtures):
    """Split a list into (predictable, refused) without losing any information.

    The refusal list is returned rather than discarded because hiding an unpredicted match
    helps nobody - it is exactly the behaviour this project set out to remove.
    """
    usable, refused = [], []
    for fixture in fixtures:
        ok, reason = check_fixture(fixture)
        (usable if ok else refused).append(fixture if ok else {**fixture, "refusal": reason})
    return usable, refused
