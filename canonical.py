"""
canonical.py - the single source of truth for fixtures.
=======================================================

WHY THIS FILE EXISTS
--------------------
Every bug in a prediction app traces back to "which match was this number about?". If two
sources describe the same fixture slightly differently, statistics can end up attached to
the wrong game, or home and away get swapped, and nothing downstream can detect it.

So the app gains ONE canonical record per fixture, keyed by the provider's own fixture id,
stored in SQLite. Everything else - form, features, predictions - reads from here.

THE RULES THIS MODULE ENFORCES (Phase 3)
----------------------------------------
1. `provider_fixture_id` is the primary external identity. Names are never the key.
2. UNIQUE(provider, provider_fixture_id) makes a duplicate physically impossible.
3. Upserts are idempotent: syncing twice changes nothing the second time.
4. Kickoff is stored in UTC and converted only for display.
5. A knockout of contradictory data is refused rather than silently overwritten: if the
   provider sends a different home team for an existing id, the record is flagged, not
   replaced.
6. Kickoff changes are versioned in `fixture_changes`, so a rescheduled match keeps its
   history.
7. Status is canonical ("scheduled" / "live" / "finished" / "postponed" / ...), so stale
   fixtures cannot masquerade as upcoming.
"""

from __future__ import annotations

import json

# Structural validation. Imported at module scope because data_schema imports nothing from
# canonical - there is no cycle, only a one-way dependency from the store to the contract.
import data_schema
import pathlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

DB_PATH = pathlib.Path("iszyodds.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS fixtures (
    provider              TEXT    NOT NULL,
    provider_fixture_id   TEXT    NOT NULL,
    league_id             INTEGER,
    league_name           TEXT,
    league_country        TEXT,
    league_round          TEXT,
    season                INTEGER,
    home_team_id          INTEGER,
    home_team             TEXT,
    away_team_id          INTEGER,
    away_team             TEXT,
    kickoff_utc           TEXT,
    status                TEXT,
    status_short          TEXT,
    elapsed               INTEGER,
    venue                 TEXT,
    home_goals            INTEGER,
    away_goals            INTEGER,
    home_goals_ht         INTEGER,
    away_goals_ht         INTEGER,
    suspended             INTEGER NOT NULL DEFAULT 0,
    conflict_note         TEXT,
    first_seen            TEXT,
    last_synced           TEXT,
    PRIMARY KEY (provider, provider_fixture_id)
);

-- Every kickoff/status change is appended here, so "the match moved" is recoverable.
CREATE TABLE IF NOT EXISTS fixture_changes (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    provider            TEXT,
    provider_fixture_id TEXT,
    field               TEXT,
    old_value           TEXT,
    new_value           TEXT,
    observed_at         TEXT
);

-- Every observation ever recorded, one row per (field, provider, value).
--
-- Why not an `evidence_class` column on `fixtures`: a fixture field can be stated by more
-- than one provider and the two can disagree. A single column can only hold one answer, so
-- storing evidence on the row forces a conflict to be resolved before it is recorded - the
-- exact silent resolution the pipeline must not perform. Here every candidate keeps its own
-- row and the conflict stays visible.
CREATE TABLE IF NOT EXISTS observations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    provider            TEXT,
    provider_fixture_id TEXT,
    field               TEXT    NOT NULL,
    value               TEXT,
    evidence_class      TEXT    NOT NULL,
    endpoint            TEXT,
    observed_at         TEXT,
    derived_from        TEXT,          -- comma-separated field names, for DERIVED
    note                TEXT
);

CREATE INDEX IF NOT EXISTS idx_observations_fixture
    ON observations (provider, provider_fixture_id);

-- Raw per-match statistics. One row per fixture per side; the values are whatever the
-- provider published. NULL means "not published", never "zero".
CREATE TABLE IF NOT EXISTS match_stats (
    provider            TEXT,
    provider_fixture_id TEXT,
    side                TEXT,          -- 'home' | 'away'
    shots_total         REAL,
    shots_on_target     REAL,
    shots_off_target    REAL,
    shots_inside_box    REAL,
    shots_outside_box   REAL,
    shots_blocked       REAL,
    possession          REAL,
    corners             REAL,
    fouls               REAL,
    offsides            REAL,
    yellow_cards        REAL,
    red_cards           REAL,
    saves               REAL,
    passes_total        REAL,
    passes_accurate     REAL,
    passes_pct          REAL,
    -- Expected goals, when a provider genuinely publishes them. NULL means "not published";
    -- it never means zero, and it is never derived from shot counts. See features.py.
    xg                  REAL,
    xga                 REAL,
    fetched_at          TEXT,
    PRIMARY KEY (provider, provider_fixture_id, side)
);

-- A statistics request that came back empty (old match, provider gap). Remembered so the
-- same request is never spent twice: on a 100-request/day plan that is the difference
-- between filling history and running out trying.
CREATE TABLE IF NOT EXISTS stats_attempts (
    provider            TEXT,
    provider_fixture_id TEXT,
    attempted_at        TEXT,
    outcome             TEXT,
    PRIMARY KEY (provider, provider_fixture_id)
);

-- Immutable prediction snapshots (Phase 12).
--
-- A prediction that can be recomputed is a prediction that can quietly become a different
-- prediction. Each row is written once with the inputs and model versions that produced it,
-- so "what did you say, and when?" has an answer that does not depend on the current code.
--
-- The fingerprint is over the INPUTS and VERSIONS, not the output: it identifies the
-- question asked. Two identical questions must give the same answer, and if they do not,
-- that is a determinism bug worth failing loudly rather than a history worth accumulating.
CREATE TABLE IF NOT EXISTS prediction_snapshots (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint         TEXT    NOT NULL UNIQUE,
    fixture_id          TEXT    NOT NULL,
    provider            TEXT,
    format              TEXT,
    versions            TEXT,          -- JSON: every version string that can change output
    window              INTEGER,
    features            TEXT,          -- JSON: the exact inputs, full precision
    headline            TEXT,          -- JSON: the numbers a person actually reads
    created_at          TEXT
);

CREATE INDEX IF NOT EXISTS idx_snapshots_fixture
    ON prediction_snapshots (fixture_id, provider);

-- Immutability enforced by the database, not only by the module.
--
-- application code is the wrong layer for "history must not change": the guarantee has to
-- survive a future caller, a migration script, or a well-meaning cleanup. A trigger cannot
-- be forgotten.
CREATE TRIGGER IF NOT EXISTS snapshots_no_update
BEFORE UPDATE ON prediction_snapshots
BEGIN
    SELECT RAISE(ABORT, 'prediction snapshots are immutable: history is never rewritten');
END;

CREATE TRIGGER IF NOT EXISTS snapshots_no_delete
BEFORE DELETE ON prediction_snapshots
BEGIN
    SELECT RAISE(ABORT, 'prediction snapshots are immutable: history is never deleted');
END;

CREATE TABLE IF NOT EXISTS sync_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT,
    finished_at TEXT,
    kind        TEXT,
    requested   INTEGER,
    stored      INTEGER,
    ok          INTEGER,
    note        TEXT
);

CREATE INDEX IF NOT EXISTS idx_fixtures_kickoff ON fixtures(kickoff_utc);
CREATE INDEX IF NOT EXISTS idx_fixtures_status  ON fixtures(status);
CREATE INDEX IF NOT EXISTS idx_fixtures_leagues ON fixtures(league_id, season);
"""

# Columns copied from a provider row into the fixtures table. Keeping this list explicit
# means a new provider field cannot leak into the database by accident.
FIXTURE_COLUMNS = (
    "provider", "provider_fixture_id", "league_id", "league_name", "league_country",
    "league_round", "season", "home_team_id", "home_team", "away_team_id", "away_team",
    "kickoff_utc", "status", "status_short", "elapsed", "venue",
    "home_goals", "away_goals", "home_goals_ht", "away_goals_ht",
)

STAT_COLUMNS = (
    "shots_total", "shots_on_target", "shots_off_target", "shots_inside_box",
    "shots_outside_box", "shots_blocked", "possession", "corners", "fouls", "offsides",
    "yellow_cards", "red_cards", "saves", "passes_total", "passes_accurate", "passes_pct",
    "xg", "xga",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _migrate(conn):
    """Add any stat columns that a newer version expects but an older database lacks.

    The schema above and STAT_COLUMNS are two lists of the same names, and adding a field
    to one and forgetting the other produces `table match_stats has no column named ...`
    at the first insert - after the data has been fetched and the quota spent. Worse, it
    only happens on an EXISTING database, so a fresh checkout looks fine and the deployed
    app breaks.

    SQLite can add a column in place, so this runs on every connect: cheap, idempotent, and
    it keeps an old iszyodds.db usable instead of forcing the user to delete it.
    """
    tables = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "match_stats" not in tables:
        return
    existing = {r["name"] for r in conn.execute("PRAGMA table_info(match_stats)").fetchall()}
    for column in STAT_COLUMNS:
        if column not in existing:
            conn.execute(f"ALTER TABLE match_stats ADD COLUMN {column} REAL")


@contextmanager
def connect(db_path=None):
    """Open the database, creating the schema on first use and migrating it forward."""
    path = pathlib.Path(db_path or DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(SCHEMA)
        _migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---------- writes ----------

def upsert_fixture(conn, fixture):
    """Store one provider fixture idempotently. Returns "inserted" | "updated" | "unchanged" | "conflict".

    The contradiction check is the important part: if a stored fixture already names a
    different home or away team for the same provider id, one of the two records is wrong
    and we must not guess which. The row is flagged and left alone.
    """
    fid = str(fixture.get("provider_fixture_id"))
    existing = conn.execute(
        "SELECT * FROM fixtures WHERE provider=? AND provider_fixture_id=?",
        (fixture.get("provider"), fid),
    ).fetchone()

    values = {k: fixture.get(k) for k in FIXTURE_COLUMNS}

    if existing is None:
        cols = ", ".join(FIXTURE_COLUMNS + ("first_seen", "last_synced"))
        marks = ", ".join(["?"] * (len(FIXTURE_COLUMNS) + 2))
        conn.execute(
            f"INSERT INTO fixtures ({cols}) VALUES ({marks})",
            [values[k] for k in FIXTURE_COLUMNS] + [utc_now(), utc_now()],
        )
        return "inserted"

    # ---- contradiction guard ----
    for key in ("home_team_id", "away_team_id"):
        old, new = existing[key], values[key]
        if old is not None and new is not None and old != new:
            note = (f"provider sent {key}={new} but the stored fixture has {old} "
                    f"- record flagged, not overwritten")
            conn.execute(
                "UPDATE fixtures SET suspended=1, conflict_note=? "
                "WHERE provider=? AND provider_fixture_id=?",
                (note, fixture.get("provider"), fid),
            )
            return "conflict"

    # ---- change history for anything a user would notice ----
    changed = False
    for key in ("kickoff_utc", "status", "home_goals", "away_goals", "venue"):
        old, new = existing[key], values[key]
        if new is not None and old != new:
            conn.execute(
                "INSERT INTO fixture_changes "
                "(provider, provider_fixture_id, field, old_value, new_value, observed_at) "
                "VALUES (?,?,?,?,?,?)",
                (fixture.get("provider"), fid, key, str(old), str(new), utc_now()),
            )
            changed = True

    conn.execute(
        "UPDATE fixtures SET "
        + ", ".join(f"{k}=?" for k in FIXTURE_COLUMNS if k not in ("provider", "provider_fixture_id"))
        + ", last_synced=? WHERE provider=? AND provider_fixture_id=?",
        [values[k] for k in FIXTURE_COLUMNS if k not in ("provider", "provider_fixture_id")]
        + [utc_now(), fixture.get("provider"), fid],
    )
    return "updated" if changed else "unchanged"


# ---------------------------------------------------------------------------
# Forecast rejection - the boundary that stops an opinion being stored as a fact
# ---------------------------------------------------------------------------
#
# Iszyodds takes STATISTICS from outside sources and never PREDICTIONS. The distinction has
# to be enforced at the point where data enters, not trusted to the politeness of a scraper,
# for one reason: a forecast that reaches the store is indistinguishable from a statistic by
# the time the model sees it. "Home win, 54%" written into a column is a number, and numbers
# get summed.
#
# Forbet and sites like it publish both kinds of content in the same table - a row of results
# beside a row of tips and probability percentages. A wide extractor will return both. This
# gate is what refuses the second kind, and it refuses rather than repairs: silently dropping
# a field teaches nobody that the source was asked the wrong question.

#: Field names that mark a FORECAST rather than a measurement.
#:
#: Matching is by substring on the lower-cased name, because a payload cannot hide what it
#: is called. `confidence` belongs here: a site's "prediction confidence" describes its
#: forecast, not the football.
#:
#: Stage 4 widened three of these after the extraction tests found the gate was narrower than
#: the vocabulary it claims to police: `probability` matched but `probabilities` did not,
#: `prob_` missed `probabilities` too, and `chance` was absent entirely - so a site's
#: "Chance" column and a plural "Probabilities" block were both waved through. Stem matching
#: (`probabilit`) covers the singular, the plural and the adverb in one marker; a fixed list of
#: spellings is exactly the kind of thing that goes stale silently.
FORECAST_MARKERS = ("forecast", "predict", "prob_", "probabilit", "tip", "odds", "bet",
                    "confidence", "winner", "pick", "selection", "advice", "chance")

#: Exact names that are forecasts even though they carry no marker.
FORECAST_EXACT = frozenset({
    "percent", "comparison", "predicts", "win_or_draw", "under_over",
    "expected_result", "value_bet",
})

#: Names that contain a marker but are legitimate measurements. Checked FIRST, because a
#: gate that rejects real data is as damaging as one that admits a forecast - it would make
#: the engine refuse matches it has full evidence for.
FORECAST_ALLOWED = frozenset({
    "expected_goals", "expected_goals_against", "xg", "xga", "npxg", "xg_per_game",
    "xga_per_game", "shots_total", "shots_on_target", "shots_off_target",
    "shots_inside_box", "shots_outside_box", "shots_blocked", "passes_total",
    "passes_accurate", "passes_pct", "possession", "corners", "fouls", "offsides",
    "yellow_cards", "red_cards", "saves", "goals", "home_goals", "away_goals",
    "home_goals_ht", "away_goals_ht", "elapsed", "season", "league_id",
    # Our OWN market name. It contains "chance" and is not a forecast from anybody: the engine
    # produces it from the score matrix. Listed so the widened marker cannot start refusing the
    # engine's own vocabulary - the allow-list is checked first precisely for this case.
    "double_chance", "double_chance_1x", "double_chance_x2", "double_chance_12",
})


def is_forecast_field(name):
    """Is this field name an external prediction rather than a football statistic?"""
    if not isinstance(name, str):
        return False
    lowered = name.strip().lower()
    if lowered in FORECAST_ALLOWED:
        return False
    if lowered in FORECAST_EXACT:
        return True
    return any(marker in lowered for marker in FORECAST_MARKERS)


def _forecast_paths(node, path=""):
    """Every dotted path in a nested structure whose key is a forecast."""
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if is_forecast_field(key):
                # ANY value under a forecast name is a forecast, whatever its type.
                #
                # This used to recurse instead, on the reasoning that a forecast key holding a
                # dict must be a container of statistics. It is the opposite: the most common
                # real shape is a forecast key holding the forecast, e.g.
                #     {"probabilities": {"home": 0.5, "draw": 0.3, "away": 0.2}}
                # or {"tips": [{"home": 0.5}]} - exactly what a predictions endpoint returns.
                # The old code recursed into those dicts, found no forecast-named keys inside
                # them, and passed the whole payload through. Scalars were caught; the shape
                # that actually arrives in production was not.
                found.append(here)
            else:
                found.extend(_forecast_paths(value, here))
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            found.extend(_forecast_paths(value, f"{path}[{index}]"))
    return found


def reject_forecast_fields(payload):
    """Refuse a row or statistics block that carries an external forecast.

    Returns `{"ok": bool, "rejected": [paths]}`. Callers are expected to drop the whole row
    rather than the offending key: a row that arrived with a forecast attached was produced
    by a pipeline that was not distinguishing statistics from predictions, so the rest of its
    numbers have an unknown provenance too.
    """
    rejected = _forecast_paths(payload)
    return {"ok": not rejected, "rejected": rejected}


def store_fixtures(fixtures, kind="fixtures", db_path=None):
    """Store many fixtures in one transaction. Returns a per-outcome count.

    Any fixture carrying an external forecast is refused outright and counted under
    `forecast`: a row that arrived with a prediction attached came from a pipeline that was
    not separating statistics from opinions, so its other numbers cannot be trusted either.
    """
    counts = {"inserted": 0, "updated": 0, "unchanged": 0, "conflict": 0, "forecast": 0,
              "invalid": 0}
    refused = []
    with connect(db_path) as conn:
        for fixture in fixtures:
            if not fixture.get("provider_fixture_id"):
                continue                      # no id -> not storable, and not guessable
            gate = reject_forecast_fields(fixture)
            if not gate["ok"]:
                counts["forecast"] += 1
                refused.append({"fixture": fixture.get("provider_fixture_id"),
                                "rejected": gate["rejected"]})
                continue
            # Second gate, different question: is this row *coherent*? The forecast check
            # asks "is this an opinion"; this asks "is this a football match". A row can
            # pass the first and fail the second - a naive timestamp, a team playing
            # itself, shots on target exceeding total shots.
            shape_ok, _model, shape_error = data_schema.validate_fixture(fixture)
            if not shape_ok:
                counts["invalid"] += 1
                refused.append({"fixture": fixture.get("provider_fixture_id"),
                                "invalid": shape_error})
                continue
            counts[upsert_fixture(conn, fixture)] += 1
        conn.execute(
            "INSERT INTO sync_log (started_at, finished_at, kind, requested, stored, ok, note) "
            "VALUES (?,?,?,?,?,?,?)",
            (utc_now(), utc_now(), kind, len(fixtures), counts["inserted"] + counts["updated"],
             1, json.dumps({**counts, "refused": refused} if refused else counts)),
        )
    return counts


def record_observation(conn, provider, fixture_id, obs):
    """Append one observation. Never updates an existing row.

    An observation is a statement that a source made a claim at a moment in time. Overwriting
    it would erase the history that makes the provenance auditable, so this only inserts.
    A repeated identical claim is deduplicated by the caller via observations_for(), not by
    mutating history here.
    """
    conn.execute(
        "INSERT INTO observations "
        "(provider, provider_fixture_id, field, value, evidence_class, endpoint, "
        " observed_at, derived_from, note) VALUES (?,?,?,?,?,?,?,?,?)",
        (provider, str(fixture_id), obs.field,
         None if obs.value is None else str(obs.value),
         obs.evidence_class, obs.endpoint, obs.observed_at or utc_now(),
         ",".join(obs.derived_from) if obs.derived_from else None, obs.note),
    )


def store_observations(fixture_id, observations, provider="api-football", db_path=None):
    """Store a collection of EvidenceRecord-style observations for one fixture.

    Returns (written, skipped). Skipped counts claims identical to the newest stored claim for
    the same field and provider - a re-sync must not inflate the history with copies of the
    same fact, but a genuinely changed value is always written.
    """
    written = skipped = 0
    with connect(db_path) as conn:
        latest = {}
        for row in conn.execute(
            "SELECT field, value, evidence_class FROM observations "
            "WHERE provider=? AND provider_fixture_id=? ORDER BY id",
            (provider, str(fixture_id)),
        ).fetchall():
            latest[row["field"]] = (row["value"], row["evidence_class"])

        for obs in observations:
            current = (None if obs.value is None else str(obs.value), obs.evidence_class)
            if latest.get(obs.field) == current:
                skipped += 1
                continue
            record_observation(conn, provider, fixture_id, obs)
            latest[obs.field] = current
            written += 1
    return written, skipped


def observations_for(fixture_id, provider="api-football", db_path=None):
    """Every stored claim for a fixture, newest last, with its provenance intact.

    Returned as plain dicts rather than Observation objects so canonical.py stays free of a
    dependency on evidence.py - the store should not need the classification rules to read
    back what it wrote.
    """
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM observations WHERE provider=? AND provider_fixture_id=? "
            "ORDER BY id ASC",
            (provider, str(fixture_id)),
        ).fetchall()
    return [dict(r) for r in rows]


def record_endpoint(provider, endpoint, kind="fixtures", note="", db_path=None):
    """Remember which provider call produced a batch of data.

    The `sync_log` already records that a sync happened; this records WHERE it read from, so
    a stored value can be traced back to the exact request that returned it.
    """
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO sync_log (started_at, finished_at, kind, requested, stored, ok, note) "
            "VALUES (?,?,?,?,?,?,?)",
            (utc_now(), utc_now(), kind, 0, 0, 1,
             json.dumps({"endpoint": endpoint, "note": note})),
        )


def store_statistics(fixture_id, stats_by_side, provider="api-football", db_path=None):
    """Store per-match statistics for one fixture (idempotent).

    A statistics block carrying a forecast is refused. This is a separate ingress from
    store_fixtures because it arrives from a different endpoint - checking only one of them
    would leave the other open.
    """
    if not stats_by_side:
        return 0
    gate = reject_forecast_fields(stats_by_side)
    if not gate["ok"]:
        return 0
    shape_ok, _models, _error = data_schema.validate_statistics(stats_by_side)
    if not shape_ok:
        return 0
    stored = 0
    with connect(db_path) as conn:
        for side in ("home", "away"):
            row = stats_by_side.get(side) or {}
            if not row:
                continue
            cols = ["provider", "provider_fixture_id", "side"] + list(STAT_COLUMNS) + ["fetched_at"]
            marks = ", ".join(["?"] * len(cols))
            conn.execute(
                f"INSERT OR REPLACE INTO match_stats ({', '.join(cols)}) VALUES ({marks})",
                [provider, str(fixture_id), side] + [row.get(c) for c in STAT_COLUMNS] + [utc_now()],
            )
            stored += 1
    return stored


# ---------- reads ----------

def get_fixture(provider_fixture_id, provider="api-football", db_path=None):
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM fixtures WHERE provider=? AND provider_fixture_id=?",
            (provider, str(provider_fixture_id)),
        ).fetchone()
        return dict(row) if row else None


def fixtures_on(date_str, status=None, db_path=None):
    """Fixtures whose UTC kickoff falls on `date_str` (a UTC calendar date).

    Note the caller's timezone responsibility: the display layer converts to Lagos time.
    """
    with connect(db_path) as conn:
        sql = "SELECT * FROM fixtures WHERE substr(kickoff_utc,1,10)=?"
        params = [date_str]
        if status:
            sql += " AND status=?"
            params.append(status)
        rows = conn.execute(sql + " ORDER BY kickoff_utc", params).fetchall()
        return [dict(r) for r in rows]


def team_recent(team_id, before, limit=15, venue=None, league_id=None, exclude_fixture=None,
                db_path=None):
    """A team's finished matches strictly before `before`.

    Built for the anti-leakage rule: the cutoff is in the SQL, so no caller can forget it
    and no feature can accidentally look at the future.
    """
    cutoff = str(before)[:10]
    sql = ("SELECT * FROM fixtures WHERE status='finished' AND kickoff_utc < ? "
           "AND (home_team_id=? OR away_team_id=?)")
    params = [cutoff, int(team_id), int(team_id)]
    if venue == "home":
        sql += " AND home_team_id=?"
        params.append(int(team_id))
    elif venue == "away":
        sql += " AND away_team_id=?"
        params.append(int(team_id))
    if league_id is not None:
        sql += " AND league_id=?"
        params.append(int(league_id))
    if exclude_fixture:
        sql += " AND NOT (provider_fixture_id=?)"
        params.append(str(exclude_fixture))
    sql += " ORDER BY kickoff_utc DESC LIMIT ?"
    params.append(int(limit))
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def stats_for(provider_fixture_id, provider="api-football", db_path=None):
    """Match statistics for one fixture as {"home": {...}, "away": {...}} (may be empty)."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM match_stats WHERE provider=? AND provider_fixture_id=?",
            (provider, str(provider_fixture_id)),
        ).fetchall()
    out = {}
    for row in rows:
        d = dict(row)
        out[d["side"]] = {k: d[k] for k in STAT_COLUMNS}
    return out


def stats_attempted(provider_fixture_id, provider="api-football", db_path=None):
    """Has a statistics fetch already been tried for this fixture (whether or not it worked)?"""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT outcome FROM stats_attempts WHERE provider=? AND provider_fixture_id=?",
            (provider, str(provider_fixture_id)),
        ).fetchone()
        return row["outcome"] if row else None


def mark_stats_attempt(provider_fixture_id, outcome, provider="api-football", db_path=None):
    """Record that a statistics fetch was attempted, and what came back."""
    with connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO stats_attempts "
            "(provider, provider_fixture_id, attempted_at, outcome) VALUES (?,?,?,?)",
            (provider, str(provider_fixture_id), utc_now(), outcome),
        )


def conflicts(db_path=None):
    """Every fixture flagged as contradictory, for review in the UI/logs."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM fixtures WHERE suspended=1 ORDER BY last_synced DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def change_history(provider_fixture_id, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM fixture_changes WHERE provider_fixture_id=? ORDER BY id",
            (str(provider_fixture_id),),
        ).fetchall()
        return [dict(r) for r in rows]


def summary(db_path=None):
    """Counts for the sidebar: how much data the store actually holds."""
    with connect(db_path) as conn:
        fixtures = conn.execute("SELECT COUNT(*) FROM fixtures").fetchone()[0]
        stats = conn.execute("SELECT COUNT(*) FROM match_stats").fetchone()[0]
        flagged = conn.execute("SELECT COUNT(*) FROM fixtures WHERE suspended=1").fetchone()[0]
        last = conn.execute("SELECT MAX(finished_at) FROM sync_log WHERE ok=1").fetchone()[0]
    return {"fixtures": fixtures, "stats": stats, "flagged": flagged, "last_sync": last}


def freshness(provider_fixture_id, max_age_minutes=30, provider="api-football", db_path=None):
    """Is this fixture's stored copy recent enough to trust? Returns (bool, message).

    PROGRAMMATIC staleness, keyed on a threshold. Distinct from the PRESENTATIONAL age the UI
    shows (`app.relative_age`, formatted for a human: "3 hours ago"). An earlier note in this
    codebase implied the two were duplicate implementations of one idea; they are not, and
    consolidating them would either put a 30-minute threshold into a label or a human string
    into a boolean. `test_data_schema` pins both behaviours so the distinction cannot drift
    into drift-by-accident.
    """
    row = get_fixture(provider_fixture_id, provider, db_path)
    if not row:
        return False, "fixture not stored"
    try:
        synced = datetime.fromisoformat(row["last_synced"])
        if synced.tzinfo is None:
            synced = synced.replace(tzinfo=timezone.utc)
    except Exception:
        return False, "unknown last sync time"
    age = (datetime.now(timezone.utc) - synced).total_seconds() / 60.0
    if age > max_age_minutes:
        return False, f"stored {age:.0f} minutes ago (limit {max_age_minutes})"
    return True, f"stored {age:.0f} minutes ago"
