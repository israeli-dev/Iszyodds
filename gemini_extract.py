"""
gemini_extract.py - statistical extraction with Gemini, and nothing else.
=======================================================================

WHY THIS FILE EXISTS
--------------------
Hand-written parsers are brittle: a source renames one column heading and the parser silently
extracts nothing, or worse, extracts the wrong column. A language model reads past the markup
and returns named values regardless of how the page is laid out.

The risk is the whole point of the project. A model asked to "look at this football page" will
happily volunteer {"prediction": "2-1", "confidence": 0.72} - an opinion from somebody else's
model, laundered through ours and dressed as data. That is the one thing this system may never
do. So the model here is not asked for an opinion, is not given a channel to return one, and is
not trusted when it tries:

    THE MODEL MAY ONLY RETURN MEASUREMENTS. EVERY VALUE IS CHECKED BY CODE THAT DID NOT
    BELIEVE A WORD OF IT. ANYTHING UNRECOGNISED IS DROPPED.

Three independent layers, because a prompt is a request and not a guarantee:

    1. THE INSTRUCTION  - tells the model statistics only, and to omit what the page lacks.
    2. THE SHAPE GATE   - the reply must be JSON matching one schema. A forecast key is
                          refused by NAME before any value is looked at, using the same
                          `canonical.is_forecast_field` vocabulary as every other boundary,
                          so there is still exactly one definition of "forecast" here.
    3. THE DATA CONTRACT - every surviving value goes through `TeamStatRecord`, so bounds
                          apply (a 0.54 possession is refused, a negative corner is refused).

WHAT IT DELIBERATELY DOES NOT DO
--------------------------------
* It never predicts. There is no code path from this module to a probability.
* It never fills a gap. A statistic the page does not show is simply absent; it is not
  guessed, interpolated, or copied from a neighbouring column. Missing stays missing.
* It never blocks the engine. No key, no network, a timeout, HTTP 429, or unparseable output
  all end with ok=False and a reason - the caller carries on without the numbers. The
  prediction path does not import this module at all.

WIRING THE LIVE CHECK
---------------------
`extract_statistics(html, ...)` uses a real key when one is present (see `explain.gemini_key`;
the credential is read, never written here). With no key it returns
ok=False, reason="no GOOGLE_API_KEY configured" without touching the network. That path is what
makes the module safe to ship before the key exists - and it is tested.

To verify live behaviour once the key is in place::

    python gemini_extract.py --html tests/fixtures/forebet_team_page.html
"""

from __future__ import annotations

import json
import re

import canonical
import data_schema

#: Read through `config` so there is ONE place a credential is looked for, and one precedence
#: order (env > Streamlit secrets > secrets.toml), parsed by `tomllib`. A regex over the file
#: text could not tell a commented-out key from a live one.
import config

try:                                        # pragma: no cover - import shape only
    from explain import GEMINI_BASE
except Exception:                           # pragma: no cover
    GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def gemini_key():
    """The Gemini key, resolved by `config`. Indirection kept so tests can patch one name."""
    return config.google_key()


#: Extraction wants the most literal model available. Tried in order; the first to answer with
#: a usable payload wins. Read from `config` so the list is a deployment setting, not a
#: constant - a retired model ID must not require a code change to recover from.
def extract_models():
    return config.gemini_models()

TIMEOUT = 30

#: A page is truncated before it is sent. Statistics tables live in the first part of a document
#: and a whole page of ad markup costs tokens without adding a number. The truncation is stated
#: in the prompt so the model knows the page was cut - otherwise it may report "not shown" for a
#: statistic that was simply below the cut, which reads as a genuine absence.
MAX_PAGE_CHARS = 60_000

#: The statistics this project understands. This is the allow-list: a returned name that is not
#: here is dropped. Restricting the vocabulary is the cheapest defence against a model inventing
#: a plausible-sounding field.
ALLOWED_STATISTICS = tuple(sorted(
    set(data_schema.STAT_BOUNDS) | {
        "shots_off_target", "shots_inside_box", "shots_outside_box", "shots_blocked",
        "saves", "fouls", "offsides", "yellow_cards", "red_cards", "passes_total",
        "passes_accurate", "passes_pct", "possession",
    }
))

#: Recorded as the source of a transcribed statistic. Anything reading these records can tell a
#: model transcription from a provider feed.
SOURCE_LABEL = "gemini-extracted"

SYSTEM_PROMPT = """You extract football STATISTICS from a web page. You do not predict.

Rules:
- Return only measurements that appear on the page: counts, totals, averages, percentages.
- For each statistic give the exact numeric value shown and the side it belongs to.
- If the page does not show a statistic, OMIT it. Never estimate, infer, interpolate or
  compute a value that is not printed.
- If a value is a percentage, use the 0-100 convention (54 for 54%, not 0.54).
- You must NOT return predictions, tips, forecast scorelines, 1X2 calls, over/under calls,
  both-teams-to-score calls, win probabilities, confidence levels or any advice, even if the
  page contains them. Those are opinions and are not wanted.
- Reply with JSON only. No prose, no code fences.

Schema:
{"statistics": [{"name": "<statistic>", "value": <number>, "side": "home"|"away"|null,
                 "fixture_id": <string|null>, "team_id": <int|null>}],
 "not_shown": ["<names you looked for and did not find>"]}
"""


def build_prompt(html, hints=None):
    """The user turn: the page, plus what we already know about it.

    `hints` carries ids the model cannot read off the page (which fixture, which teams). They
    are NAMED but not interpreted - the model copies them onto the records it emits, and the
    contract validates them afterwards.
    """
    hints = hints or {}
    parts = []
    if hints:
        parts.append("Known context (copy onto the records you return): "
                     + json.dumps(hints, sort_keys=True))
    page = html or ""
    if len(page) > MAX_PAGE_CHARS:
        page = page[:MAX_PAGE_CHARS]
        parts.append(f"NOTE: the page was truncated to its first {MAX_PAGE_CHARS} characters; "
                     "statistics below that point are unknown, not absent.")
    parts.append("Extract the statistics from this page:\n\n" + page)
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Transport - replaceable, so parsing and gating are testable without a key or a network.
# ---------------------------------------------------------------------------

#: Set by tests (or a caller wanting a different transport) to
#: `(key, model, system, prompt) -> (text, note)`. None means "use the real API".
TRANSPORT = None


def _redact(text, key=None):
    """Remove a credential from any string before it can reach a log or a user.

    Needed because the underlying HTTP library puts the FULL request URL in its exception
    messages. With the key in a query string, an SSL or DNS failure printed
    `...generateContent?key=AIza...` into the terminal - the credential, in an error message,
    in a screenshot. Redaction is the second line of defence; `_call_gemini` no longer puts the
    key in a URL at all, because a value that is never in the string cannot leak from it.
    """
    out = str(text)
    secret = key or gemini_key()
    if secret:
        out = out.replace(secret, "<redacted>")
    return out


def _call_gemini(key, model, system, prompt):
    """One generateContent call. Returns (text, note); text is None on any failure.

    The key travels in the `x-goog-api-key` HEADER rather than a `?key=` query parameter. Both
    are accepted by the API; only the header keeps the credential out of the URL, and therefore
    out of every library exception, proxy log and `requests` repr that quotes the URL.

    Deliberately never raises: extraction is an optional enrichment and must not be able to
    take down a caller that would otherwise produce a prediction.
    """
    url = f"{GEMINI_BASE}/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        # Zero temperature: this is transcription, not writing. A creative extractor invents
        # statistics, which is the failure mode there is no test for and no user can see.
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 2048,
                             "responseMimeType": "application/json"},
    }
    try:
        import requests
    except Exception as exc:                 # pragma: no cover - import shape only
        return None, f"requests unavailable: {exc}"
    try:
        response = requests.post(url, json=body, timeout=TIMEOUT,
                                 headers={"x-goog-api-key": key,
                                          "Content-Type": "application/json"})
    except Exception as exc:
        return None, f"network error: {_redact(exc, key)}"
    if response.status_code == 429:
        return None, "quota exhausted (HTTP 429)"
    if response.status_code in (401, 403):
        return None, f"key rejected (HTTP {response.status_code})"
    if response.status_code == 404:
        return None, f"model {model} not available"
    if response.status_code != 200:
        return None, f"HTTP {response.status_code}"
    try:
        candidates = response.json().get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip(), model
    except Exception as exc:
        return None, f"unexpected response shape: {exc}"


# ---------------------------------------------------------------------------
# Parsing and gating
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_reply(text):
    """Parse a model reply into a dict, or return (None, reason).

    Models wrap JSON in code fences even when told not to, and sometimes precede it with a
    sentence. Both are recovered rather than rejected, because neither indicates a forecast and
    failing on formatting would make the feature useless in practice. What is NOT recovered is a
    reply with no JSON object in it at all - that is a model ignoring the instruction, and its
    other claims are not worth reading.
    """
    if not text or not text.strip():
        return None, "empty reply"

    cleaned = _FENCE_RE.sub("", text.strip())
    try:
        parsed = json.loads(cleaned)
    except Exception:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return None, "reply contained no JSON object"
        try:
            parsed = json.loads(cleaned[start:end + 1])
        except Exception as exc:
            return None, f"reply was not valid JSON: {exc}"

    if not isinstance(parsed, dict):
        return None, "reply was JSON but not an object"
    return parsed, ""


def _to_number(value):
    """Coerce a returned value to a float, or None.

    Strings are accepted only when they are a bare number: "54" is a measurement and "54%" is
    the same one, but "high" and "1-2" are not, and turning those into numbers would be
    invention rather than extraction.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip().rstrip("%").strip()
        try:
            return float(stripped)
        except ValueError:
            return None
    return None


#: Renames the model produces for the same measurement. Each maps one NAME to another; the number
#: is untouched, so a wrong alias cannot manufacture a statistic - it can only refuse one, which
#: is the safe direction for an alias table to fail in.
_NAME_ALIASES = {
    "possession_percent": "possession",
    "possession_pct": "possession",
    "total_shots": "shots",
    "shots_total": "shots",
    "shots_on_goal": "shots_on_target",
    "corner_kicks": "corners",
    "expected_goals": "xg",
    "expected_goals_against": "xga",
    "goals_for": "goals_scored",
    "goals_against": "goals_conceded",
}


def _normalise_name(name):
    """Map a returned statistic name onto this project's vocabulary."""
    if not isinstance(name, str):
        return None, "name is not a string"
    raw = name.strip().lower().replace(" ", "_")
    if not raw:
        return None, "empty name"
    if raw in ALLOWED_STATISTICS:
        return raw, ""
    mapped = _NAME_ALIASES.get(raw)
    if mapped:
        return mapped, ""
    return None, f"'{name}' is not a statistic this project records"


def gate_payload(payload):
    """Refuse a reply that carries any forecast, before reading a single value.

    The whole reply is discarded. Filtering the offending key out and keeping the rest would
    accept numbers from a model that demonstrated it did not separate measurements from opinions
    - and the user would never see which records were tainted.

    Delegates the naming decision to `canonical.reject_forecast_fields`, so "forecast" means
    exactly the same thing here as at the store boundary.
    """
    return canonical.reject_forecast_fields(payload)


class Outcome:
    """What one extraction produced, and what was thrown away.

    `dropped` carries a reason per rejected entry. A count alone would let a systemic problem
    (every name mistyped) look like a clean run of "0 accepted, 0 refused".
    """

    __slots__ = ("statistics", "dropped", "not_shown", "ok", "reason", "warnings", "model",
                 "forecast_paths")

    def __init__(self, model=None):
        self.statistics = []
        self.dropped = []
        self.not_shown = []
        self.ok = False
        self.reason = ""
        self.warnings = []
        self.model = model
        self.forecast_paths = []

    @property
    def usable(self):
        return self.ok and bool(self.statistics)

    def summary(self):
        parts = [f"{len(self.statistics)} statistic(s) accepted",
                 f"{len(self.dropped)} dropped"]
        if self.not_shown:
            parts.append(f"{len(self.not_shown)} reported not shown")
        if self.forecast_paths:
            parts.append(f"REPLY REFUSED: {len(self.forecast_paths)} forecast field(s)")
        return ", ".join(parts)

    def as_dict(self):
        return {
            "model": self.model, "ok": self.ok, "reason": self.reason,
            "statistics": self.statistics, "dropped": self.dropped,
            "not_shown": self.not_shown, "warnings": self.warnings,
            "forecast_paths": self.forecast_paths,
        }


def _validate(name, value, side, team_id, hints, fixture_id):
    """Validate one accepted number through the data contract.

    Returns (record_or_None, reason). The reason is the contract's own words: a 0.54 possession
    explains itself as a 0-1 convention problem, and rewriting that into a generic "invalid"
    would throw away the diagnosis that makes the drop actionable.
    """
    payload = {
        "team_id": team_id if team_id is not None else 0,
        "competition_id": hints.get("competition_id"),
        "season": hints.get("season"),
        "statistic_name": name,
        "statistic_value": value,
        "sample_size": None,
        # The source is the PAGE, not the model. The model transcribed; it did not observe.
        # Recording "gemini" would misattribute a measurement to a tool that cannot measure.
        "source": SOURCE_LABEL,
        "source_timestamp": None,
        "retrieval_timestamp": hints.get("retrieval_timestamp"),
        "state": data_schema.OBSERVED,
    }
    try:
        record = data_schema.TeamStatRecord(**payload).model_dump()
    except Exception as exc:
        text = str(exc)
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("Value error") or " is outside " in stripped \
                    or "looks like" in stripped:
                return None, stripped
        return None, text.splitlines()[0] if text else "rejected by the data contract"

    # Context travels beside the record, never inside it: `TeamStatRecord` forbids extra keys and
    # a venue belongs to the extraction, not to the statistic.
    record["context"] = {"home_or_away": side, "fixture_id": fixture_id}
    return record, ""


def accept(payload, hints=None):
    """Turn a parsed reply payload into validated records. Pure - no network, no globals.

    This is the function that decides what the system believes, so it is the one worth testing
    hardest, and it is deliberately free of I/O so a test can hand it any reply at all.
    """
    hints = hints or {}
    outcome = Outcome()

    gate = gate_payload(payload)
    if not gate["ok"]:
        outcome.forecast_paths = gate["rejected"]
        outcome.reason = ("reply contained forecast field(s) and was refused whole: "
                          + ", ".join(gate["rejected"]))
        return outcome

    entries = payload.get("statistics")
    if entries is None:
        outcome.reason = "reply carried no 'statistics' key"
        return outcome
    if not isinstance(entries, list):
        outcome.reason = "'statistics' was not a list"
        return outcome

    not_shown = payload.get("not_shown")
    if isinstance(not_shown, list):
        outcome.not_shown = [str(n) for n in not_shown if isinstance(n, (str, int))]

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            outcome.dropped.append({"index": index, "reason": "entry was not an object"})
            continue

        name, why = _normalise_name(entry.get("name"))
        if name is None:
            outcome.dropped.append({"index": index, "reason": why,
                                    "name": entry.get("name")})
            continue

        value = _to_number(entry.get("value"))
        if value is None:
            outcome.dropped.append({"index": index, "name": name,
                                    "reason": f"value {entry.get('value')!r} is not a number"})
            continue

        side = entry.get("side")
        if isinstance(side, str):
            side = side.strip().lower()
        if side not in ("home", "away"):
            # A statistic with no side is a statistic about the fixture as a whole; recording it
            # as "home" would be an invention, so None is the honest answer.
            side = None

        team_id = entry.get("team_id")
        if team_id is None:
            team_id = hints.get("home_team_id") if side == "home" else \
                hints.get("away_team_id") if side == "away" else None
        if team_id is not None:
            try:
                team_id = int(team_id)
            except (TypeError, ValueError):
                outcome.dropped.append({"index": index, "name": name,
                                        "reason": f"team_id {team_id!r} is not an integer"})
                continue

        record, reason = _validate(
            name, value, side, team_id, hints,
            entry.get("fixture_id") or hints.get("fixture_id"),
        )
        if record is None:
            outcome.dropped.append({"index": index, "name": name, "value": value,
                                    "reason": reason})
            continue
        outcome.statistics.append(record)

    outcome.ok = True
    if not outcome.statistics:
        outcome.reason = ("no usable statistics: every entry was dropped"
                          if entries else "the page yielded no statistics")
    return outcome


def extract_statistics(html, hints=None, key=None, models=None):
    """Extract statistics from page text. Never raises, never predicts.

    Returns an `Outcome`. On any failure `ok` is False, `reason` says why, and the caller carries
    on without the numbers.
    """
    hints = hints or {}
    models = tuple(models or extract_models())

    if not html or not str(html).strip():
        outcome = Outcome()
        outcome.reason = "no page text to extract from"
        return outcome

    resolved_key = key or gemini_key()
    if not resolved_key:
        outcome = Outcome()
        # The safe state, and the one this sandbox runs in. Named precisely so a caller can
        # distinguish "not configured" from "asked and failed".
        outcome.reason = "no GOOGLE_API_KEY configured"
        return outcome

    prompt = build_prompt(html, hints)
    transport = TRANSPORT or _call_gemini
    notes = []

    for model in models:
        try:
            text, note = transport(resolved_key, model, SYSTEM_PROMPT, prompt)
        except Exception as exc:
            notes.append(f"{model}: transport raised {type(exc).__name__}: {exc}")
            continue
        if text is None:
            notes.append(f"{model}: {note}")
            continue

        payload, why = parse_reply(text)
        if payload is None:
            notes.append(f"{model}: {why}")
            continue

        outcome = accept(payload, hints)
        outcome.model = model
        if not outcome.statistics:
            notes.append(f"{model}: {outcome.reason}")
            outcome.reason = "; ".join(notes)
            continue
        return outcome

    outcome = Outcome()
    outcome.reason = "; ".join(notes) or "no extraction model answered"
    return outcome


def check_live(key=None, models=None):
    """Ask each configured model for a trivial extraction and report what happened.

    This is the one seam the test suite cannot close: no test in this repository has ever made a
    real call, because the environment has no credential and no route to the API. Rather than
    leave "does a real call return something we accept?" unanswered, this function answers it
    in one command::

        python gemini_extract.py --check

    Returns {"ok", "models": [{"model", "ok", "reason"}], "reason"}. It reports which models
    answered and, for each failure, the specific cause - a rejected key, a retired model ID, an
    exhausted quota - because those need different fixes and a bare 404 does not distinguish
    them.
    """
    key = key or gemini_key()
    if not key:
        return {"ok": False, "models": [],
                "reason": "no GOOGLE_API_KEY configured - nothing to check"}

    models = tuple(models or extract_models())
    # A prompt small enough to cost almost nothing and answerable without any page: the point is
    # to test the credential and the model name, not the extraction quality.
    probe = 'Return JSON only: {"statistics": [], "not_shown": []}'
    results = []
    for model in models:
        outcome = extract_statistics(probe, {}, key=key, models=(model,))
        # An empty statistics list is a SUCCESSFUL call: the reply validated and parsed, it just
        # had nothing to report. So the test is "did a reply arrive and parse", which is
        # outcome.ok, plus the specific empty-but-valid replies. Only a transport or parse
        # failure counts as a failure here.
        __reason = outcome.reason or ""
        answered = outcome.ok or any(marker in __reason for marker in (
            "no usable statistics", "page yielded no statistics", "yielded no statistics"))
        results.append({"model": model, "ok": answered,
                        "reason": "" if answered else (outcome.reason or "no answer")})
        if answered:
            return {"ok": True, "models": results, "reason": ""}

    return {"ok": False, "models": results,
            "reason": "; ".join(f"{r['model']}: {r['reason']}" for r in results)}


# ---------------------------------------------------------------------------
# Contract, as data
# ---------------------------------------------------------------------------

def spec():
    """The extraction contract, so tests and docs assert against one object."""
    return {
        "models": list(extract_models()),
        "allowed_statistics": list(ALLOWED_STATISTICS),
        "source_label": SOURCE_LABEL,
        "predicts": False,
        "max_page_chars": MAX_PAGE_CHARS,
        "temperature": 0.0,
        "on_forecast": "the whole reply is refused, not filtered",
        "on_missing_statistic": "omitted, never estimated",
        "on_unavailable": "ok=False with a reason; the caller proceeds without numbers",
        "validation": "every value goes through data_schema.TeamStatRecord",
    }


def _cli(argv=None):
    """Manual verification: prints what was accepted and, more usefully, what was not."""
    import argparse
    import pathlib

    parser = argparse.ArgumentParser(description="Extract statistics from a captured page.")
    parser.add_argument("--html", help="path to a saved HTML page")
    parser.add_argument("--check", action="store_true",
                        help="make one trivial live call per model to test the credential")
    args = parser.parse_args(argv)

    if args.check:
        result = check_live()
        print(f"live check : {'OK' if result['ok'] else 'FAILED'}")
        for entry in result["models"]:
            print(f"  {entry['model']:<26} {'answered' if entry['ok'] else entry['reason']}")
        if result["reason"]:
            print(f"  reason: {result['reason']}")
        return 0 if result["ok"] else 1

    if not args.html:
        parser.error("either --html or --check is required")

    path = pathlib.Path(args.html)
    if not path.exists():
        print(f"no such file: {path}")
        return 2

    outcome = extract_statistics(path.read_text(encoding="utf-8", errors="replace"))
    print(f"model   : {outcome.model}")
    print(f"ok      : {outcome.ok}")
    print(f"reason  : {outcome.reason or '-'}")
    print(f"summary : {outcome.summary()}")
    if outcome.statistics:
        print("\naccepted:")
        for record in outcome.statistics:
            print(f"  {record['statistic_name']:<24} {record['statistic_value']:>8}  "
                  f"{record['context'].get('home_or_away') or 'match'}")
    if outcome.dropped:
        print("\ndropped:")
        for entry in outcome.dropped:
            print(f"  {str(entry.get('name')):<24} {entry['reason']}")
    return 0 if outcome.ok else 1


if __name__ == "__main__":
    raise SystemExit(_cli())
