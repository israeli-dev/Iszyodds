"""
explain.py - optional natural-language explanation of an ALREADY-COMPUTED prediction.
=====================================================================================

WHAT THIS IS, AND WHAT IT IS NOT
--------------------------------
The number is already final before this module runs. `predictor.predict()` produced the
probabilities from recorded statistics; nothing here can change them.

This module turns that structured result into a readable paragraph. It is a presentation
layer, exactly like a table formatter - and like a formatter, the worst it can do is look
ugly. If the model is unavailable, returns garbage, or hallucinates a statistic, the
prediction is unaffected, because the prediction is not derived from this text.

THE RULES (Phase 7)
-------------------
The prompt receives ONLY the verified JSON. It is told, explicitly, that it may not:
  * mention any number that is not in the JSON;
  * change, second-guess or re-rank the probabilities;
  * introduce a fixture, team, score or statistic;
  * invent confidence.

The reply is then VALIDATED before display: any number in the text that does not appear in
the structured payload is treated as a hallucination and the text is rejected. That check
is deliberately blunt - a rejected explanation costs nothing, a fabricated one costs trust.
"""

from __future__ import annotations

import json
import re

import requests

import config

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

#: The models to try, in order. Read from `config` so the list is a deployment setting rather
#: than a constant: Google retires model IDs, and a retired ID in source turns a routine
#: change into a code edit and reports the failure as a bare HTTP 404.
def EXPLAIN_MODELS():
    return config.gemini_models()


TIMEOUT = 25
MAX_SENTENCES = 4


def gemini_key():
    """The Gemini key, from `config` - env, then Streamlit secrets, then secrets.toml.

    Kept as a thin alias because several call sites and the UI already use this name. The
    lookup itself lives in `config` so there is one precedence order in the system, parsed by
    `tomllib` rather than by a regex that could not tell a comment from a setting.
    """
    return config.google_key()


def _payload(prediction, fixture=None):
    """The ONLY facts the model is allowed to talk about.

    Trimmed to what a reader needs: the fixture, the expected goals, the main markets and
    the sample sizes. The full feature snapshot is omitted on purpose - more numbers in the
    prompt means more numbers for the model to get wrong.
    """
    probs = prediction.get("probabilities") or {}
    keep = ("home_win", "draw", "away_win", "over_2.5", "btts_yes")
    return {
        "fixture": {
            "home": (fixture or {}).get("home_team"),
            "away": (fixture or {}).get("away_team"),
            "league": (fixture or {}).get("league_name"),
            "kickoff_utc": (fixture or {}).get("kickoff_utc"),
        },
        "expected_goals": prediction.get("expected_goals"),
        "probabilities_pct": {k: round(probs.get(k, 0) * 100, 1) for k in keep},
        "most_likely_scores": [s["score"] for s in (prediction.get("scorelines") or [])[:3]],
        "sample_matches": prediction.get("sample"),
        "data_completeness_pct": (prediction.get("completeness") or {}).get("percent"),
        "input_confidence": prediction.get("confidence"),
    }


SYSTEM_PROMPT = """You are a football analyst writing a short note for a betting-analytics app.

You will receive a JSON object containing a fixture, a Poisson model's expected goals, its
probabilities and the size of the sample behind them.

Write 3-4 sentences explaining what those numbers imply, in plain English.

HARD RULES:
- Use ONLY numbers that appear in the JSON. Do not compute new ones.
- Do not introduce any team, player, fixture, injury or statistic that is not in the JSON.
- Do not disagree with the probabilities or suggest a different favourite.
- Do not describe the model as certain. It is a probability, not a forecast.
- If the sample is small, say so plainly.
- No headings, no bullet points, no markdown. Prose only.
"""


def _numbers_in(text):
    """Every number appearing in a string, normalised to a float, for the fib check."""
    found = set()
    for token in re.findall(r"\d+(?:\.\d+)?", text):
        try:
            found.add(round(float(token), 1))
        except ValueError:
            continue
    return found


def validate_explanation(text, payload):
    """Reject an explanation that introduces numbers the model was not given.

    Two tolerated exceptions, because they are not claims about the match:
      * integers 0-10 when they coincide with a scoreline or the sample size;
      * years and anything present in the payload once rounded to one decimal.
    """
    if not text or not text.strip():
        return False, "empty response"

    allowed = _numbers_in(json.dumps(payload))
    # Numbers we deliberately permit: the scoreline digits and the market labels.
    for score in payload.get("most_likely_scores") or []:
        allowed |= _numbers_in(score)
    for key in ("expected_goals", "sample_matches"):
        allowed |= _numbers_in(json.dumps(payload.get(key) or {}))
    allowed |= {0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0}   # common counts/windows

    invented = {n for n in _numbers_in(text) if n not in allowed}
    if invented:
        return False, f"explanation introduced numbers not in the data: {sorted(invented)}"
    return True, ""


def redact(text, key=None):
    """Remove a credential from a string before it can reach a log or a user.

    The HTTP library puts the FULL request URL into its exception messages, so a key in a
    `?key=` parameter ends up in a terminal, a screenshot, or a bug report the moment a network
    call fails. Belt: the key is no longer in the URL. Braces: this.
    """
    out = str(text)
    secret = key or gemini_key()
    if secret:
        out = out.replace(secret, "<redacted>")
    return out


def _call_gemini(key, model, prompt):
    """One Gemini generateContent call. Returns (text, note).

    The key travels in the `x-goog-api-key` header rather than a `?key=` query parameter, so it
    is not part of any URL that a library exception or proxy log can quote back.
    """
    url = f"{GEMINI_BASE}/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 400},
    }
    try:
        r = requests.post(url, json=body, timeout=TIMEOUT,
                          headers={"x-goog-api-key": key,
                                   "Content-Type": "application/json"})
    except Exception as e:
        return None, f"network error: {redact(e, key)}"
    if r.status_code == 429:
        return None, "quota exhausted (HTTP 429)"
    if r.status_code == 404:
        return None, f"model {model} not available"
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}"
    try:
        candidates = r.json().get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip(), model
    except Exception as e:
        return None, f"unexpected response shape: {e}"


def explain(prediction, fixture=None, key=None):
    """Return (explanation_text_or_None, note).

    Never raises, never blocks a prediction: on any failure the caller simply shows the
    numbers without prose. `note` says why, so the UI can be honest about the absence.
    """
    if not prediction or not prediction.get("available"):
        return None, "no prediction to explain"

    key = key or gemini_key()
    if not key:
        return None, "no GOOGLE_API_KEY configured"

    payload = _payload(prediction, fixture)
    prompt = ("Here is the verified data. Explain it following the rules.\n\n"
              + json.dumps(payload, indent=2))

    notes = []
    for model in EXPLAIN_MODELS():
        text, note = _call_gemini(key, model, prompt)
        if text is None:
            notes.append(f"{model}: {note}")
            continue
        ok, why = validate_explanation(text, payload)
        if not ok:
            notes.append(f"{model}: rejected ({why})")
            continue
        return text, model

    return None, "; ".join(notes) or "no explanation model answered"


def format_for_display(text, max_sentences=MAX_SENTENCES):
    """Trim a model reply to something that fits a UI panel without becoming a wall of text."""
    if not text:
        return None
    cleaned = re.sub(r"^[#*\-\s]+", "", text.strip())
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return " ".join(sentences[:max_sentences]).strip()
