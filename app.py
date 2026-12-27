"""
app.py - the Streamlit interface of IszyPred.
=============================================

WHAT CHANGED, AND WHY IT MATTERS
-------------------------------
In the previous version this file's data came from an LLM. A model was asked "when do
Arsenal play?" and its answer - right or wrong - became the fixture, the form and the
result. That is why a match could show a confident scoreline next to a team nobody had
verified anything about.

Now the order is fixed:

    API-Football  ->  canonical SQLite store  ->  deterministic features  ->  Poisson model
                                                                                  |
                                                                    optional Gemini prose

Every number on the page comes from the first four boxes. Gemini appears only at the end,
in its own labelled panel, and it is given the finished numbers read-only. If Gemini is
unavailable, missing, rate-limited or hallucinating, the prediction is unaffected: it was
already final before Gemini was called.

HOW THE PAGE IS ORGANISED
-------------------------
    sidebar    data source status, quota, engine settings, store maintenance
    Match      one fixture, in full: verified data, features, probabilities, missing data
    Fixtures   a day's card with predictions - the "scan" view
    Backtest   real evaluation on stored results (log loss, Brier, calibration)
    Method     how the model works and what it does not claim
    Logs       sync history and prediction records

READING THIS FILE
-----------------
The tabs share two rendering helpers (`render_fixture_header`, `render_prediction`), so a
number is formatted in exactly one place. Nothing here computes a probability - the engine
does that. This file collects a selection, calls pipeline.py, and formats the answer.

The guiding rule, stated once and obeyed throughout: a blank is a blank. If a provider did
not publish shots, the shots row says so. It is never filled with a league average and it
is never quietly dropped.
"""

from __future__ import annotations

import csv
import io
from datetime import date, datetime, timedelta, timezone

import streamlit as st

import backtest
import canonical
import features
import markets as market_registry
import pipeline
import predictor
import provider_apifootball as provider
import validation
import config
from explain import gemini_key

st.set_page_config(page_title="IszyPred", page_icon="⚽", layout="wide")

# ---------- small presentation helpers ----------

def pct(value, digits=1):
    """Format a probability as a percentage, or an em dash when it does not exist."""
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def num(value, digits=2, suffix=""):
    """Format a number, or an em dash when it is None.

    The em dash is the whole point. A missing value printed as 0.00 is a lie; a missing
    value printed as "—" is information.
    """
    return "—" if value is None else f"{value:.{digits}f}{suffix}"


def kickoff_both(kickoff_utc):
    """Return (UTC string, Lagos string). Lagos is UTC+1 with no daylight saving."""
    if not kickoff_utc:
        return "—", "—"
    try:
        dt = datetime.fromisoformat(str(kickoff_utc).replace("Z", "+00:00"))
    except ValueError:
        return str(kickoff_utc), "—"
    lagos = dt.astimezone(timezone(timedelta(hours=1)))
    return dt.strftime("%Y-%m-%d %H:%M"), lagos.strftime("%a %d %b, %H:%M")


def relative_age(timestamp):
    """'4 minutes ago' - the honest way to show how fresh a record is."""
    if not timestamp:
        return "unknown"
    try:
        then = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    except ValueError:
        return str(timestamp)
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    seconds = (datetime.now(timezone.utc) - then).total_seconds()
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{int(seconds // 60)} minutes ago"
    if seconds < 172800:
        return f"{int(seconds // 3600)} hours ago"
    return f"{int(seconds // 86400)} days ago"


def form_badges(form_string):
    """Turn 'WLWDW' into coloured win/draw/loss badges, newest result first."""
    if not form_string:
        return "—"
    colours = {"W": "🟩", "D": "🟨", "L": "🟥"}
    return " ".join(colours.get(ch, "⬜") for ch in form_string)


# ---------- sidebar: connections, quota, settings ----------

with st.sidebar:
    st.header("Data source")

    configured = provider.api_key() is not None
    if configured:
        st.success("API-Football: connected")
    else:
        st.error("API-Football: no key")
        st.caption("Add `API_FOOTBALL_KEY` to Streamlit secrets (or the environment). "
                   "Without it there are no fixtures, and therefore no predictions - "
                   "the app will not make them up.")

    status, status_reason = provider.status()
    quota = provider.quota_status()
    if status:
        sub = (status.get("subscription") or {})
        st.caption(f"Plan: **{sub.get('plan', 'unknown')}** · "
                   f"active: {sub.get('active', '?')}")
    elif configured:
        # A status failure is itself useful information: it usually means the key is wrong.
        st.warning(f"Provider status unavailable: {status_reason}")

    remaining = quota.get("requests_remaining")
    limit_day = quota.get("limit_day")
    if remaining is not None and limit_day:
        used_frac = 1 - (remaining / max(limit_day, 1))
        st.progress(min(max(used_frac, 0.0), 1.0),
                    text=f"Daily quota: {remaining} of {limit_day} requests left")
    elif limit_day:
        st.caption(f"Daily quota: {limit_day} requests")

    # The provider publishes a per-minute allowance as well as a daily one, and the docs
    # warn that exceeding it can get a key blocked by their firewall - so it is shown
    # rather than left for the user to discover the hard way.
    if quota.get("remaining_minute") is not None and quota.get("limit_minute"):
        st.caption(f"Per-minute: {quota['remaining_minute']} of {quota['limit_minute']} left")
    st.caption(f"Requests counted this session: {quota.get('requests_today', 0)}")

    if st.button("Test the connection", width="stretch"):
        with st.spinner("Calling the provider..."):
            detail, why = provider.status()
            if detail:
                st.success("API-Football answered. The key works.")
                with st.expander("Raw status"):
                    st.json(detail)
            else:
                st.warning(f"No answer: {why}")

    st.divider()
    st.header("Engine")

    window = st.select_slider(
        "Matches in the form window",
        options=list(features.SUPPORTED_WINDOWS),
        value=features.DEFAULT_WINDOW,
        help="How many recent matches feed the model. A short window reacts quickly but is "
             "noisy; the model automatically shrinks small samples toward the league average.",
    )
    st.caption(f"Model **{predictor.MODEL_VERSION}** · shrinkage prior "
               f"{predictor.PRIOR_MATCHES:.0f} matches")

    want_explanation = st.toggle(
        "Add an AI-written summary",
        value=False,
        help="Adds a few sentences of prose under the numbers. It cannot change them: the "
             "prediction is final before the model is called. Off by default.",
    )
    if want_explanation:
        # Say WHERE the key came from, because "not configured" plus a key the user is sure they
        # set is the most common support question this app can have. config.describe() reports
        # presence and source and never the value.
        _cfg = config.describe()
        if _cfg["gemini_key_present"]:
            st.caption(f"Gemini key: found ({_cfg['gemini_key_source']}) · "
                       f"{_cfg['models_configured']} model(s) configured")
        else:
            st.caption("Gemini key: not configured - summaries will simply be skipped. "
                       "Predictions do not need it.")

    st.divider()
    with st.expander("Store maintenance"):
        info = canonical.summary()
        st.caption(f"Fixtures stored: **{info.get('fixtures', 0)}** · "
                   f"statistics rows: **{info.get('stats', 0)}** · "
                   f"last sync: {relative_age(info.get('last_sync'))}")
        if st.button("Show conflicting records", width="stretch"):
            conflicts = canonical.conflicts()
            if conflicts:
                st.warning(f"{len(conflicts)} fixture(s) flagged for review. These are "
                           f"excluded from predictions until resolved.")
                st.dataframe(conflicts, width="stretch", hide_index=True)
            else:
                st.success("No conflicting records.")
        st.caption("Database: `iszyodds.db` (local file, excluded from git)")

    st.divider()
    st.caption("For questions or feedback, contact me on WhatsApp: [+2348109286196](https://wa.me/2348109286196)")

st.title("⚽ IszyPred")
st.caption("Predictions computed from verified match statistics. No model invents a "
           "fixture, a result or a probability.")

tab_pick, tab_day, tab_backtest, tab_method, tab_logs = st.tabs(
    ["Match", "Day card", "Backtest", "Method", "Logs"]
)


# ---------- shared rendering ----------

def render_fixture_header(fixture):
    """The verified-data block: what the provider says, and how old that statement is."""
    home, away = fixture.get("home_team"), fixture.get("away_team")
    st.subheader(f"{home} vs {away}")

    utc, lagos = kickoff_both(fixture.get("kickoff_utc"))
    status = fixture.get("status") or "unknown"
    badge = {"scheduled": "🕒 scheduled", "live": "🔴 in play", "finished": "✅ finished",
             "postponed": "⏸️ postponed", "cancelled": "❌ cancelled"}.get(status, status)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kickoff (UTC)", utc)
    c2.metric("Kickoff (Lagos)", lagos)
    c3.metric("Status", badge)
    c4.metric("Last updated", relative_age(fixture.get("updated_at")))

    st.caption(f"{fixture.get('league_name') or 'Unknown competition'}"
               f" · season {fixture.get('season') or '—'}"
               f" · fixture id **{fixture.get('provider_fixture_id')}**"
               f" · source: **{fixture.get('provider', 'api-football')}**"
               + (f" · venue {fixture['venue']}" if fixture.get("venue") else ""))

    if fixture.get("suspended"):
        st.error(f"⚠️ This record is flagged: {fixture.get('conflict_note') or 'conflicting provider data'}. "
                 f"No prediction is produced while it is flagged.")


def render_team_panel(label, feat, side_name):
    """One team's calculated features, with missing data named rather than hidden."""
    st.markdown(f"**{label}: {side_name}**")
    if not feat or not feat.get("available"):
        st.error(f"No usable history for {side_name}. "
                 f"{(feat or {}).get('reason', '')}")
        return

    windows_note = feat.get("note")
    cols = st.columns(4)
    cols[0].metric("Matches used", f"{feat.get('n', 0)}")
    cols[1].metric("Form", feat.get("form") or "—")
    cols[2].metric("Goals for", num(feat.get("goals_for_per_game"), 2, " /game"))
    cols[3].metric("Goals against", num(feat.get("goals_against_per_game"), 2, " /game"))

    cols = st.columns(4)
    cols[0].metric("Points / game", num(feat.get("points_per_game"), 2))
    cols[1].metric("Shots / game",
                   num(feat.get("shots_per_game"), 1),
                   help=f"From {feat.get('n_shots', 0)} match(es) with published shot data")
    cols[2].metric("On target", num(feat.get("shots_on_target_per_game"), 1))
    cols[3].metric("Conversion", num(feat.get("conversion_pct"), 1, "%"),
                   help="Goals per shot on target")

    st.caption(f"Form: {form_badges(feat.get('form'))}  ·  "
               f"weighted by recency (most recent match counts most)")

    # The honest-reporting section: what the provider did not give us.
    gaps = []
    if feat.get("n_shots", 0) < feat.get("n", 0):
        gaps.append(f"shot data for only {feat.get('n_shots', 0)} of {feat.get('n', 0)} matches")
    if not feat.get("has_defensive_detail"):
        gaps.append("no tackles/interceptions published")
    if not gaps:
        st.success("Complete: every statistic needed by the model is available.")
    else:
        st.warning("Partial data — " + "; ".join(gaps) +
                   ". Averages use only the matches that have it, so nothing is estimated.")
    if windows_note:
        st.caption(windows_note)


def _calibration_word(status):
    """A short, honest word for the calibration state."""
    return {
        "CALIBRATED": "Checked",
        "OVER_CONFIDENT": "Too high",
        "UNDER_CONFIDENT": "Too low",
        "MIXED": "Uneven",
        "INSUFFICIENT": "Too few results",
        "UNKNOWN": "Not measured",
    }.get(status, "Not measured")


# The four readiness states, as a reader should see them. Keyed off the registry rather than
# spelling the vocabulary out again here - a second copy is a second thing to keep in step.
STATE_MARKS = {
    market_registry.READY: "✅ ready",
    market_registry.LIMITED: "🟡 limited (partial data)",
    market_registry.INSUFFICIENT_DATA: "⏳ not enough data yet",
    market_registry.UNAVAILABLE: "⛔ unavailable",
}

# What to do about the fixture as a whole, which is the question a refused match leaves open.
# The distinction is the point of Stage 7: one of these has an expiry and the other does not.
MATCH_STATE_ADVICE = {
    market_registry.READY: "Every market whose evidence is sufficient also has a model behind it.",
    market_registry.LIMITED: "These probabilities are computed on incomplete inputs. The detail "
                     "column names what is missing.",
    market_registry.INSUFFICIENT_DATA: "More matches will fix this. The detail column says how many "
                               "for each market that is waiting on the calendar.",
    market_registry.UNAVAILABLE: "This is not a shortage of history - the source does not publish the "
                         "figures these markets need, so waiting will not change it.",
}


def render_coverage(prediction):
    """The per-market evidence table: four states, and evidence kept apart from issuance.

    Shown for a refused fixture as well as a published one. That is the whole point of the
    four-state vocabulary: when the engine declines, "no prediction" is true and useless, and
    the user needs to know WHICH of the two things went wrong - thin data, or data that does
    not exist. Refusals are the common case, so they are the case this table must serve.
    """
    readiness = (prediction or {}).get("market_readiness") or {}
    if not readiness:
        return
    st.markdown("##### Market coverage")
    st.caption("Each market is judged on its own evidence. An unavailable market does "
               "not suppress the others.")
    rows_m = []
    for name, m in readiness.items():
        # Two different facts, shown as two columns. The evidence can be sufficient for a
        # market the engine has no model for - in which case nothing is published, and
        # saying only "ready" would promise a number the user then cannot find.
        issued = m.get("issued")
        if issued is None:
            issued = name in getattr(market_registry, "ISSUED", ())
        if issued:
            shown = "published"
        elif m.get("state") in market_registry.USABLE_STATES:
            shown = "no model yet"
        else:
            shown = "—"
        rows_m.append({
            "Market": m.get("label", name),
            "Evidence": STATE_MARKS.get(m.get("state"), m.get("state")),
            "Probability": shown,
            "Detail": m.get("reason", ""),
        })
    st.dataframe(rows_m, width="stretch", hide_index=True)
    n_published = len((prediction or {}).get("markets_issued")
                      if (prediction or {}).get("markets_issued") is not None
                      else [m for m in (prediction or {}).get("markets_ready") or []])
    if n_published < len(readiness):
        st.caption(f"{n_published} market(s) publish a probability. The other "
                   f"{len(readiness) - n_published} are assessed for evidence only - "
                   f"the engine has no model for them yet, so no number is shown rather "
                   f"than an invented one.")


def render_prediction(result, fixture):
    """The model output block: probabilities, scorelines, data quality, and the caveats."""
    prediction = result.get("prediction")
    if not prediction or not prediction.get("available"):
        st.warning(f"No prediction for this match. **{(prediction or {}).get('reason') or result.get('reason')}**")
        st.caption("This is deliberate. A probability built from too little data would look "
                   "like information while being noise, so the engine declines instead.")
        # The refusal is where the four states earn their keep: they say whether to come
        # back later or to stop waiting. Printing only the reason sentence above was the
        # reason the distinction never reached a user.
        match_state = (prediction or {}).get("match_state")
        if match_state:
            st.markdown(f"**What this means:** `{match_state}` - "
                        f"{MATCH_STATE_ADVICE.get(match_state, '')}")
        render_coverage(prediction)
        return

    probs = prediction["probabilities"]
    xg = prediction.get("expected_goals") or {}
    completeness = prediction.get("completeness") or {}
    # Named for what it measures. The value describes how much input data was present, and
    # the variable name now says so instead of implying a claim about the outcome.
    data_quality_level = prediction.get("data_quality_level") or prediction.get("confidence")

    # --- headline ---
    st.markdown("#### Model output")
    head = st.columns(3)
    head[0].metric("Home win", pct(probs.get("home_win")))
    head[1].metric("Draw", pct(probs.get("draw")))
    head[2].metric("Away win", pct(probs.get("away_win")))

    st.caption(f"Expected goals: **{fixture.get('home_team')} {num(xg.get('home'))}** – "
               f"**{num(xg.get('away'))} {fixture.get('away_team')}** "
               f"(total {num(xg.get('total'))})")

    # --- markets ---
    st.markdown("##### Markets")
    rows = [
        ("Total goals over 1.5", probs.get("over_1.5"), probs.get("under_1.5")),
        ("Total goals over 2.5", probs.get("over_2.5"), probs.get("under_2.5")),
        ("Total goals over 3.5", probs.get("over_3.5"), probs.get("under_3.5")),
        ("Both teams to score", probs.get("btts_yes"), probs.get("btts_no")),
    ]
    table = [{"Market": name, "Yes / Over": pct(yes), "No / Under": pct(no)}
             for name, yes, no in rows]
    st.dataframe(table, width="stretch", hide_index=True)

    # Double chance is not a yes/no pair - three overlapping outcomes cover two of the
    # three results, so they add to 200%, not 100%. Presented on its own row to avoid
    # implying a complement that does not exist.
    dc = st.columns(3)
    dc[0].metric("Double chance 1X", pct(probs.get("double_chance_1x")))
    dc[1].metric("Double chance 12", pct(probs.get("double_chance_12")))
    dc[2].metric("Double chance X2", pct(probs.get("double_chance_x2")))

    # --- market coverage ---
    render_coverage(prediction)

    # --- the five things that must not be merged ---
    outlook_payload = prediction.get("outlook") or {}
    if outlook_payload and not outlook_payload.get("error"):
        unc = outlook_payload.get("model_uncertainty") or {}
        dis = outlook_payload.get("disagreement") or {}
        ready = outlook_payload.get("readiness") or {}
        cal_status = (outlook_payload.get("calibration") or {}).get("status")

        cols = st.columns(4)
        cols[0].metric("Model ambiguity",
                       (unc.get("level") or "-").capitalize(),
                       help="How undecided the model is about this match. Separate from "
                            "how good the data is.")
        cols[1].metric("Models agree",
                       (dis.get("level") or "n/a").capitalize(),
                       help="How close the independent models are to each other.")
        cols[2].metric("Markets published",
                       f"{ready.get('markets_ready', 0)}/{ready.get('markets_total', 0)}",
                       help="Markets with a published probability, out of all nine markets "
                            "the engine assesses. Markets the evidence supports but no model "
                            "computes are not counted as available.")
        cols[3].metric("Calibration",
                       _calibration_word(cal_status),
                       help="Whether a stated probability has matched how often it actually "
                            "happened, measured on past results.")

        with st.expander("What each of these means"):
            st.markdown(
                "**Probability** is the chance of each result. **Data quality** is how much "
                "evidence sits behind it. **Model ambiguity** is how undecided the model is "
                "about this particular match. **Agreement** is how far the independent "
                "models are from each other. **Calibration** is whether a stated "
                "probability has actually happened that often."
            )
            st.caption("These are kept separate on purpose. A high probability from thin "
                       "data, or a confident-looking number where the models disagree "
                       "badly, are different problems and are shown as such.")

    # --- where the numbers came from ---
    evidence_payload = prediction.get("evidence") or {}
    if evidence_payload.get("observations"):
        with st.expander("Where these numbers come from", expanded=False):
            summary = evidence_payload.get("summary") or {}
            verified = summary.get("verified", 0)
            total = summary.get("total", 0)
            if total:
                st.markdown(
                    f"**{verified} of {total} inputs are published or calculated from "
                    f"published figures.** The rest are estimated or unavailable, and each "
                    f"is labelled below."
                )

            class_labels = {
                "VERIFIED_DIRECT": "Published by the source",
                "VERIFIED_DERIVED": "Calculated from published figures",
                "ESTIMATED": "Estimated by this model",
                "UNAVAILABLE": "Not available",
                "CONFLICTED": "Sources disagree",
            }
            marks = {
                "VERIFIED_DIRECT": "✅",
                "VERIFIED_DERIVED": "✅",
                "ESTIMATED": "◐",
                "UNAVAILABLE": "—",
                "CONFLICTED": "⚠️",
            }
            rows_e = []
            for name, obs in sorted(evidence_payload["observations"].items()):
                cls = obs.get("evidence_class")
                pretty = name.replace("home.", "Home ").replace("away.", "Away ")
                pretty = pretty.replace("baseline.", "League ")
                pretty = pretty.replace("_", " ")
                rows_e.append({
                    "Input": pretty.strip().capitalize(),
                    "Status": f"{marks.get(cls, '')} {class_labels.get(cls, cls)}",
                    "Detail": obs.get("note") or "",
                })
            if rows_e:
                st.dataframe(rows_e, width="stretch", hide_index=True)

            conflicts = evidence_payload.get("conflicts") or []
            if conflicts:
                st.markdown("##### Conflicting figures")
                st.caption("These sources disagree and are not resolved automatically. "
                           "No prediction is made from a disputed value.")
                for c in conflicts:
                    options = ", ".join(
                        f"{x.get('provider') or 'unknown'}: {x.get('value')}"
                        for x in (c.get("candidates") or []) if isinstance(x, dict))
                    st.markdown(f"- **{c.get('field')}** — {options}")

    # --- how the models compare ---
    # Every model is shown with its own answer. The headline numbers above are the model the
    # backtest currently favours; the others are here because a single number hides the fact
    # that independent methods can reasonably disagree about a fixture.
    model_payload = prediction.get("models") or {}
    if model_payload:
        with st.expander("Model comparison", expanded=False):
            friendly = {
                "poisson": "Poisson (goals)",
                "dixon_coles": "Dixon-Coles (low scores)",
                "elo": "Elo (results only)",
                "baseline": "League baseline",
            }
            comp = []
            for name, m in model_payload.items():
                mp = m.get("probabilities") or {}
                if not all(k in mp for k in ("home_win", "draw", "away_win")):
                    continue
                comp.append({
                    "Model": friendly.get(name, name),
                    "Home %": round(mp["home_win"] * 100, 1),
                    "Draw %": round(mp["draw"] * 100, 1),
                    "Away %": round(mp["away_win"] * 100, 1),
                })
            if comp:
                st.dataframe(comp, width="stretch", hide_index=True)

            spread = prediction.get("disagreement") or {}
            if spread.get("available"):
                level = spread.get("level")
                worst = spread.get("max_spread") or 0.0
                st.markdown(
                    f"Agreement: **{level}** - the models are up to "
                    f"{worst * 100:.1f} points apart on the most contested outcome."
                )
                if level == "high":
                    st.caption("Treat this fixture with caution: independent methods reach "
                               "noticeably different conclusions here.")
            abstained = prediction.get("models_abstained") or {}
            for name, reason in abstained.items():
                st.caption(f"{friendly.get(name, name)} did not run: {reason}")

    # --- scorelines ---
    left, right = st.columns([3, 2])
    with left:
        st.markdown("##### Most likely scorelines")
        scores = prediction.get("scorelines") or []
        st.dataframe([{"Scoreline": s["score"], "Probability": pct(s["probability"])}
                      for s in scores[:6]], width="stretch", hide_index=True)
    with right:
        # Headed "Data quality", not "Confidence". The value below has always measured how
        # much input data was present; calling it confidence invited reading it as a claim
        # about the outcome, and the two are different questions.
        outlook = prediction.get("outlook") or {}
        quality = outlook.get("data_quality") or {}
        st.markdown("##### Data quality")
        st.metric("Inputs present", f"{completeness.get('percent', 0):.0f}%")
        quality_level = quality.get("level") or data_quality_level
        st.caption(f"How well documented: **{quality_level}**")
        missing = completeness.get("missing") or []
        if missing:
            st.warning("Missing inputs: " + ", ".join(missing))
        else:
            st.success("All inputs present.")
        if (quality.get("conflicted_inputs") or 0) > 0:
            st.warning(f"{quality['conflicted_inputs']} input(s) are disputed between "
                       f"sources and are not used.")
        st.caption("This describes the evidence behind the numbers, not the outcome. A 60% "
                   "favourite still loses four times in ten.")

    # --- how the number was reached ---
    with st.expander("How this was calculated"):
        if prediction.get("notes") and any(prediction["notes"]):
            for note in prediction["notes"]:
                if note:
                    st.write(f"• {note}")
        baseline = (result.get("features") or {}).get("league_baseline") or {}
        if baseline.get("available"):
            st.caption(f"League baseline: {baseline['matches']} matches, "
                       f"{num(baseline.get('home_goals_avg'))} home goals and "
                       f"{num(baseline.get('away_goals_avg'))} away goals per game.")

    # --- AI explanation, clearly separated and clearly optional ---
    if want_explanation:
        st.markdown("##### AI summary")
        text = result.get("explanation")
        if text:
            st.info(text)
            st.caption(f"Written by {result.get('explanation_note', 'Gemini')} from the numbers "
                       f"above. It is prose, not analysis - the probabilities were computed "
                       f"before it ran and are unchanged by it.")
        else:
            st.caption(f"No summary. {result.get('explanation_note') or 'not requested'} "
                       f"The prediction above does not depend on it.")

    # --- the snapshot: what was recorded, and can it be reproduced? ---
    snap_status = result.get("snapshot_status")
    if snap_status:
        with st.expander("Prediction record"):
            marks = {
                "created": ("Recorded", "This prediction has been stored and cannot be "
                                        "changed afterwards."),
                "existing": ("Already recorded", "This exact prediction was stored earlier; "
                                                 "the stored copy is unchanged."),
                "refused": ("Not recorded", "There was no prediction to record."),
                "error": ("Not recorded", "The prediction stands, but it could not be "
                                          "written to the record."),
            }
            label, explanation = marks.get(snap_status, (snap_status, ""))
            st.markdown(f"**{label}**")
            if explanation:
                st.caption(explanation)
            fingerprint = result.get("snapshot_fingerprint")
            if fingerprint:
                st.caption(f"Record identity: `{fingerprint[:16]}…` — derived from the "
                           f"inputs and model versions, not the result.")
            repro = result.get("reproducibility") or {}
            if repro.get("status") == "MATCH":
                st.success("Re-running this prediction with the same inputs reproduced the "
                           "same numbers exactly.")
            elif repro.get("status") == "MISMATCH":
                st.warning("Re-running produced different numbers for the same inputs. The "
                           "stored record is kept as it was; this is reported, not "
                           "corrected.")
            if result.get("reproducibility_warning"):
                st.caption(result["reproducibility_warning"])

    with st.expander("Full calculation record"):
        st.json({"model_version": prediction.get("model_version"),
                 "generated_at": prediction.get("generated_at"),
                 "fixture_id": prediction.get("fixture_id"),
                 "window": prediction.get("window"),
                 "expected_goals": xg,
                 "probabilities": probs,
                 "completeness": completeness,
                 "features": prediction.get("feature_snapshot")})


def store_maintenance_and_load(fixture_list_result, day_iso=None):
    """Show a sync outcome, including the quota state that explains an empty day."""
    if not fixture_list_result.get("ok"):
        st.error(f"Could not load fixtures: {fixture_list_result.get('reason')}")
        q = fixture_list_result.get("quota") or {}
        if q.get("requests_remaining") is not None:
            st.caption(f"Quota remaining: {q['requests_remaining']} of {q.get('limit_day')}.")
        st.caption("No fixtures were invented to fill the gap. Try again later, or check the "
                   "key with 'Test the connection' in the sidebar.")
        return False
    return True


# ============================================================================
# TAB: Match - one fixture in full
# ============================================================================

with tab_pick:
    st.subheader("Pick a fixture")

    mode = st.radio("Where from", ["A date", "Fixture ID"], horizontal=True,
                    label_visibility="collapsed", key="mode")

    fixture = None
    if mode == "A date":
        col1, col2 = st.columns([1, 2])
        with col1:
            chosen = st.date_input("Date", value=date.today(), key="match_date")
        with col2:
            league_input = st.text_input(
                "League IDs (optional, comma separated)",
                placeholder="e.g. 39 for the Premier League, 140 for La Liga",
                key="league_filter")

        league_ids = None
        if league_input.strip():
            try:
                league_ids = [int(x.strip()) for x in league_input.split(",") if x.strip()]
            except ValueError:
                st.error("League IDs must be numbers, separated by commas.")
                league_ids = []

        if st.button("Load fixtures", type="primary", width="stretch"):
            with st.spinner("Fetching from API-Football..."):
                sync = pipeline.sync_day(chosen.isoformat(), league_ids=league_ids or None)
            st.session_state["loaded_day"] = chosen.isoformat()
            if not store_maintenance_and_load(sync):
                st.session_state["day_fixtures"] = []
            else:
                stored = canonical.fixtures_on(chosen.isoformat())
                st.session_state["day_fixtures"] = stored
                if stored:
                    st.success(f"{len(stored)} fixture(s) stored for {chosen.isoformat()}.")
                else:
                    st.info(f"The provider returned no fixtures for {chosen.isoformat()}.")

        day_fixtures = st.session_state.get("day_fixtures") or []
        if day_fixtures:
            labels = {f["provider_fixture_id"]:
                      f"{f['home_team']} vs {f['away_team']} — {f.get('league_name') or ''} — "
                      f"{kickoff_both(f.get('kickoff_utc'))[0]} UTC"
                      for f in day_fixtures}
            picked = st.selectbox("Fixture", list(labels), format_func=lambda k: labels[k],
                                  key="fixture_pick")
            fixture = next(f for f in day_fixtures if f["provider_fixture_id"] == picked)
    else:
        fid = st.text_input("API-Football fixture ID", key="fid_input")
        if st.button("Load fixture", type="primary", width="stretch") and fid.strip():
            with st.spinner("Fetching..."):
                fetched, reason = pipeline.refresh_fixture(fid.strip())
            if fetched is None:
                # The provider could not be reached. A copy we already hold is still real
                # data, so it is shown - labelled, with its age - rather than pretending the
                # fixture does not exist. What we will not do is invent one.
                stored = canonical.get_fixture(fid.strip())
                if stored:
                    st.warning(f"Could not refresh from the provider ({reason}). "
                               f"Showing the stored copy, last updated "
                               f"{relative_age(stored.get('last_synced'))}.")
                    fetched = stored
                else:
                    st.error(f"Fixture {fid} not found: {reason}")
                    st.caption("A fixture is only shown when the provider confirms it exists.")
            if fetched is not None:
                st.session_state["single_fixture"] = fetched
        fixture = st.session_state.get("single_fixture")

    if fixture:
        st.divider()
        render_fixture_header(fixture)
        st.divider()

        if st.button("Run prediction", type="primary", width="stretch", key="run_predict"):
            with st.spinner("Checking history, then computing..."):
                # First make sure the inputs exist; only then compute. Predicting a match
                # whose history was never fetched would report "insufficient data" for a
                # reason that is really a scheduling mistake.
                ensured = pipeline.ensure_history(fixture, window=window)
                st.session_state["ensured"] = ensured
                result = pipeline.predict_fixture(
                    fixture["provider_fixture_id"], window=window, refresh=False,
                    with_explanation=want_explanation)
            st.session_state["result"] = result

            # Show what the history fill actually did - useful, and it explains quota use.
            fetched = sum(v.get("stats_fetched", 0) for k, v in (ensured or {}).items()
                          if isinstance(v, dict))
            with st.expander("Data preparation", expanded=False):
                st.json(ensured)
                st.caption(f"Statistics fetched this run: {fetched}. "
                           f"Cached requests are not repeated, so a second run costs nothing.")

        result = st.session_state.get("result")
        if result and result.get("fixture", {}).get("provider_fixture_id") == fixture["provider_fixture_id"]:
            if result.get("stale"):
                st.warning(f"Showing stored data: the refresh failed ({result['stale']}). "
                           f"Kickoff time may be out of date.")

            # ---- calculated features ----
            st.markdown("### Calculated form")
            st.caption(f"Computed from stored results before kickoff, weighted by recency. "
                       f"Window: {result.get('prediction', {}).get('window', window) if result.get('prediction') else window} matches.")
            left, right = st.columns(2)
            feat = result.get("features") or {}
            with left:
                render_team_panel("Home", feat.get("home"), fixture.get("home_team"))
            with right:
                render_team_panel("Away", feat.get("away"), fixture.get("away_team"))

            st.divider()
            render_prediction(result, fixture)
    else:
        st.info("Choose a date and press **Load fixtures**, or enter a fixture ID. "
                "Everything shown afterwards comes from the provider, never from a guess.")


# ============================================================================
# TAB: Day card - a whole day, each match on its own merits
# ============================================================================

with tab_day:
    st.subheader("A day's fixtures")
    st.caption("Every fixture is attempted separately. One team with thin data does not "
               "remove the match from the list - it gets a stated reason instead.")

    col1, col2 = st.columns([1, 3])
    with col1:
        day = st.date_input("Date", value=date.today() + timedelta(days=1), key="day_date")
    with col2:
        limit = st.slider("Maximum fixtures", 3, 30, 10, key="day_limit")

    if st.button("Build card", type="primary", width="stretch", key="build_card"):
        with st.spinner("Fetching fixtures and preparing data..."):
            sync = pipeline.sync_day(day.isoformat())
            results = []
            fixtures = canonical.fixtures_on(day.isoformat())
            usable = sync.get("ok")
            if not usable and fixtures:
                # The provider is unreachable, but this date was loaded before. Stored
                # fixtures are real data, so keep working from them - labelled, not hidden.
                usable = True
                st.warning(f"Could not refresh from the provider ({sync.get('reason')}). "
                           f"Working from {len(fixtures)} previously stored fixture(s); "
                           f"kickoff times may have changed since.")
            if not usable:
                store_maintenance_and_load(sync)
            if usable:
                upcoming, refused = validation.filter_predictable(fixtures)
                upcoming = upcoming[:limit]
                if refused:
                    # Named, not hidden: a match nobody can predict is still information.
                    st.caption(f"{len(refused)} fixture(s) on this date cannot be predicted: "
                               + "; ".join(f"{f['home_team']} vs {f['away_team']} "
                                           f"({f['refusal']})" for f in refused[:3])
                               + ("…" if len(refused) > 3 else ""))
                if not upcoming:
                    st.info(f"No upcoming fixtures stored for {day.isoformat()}. "
                            f"{len(fixtures)} record(s) exist, none still to be played.")
                # A day card costs real quota, so the spend is shown rather than discovered
                # later as an unexplained HTTP 429. The acquisition layer reports exactly how
                # many requests it made; nothing here estimates.
                progress = st.progress(0.0, text="Preparing history...")
                requests_spent = 0
                ready_count = 0
                for i, fx in enumerate(upcoming):
                    progress.progress((i + 1) / max(len(upcoming), 1),
                                      text=f"Preparing {fx['home_team']} vs {fx['away_team']} "
                                           f"({i + 1}/{len(upcoming)})")
                    prep = pipeline.ensure_history(fx, window=window)
                    requests_spent += prep.get("requests", 0)
                    ready_count += 1 if prep.get("ready") else 0
                    results.append(pipeline.predict_fixture(
                        fx["provider_fixture_id"], window=window, refresh=False,
                        with_explanation=False))
                progress.empty()
                st.session_state["card"] = results
                st.session_state["card_spend"] = {
                    "fixtures": len(upcoming),
                    "requests": requests_spent,
                    "ready": ready_count,
                }

    card = st.session_state.get("card")
    if card is not None:
        predicted = sum(1 for r in card if r.get("ok"))
        spend = st.session_state.get("card_spend") or {}
        line = f"{predicted} of {len(card)} fixture(s) predicted · model {predictor.MODEL_VERSION}"
        if spend:
            line += (f" · {spend.get('requests', 0)} API request(s) for "
                     f"{spend.get('fixtures', 0)} fixture(s)")
        st.caption(line)
        if spend and spend.get("ready", 0) < spend.get("fixtures", 0):
            # Say why a card is short rather than leaving the user to guess. The usual cause
            # is a league with too few finished matches stored for a scoring baseline.
            st.info(f"{spend['fixtures'] - spend['ready']} fixture(s) still lack complete "
                    f"evidence after preparation. Building the card again on the same date "
                    f"is nearly free: statistics already stored are never re-requested.")

        if not card:
            st.info("Nothing to show yet.")

        # Sort: predictions first (highest home-win probability), then refusals.
        def sort_key(r):
            p = (r.get("prediction") or {}).get("probabilities") or {}
            return (1 if r.get("ok") else 0, p.get("home_win", 0))

        for r in sorted(card, key=sort_key, reverse=True):
            fx = r.get("fixture") or {}
            title = (f"{fx.get('home_team')} vs {fx.get('away_team')} — "
                     f"{fx.get('league_name') or ''} — {kickoff_both(fx.get('kickoff_utc'))[0]} UTC")
            pred = r.get("prediction") or {}
            if r.get("ok") and pred.get("available"):
                p = pred["probabilities"]
                summary = (f"1X2 {pct(p.get('home_win'), 0)} / {pct(p.get('draw'), 0)} / "
                           f"{pct(p.get('away_win'), 0)}")
                n_ready = len(pred.get("markets_ready") or [])
                n_all = len(pred.get("market_readiness") or {}) or n_ready
                if n_ready < n_all:
                    # Partial coverage is the normal case, so it is stated as a fact rather
                    # than hidden behind a warning colour.
                    summary += f" · {n_ready}/{n_all} markets"
            else:
                summary = "no prediction"

            with st.expander(f"{title} · {summary}", expanded=(r is card[0])):
                render_prediction(r, fx)

        # Export, so a card can be kept or reviewed later.
        if card:
            buffer = io.StringIO()
            writer = csv.writer(buffer)
            writer.writerow(["fixture_id", "home", "away", "league", "kickoff_utc",
                             "home_win", "draw", "away_win", "over_2.5", "btts_yes",
                             "data_quality_level", "completeness", "predicted", "reason"])
            for r in card:
                fx = r.get("fixture") or {}
                p = (r.get("prediction") or {}).get("probabilities") or {}
                writer.writerow([
                    fx.get("provider_fixture_id"), fx.get("home_team"), fx.get("away_team"),
                    fx.get("league_name"), fx.get("kickoff_utc"),
                    p.get("home_win"), p.get("draw"), p.get("away_win"),
                    p.get("over_2.5"), p.get("btts_yes"),
                    ((r.get("prediction") or {}).get("data_quality_level")
                     or (r.get("prediction") or {}).get("confidence")),
                    ((r.get("prediction") or {}).get("completeness") or {}).get("percent"),
                    r.get("ok"), r.get("reason"),
                ])
            st.download_button("Download this card as CSV", buffer.getvalue(),
                               file_name=f"iszyodds_card_{day.isoformat()}.csv",
                               mime="text/csv", width="stretch")


# ============================================================================
# TAB: Backtest - real evaluation, no invented numbers
# ============================================================================

with tab_backtest:
    st.subheader("Backtest")
    st.caption("Every prediction on this page is made using only matches that finished "
               "before its own kickoff, then scored against the real result. A number is "
               "printed here only when this script produced it.")

    # ---- stocking the store ----
    # A backtest scores what is in the store and never calls the provider, so on a fresh
    # install there is nothing to score. Asking the user to feed it a day at a time was the
    # only route, and a season that way costs hundreds of requests against a 100/day plan.
    # One league-season is about 24, so the button exists.
    with st.expander("Load a league season first", expanded=False):
        st.caption("A backtest scores matches already in the store; it never calls the "
                   "provider itself. Loading a league-season is the cheapest way to give "
                   "it something real to score - about 24 requests for the Premier League.")
        lc1, lc2, lc3 = st.columns(3)
        with lc1:
            ingest_league = st.text_input("League ID", value="39", key="ingest_league",
                                          help="39 is the Premier League, 140 La Liga")
        with lc2:
            ingest_season = st.text_input("Season", value="2025", key="ingest_season",
                                          help="The season's starting year: 2025 is 2025/26")
        with lc3:
            ingest_budget = st.number_input("Request budget", min_value=5, max_value=200,
                                            value=40, step=5, key="ingest_budget")
        if st.button("Load season", key="run_ingest"):
            try:
                _lg, _se = int(ingest_league), int(ingest_season)
            except ValueError:
                st.error("League ID and season must be numbers.")
            else:
                with st.spinner("Fetching the league, then its statistics in batches..."):
                    _rep = pipeline.sync_league_history(_lg, _se,
                                                        budget=int(ingest_budget))
                st.session_state["ingest"] = _rep

        _ing = st.session_state.get("ingest")
        if _ing:
            if _ing.get("scoreable_stored"):
                _base = _ing.get("baseline") or {}
                st.success(
                    f"{_ing['scoreable_stored']} finished match(es) stored for league "
                    f"{_ing['league_id']} season {_ing['season']} using "
                    f"{_ing['requests']} request(s). League baseline: "
                    + (f"{_base.get('home_goals_avg')} home / {_base.get('away_goals_avg')} "
                       f"away goals per match from {_base.get('matches')} matches."
                       if _base.get("available") else "not yet usable."))
            else:
                st.warning(f"Nothing scoreable was stored. {_ing.get('reason', '')}")
            # Completeness is stated, not implied: a partial season scored as if whole is
            # the one failure mode a backtest cannot detect on its own.
            if not _ing.get("complete"):
                st.caption("This read was partial - the season spans more pages than one "
                           "call may follow, or a page failed. Re-run to continue; what is "
                           "already stored is not fetched twice.")
            for _note in _ing.get("notes") or []:
                st.caption(f"- {_note}")
            _st_stats = _ing.get("stats") or {}
            if _st_stats:
                st.caption(f"Statistics: {_st_stats.get('stored', 0)} stored, "
                           f"{_st_stats.get('cached', 0)} already held, "
                           f"{_st_stats.get('known_unavailable', 0)} known unavailable.")

    col1, col2, col3 = st.columns(3)
    with col1:
        bt_league = st.text_input("League ID filter (optional)", key="bt_league")
    with col2:
        bt_window = st.select_slider("Window", options=list(features.SUPPORTED_WINDOWS),
                                     value=features.DEFAULT_WINDOW, key="bt_window")
    with col3:
        bt_limit = st.number_input("Max matches", min_value=20, max_value=2000, value=300,
                                   step=20, key="bt_limit")

    if st.button("Run backtest", type="primary", width="stretch", key="run_bt"):
        try:
            league_id = int(bt_league) if bt_league.strip() else None
        except ValueError:
            st.error("League ID must be a number.")
            league_id = None
        with st.spinner("Evaluating stored results..."):
            report = backtest.run(league_id=league_id, window=bt_window,
                                  limit=int(bt_limit))
        st.session_state["bt"] = report

    report = st.session_state.get("bt")
    if report is None:
        st.info("Run a backtest to see measured performance. The store fills up as you use "
                "the app; a backtest needs finished matches with statistics.")
    elif not report.get("available"):
        st.warning(report.get("reason"))
        st.caption(f"{report['matches_considered']} finished match(es) in the store; "
                   f"skipped — {report['skipped']}.")
        st.markdown("**How to build up history:** use the **Day card** tab on a few recent "
                    "dates. Each run stores results and statistics, and the backtest becomes "
                    "meaningful once teams have several matches recorded. It climbs steadily "
                    "because the same data is never fetched twice.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predictions scored", report["predictions"])
        m2.metric("Accuracy", f"{report['accuracy'] * 100:.1f}%",
                  help="Three outcomes, so a coin flip scores 33.3%")
        m3.metric("Log loss", f"{report['log_loss']:.4f}",
                  delta=f"{report['log_loss'] - report['baseline_log_loss']:+.4f} vs uniform",
                  delta_color="inverse",
                  help="Lower is better. A uniform guess scores 1.0986.")
        m4.metric("Brier score", f"{report['brier']:.4f}", help="Lower is better.")

        st.markdown("##### Calibration")
        st.caption("When the model says 60%, does that happen 60% of the time? "
                   "The gap column is the answer; near zero is well calibrated.")
        st.dataframe([{"Predicted range": r["bucket"], "Matches": r["n"],
                       "Average prediction": f"{r['predicted'] * 100:.1f}%",
                       "Actually happened": f"{r['observed'] * 100:.1f}%",
                       "Gap": f"{r['gap'] * 100:+.1f}%"}
                      for r in report["calibration"]], width="stretch", hide_index=True)

        # --- per-market scoreboard (Phase 13) ---
        by_market = report.get("by_market") or {}
        if by_market:
            st.markdown("##### Per market")
            st.caption("Each market is scored only on the matches where it was actually "
                       "issued. Gap is how far the average stated probability sits from how "
                       "often the pick came in — near zero means the numbers are honest.")
            scored_rows = []
            unscored_rows = []
            for name, row in by_market.items():
                label = market_registry.MARKETS.get(name, {}).get("label", name)
                if row.get("status") == "scored":
                    scored_rows.append({
                        "Market": label,
                        "Matches": row["n"],
                        "Pick correct": f"{row['accuracy'] * 100:.1f}%",
                        "Average stated": f"{row['mean_stated'] * 100:.1f}%",
                        "Gap": f"{row['calibration_gap'] * 100:+.1f}%",
                        "Brier": f"{row['brier']:.4f}",
                    })
                else:
                    unscored_rows.append({
                        "Market": label,
                        "Why not scored": row.get("reason", row.get("status")),
                    })
            if scored_rows:
                st.dataframe(scored_rows, width="stretch", hide_index=True)
                st.caption("Brier is shown next to accuracy on purpose: double chance's three "
                           "selections add to 200%, so a high hit rate says little without "
                           "knowing what probability was claimed.")
            if unscored_rows:
                with st.expander(f"Markets not scored ({len(unscored_rows)})"):
                    st.dataframe(unscored_rows, width="stretch", hide_index=True)
                    st.caption("These are reported rather than silently omitted. A market "
                               "with no number behind it cannot be scored, and inventing a "
                               "line here would score the model against a bet nobody was "
                               "offered.")

        st.markdown("##### By outcome")
        st.dataframe([{"Actual result": k.replace("_", " "), "Matches": v["n"],
                       "Correct": v["predicted_correctly"],
                       "Mean probability given": f"{v['mean_prob_for_actual'] * 100:.1f}%"}
                      for k, v in report["by_outcome"].items()],
                     width="stretch", hide_index=True)

        st.caption(f"Model {report['model_version']} · window {report['window']} · "
                   f"generated {report['generated_at']} · skipped: {report['skipped']}")
        with st.expander("Plain-text report"):
            st.code(backtest.format_report(report), language="text")


# ============================================================================
# TAB: Method - what the model is, in plain words
# ============================================================================

with tab_method:
    st.subheader("How a prediction is made")

    st.markdown("""
**1. The fixture comes from the provider, never from a language model.**
Every match shown has an API-Football fixture ID. If the provider does not have the match,
it does not appear.

**2. It is stored once, canonically.**
Fixtures are keyed by `(provider, provider_fixture_id)`. Syncing the same day twice changes
nothing. A rescheduled kickoff is recorded as a change, with the old and new time kept. If
the provider later contradicts itself about which teams are playing, the record is flagged
and excluded from prediction rather than silently overwritten.

**3. Form is measured, not remembered.**
For each team the engine averages recent matches, giving the most recent match the most
weight. Only matches that finished before the kickoff are used - the cutoff is applied in
SQL, so no feature can see the future. Windows of 5, 6, 10 and 15 matches are supported.

**4. The model is a Poisson scoreline model.**
Attack and defence strengths are estimated relative to the league's own scoring rate, then
used to build a matrix of scoreline probabilities. Everything else - 1X2, over/under,
both-teams-to-score, double chance, correct score - is a sum over that matrix, so the
markets are mathematically consistent with each other.

**5. Small samples are shrunk, not trusted.**
A ratio built from three matches is mostly noise. Each strength estimate is pulled toward
the league average in proportion to the evidence behind it:
`k = n / (n + %d)`. Without this, the backtest measured predictions of 91%% that came true
33%% of the time.

**6. Missing data stays missing.**
If shots were never published, the shots average is blank and the model does not use it.
It is never replaced with an average, and the completeness figure tells you what was
actually available.

**7. Language models only explain.**
Gemini can write a paragraph about the finished numbers. It is shown in its own panel,
labelled, and it is optional. Every number it writes is checked against the computed payload
and the text is discarded if it introduces a statistic that was not there. Turning it off
changes nothing about the prediction.
""" % predictor.PRIOR_MATCHES)

    st.markdown("##### What this model does not claim")
    st.markdown("""
- It does not know about injuries, suspensions, weather, travel or team news unless the
  provider publishes them as match statistics. Lineups and injury endpoints exist in
  `provider_apifootball.py`, but they are not yet part of the model.
- It does not return a stake or a profit estimate. Any staking figure would need real odds
  and a measured edge, and inventing either is how prediction apps mislead people.
- Bookmaker odds, and therefore no "value bet" claim, are not used.
- Data quality describes the evidence behind the numbers, not the certainty of the outcome.
- A high probability is not a high confidence. They are reported separately, because a 70%
  favourite backed by two matches and a 70% favourite backed by a season are not the same
  claim, even though they are the same number.
""")


# ============================================================================
# TAB: Logs - what the app has done
# ============================================================================

with tab_logs:
    st.subheader("Activity")

    st.markdown("##### Sync log")
    with canonical.connect() as conn:
        sync_rows = [dict(r) for r in conn.execute(
            "SELECT * FROM sync_log ORDER BY id DESC LIMIT 100").fetchall()]
    if sync_rows:
        st.dataframe(sync_rows, width="stretch", hide_index=True)
    else:
        st.info("Nothing synced yet.")

    st.markdown("##### Fixture changes")
    st.caption("Reschedules and corrections, with the value that was replaced.")
    with canonical.connect() as conn:
        change_rows = [dict(r) for r in conn.execute(
            "SELECT * FROM fixture_changes ORDER BY id DESC LIMIT 100").fetchall()]
    if change_rows:
        st.dataframe(change_rows, width="stretch", hide_index=True)
    else:
        st.info("No changes recorded.")

    st.markdown("##### Flagged records")
    flagged = canonical.conflicts()
    if flagged:
        st.dataframe(flagged, width="stretch", hide_index=True)
    else:
        st.success("No conflicting fixtures.")

    st.caption(f"Model {predictor.MODEL_VERSION} · "
               f"provider {provider.API_BASE} · "
               f"database iszyodds.db")
