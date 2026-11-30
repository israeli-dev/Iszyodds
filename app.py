"""
app.py - the Streamlit user interface of Iszyodds.
==================================================

WHAT THIS FILE DOES
-------------------
This is the page the user sees. Streamlit turns a plain Python script into a web app: every
`st.something(...)` call draws one widget or one block of text, and the whole script reruns
top-to-bottom each time the user clicks a button or changes a widget.

Since a script reruns constantly, all the "thinking" lives elsewhere:
    v3_logic.py              -> the prediction maths and text parsing
    data_fetcher_v4_3_2.py   -> data chain (multi-model recall + open data, caches, logs)
    sources.py               -> the free open-data providers (football-data.org, TheSportsDB)
    consensus.py             -> merges independent recalls and audits them
app.py only collects input, calls those two modules, and renders the result.

THE LAYOUT
----------
    sidebar     connections (LLM keys, open-data providers), evidence panel, bankroll, cache
    tab1 Match        pick ONE match (today / manual / past / future) and predict it
    tab2 Safe matches scan a whole day, predict each match, rank the safest
    tab3 Ask          free-text box: "Arsenal vs Chelsea?", "top 5 games tomorrow"
    tab4 Backtest     predict a past date using only pre-kickoff data, then score it
    tab5 Audit        a written explanation of the methodology
    tab6 Logs         browse/download the CSVs, fill in finished results, clear the logs

HOW TO READ THIS FILE
---------------------
Start with the three shared helpers (run_prediction, show_source_msg,
render_scan_result) because every tab calls one of them. Then read the tabs in order.
"""

# Streamlit does not need most of these imports itself - they are for the helpers below and
# for the small pieces of work the UI does directly (dates, json, csv).
import re
import json
import streamlit as st
import pathlib
from datetime import date, timedelta
from v3_logic import predict_v4_3, calculate_bankroll_stake_v4_3, parse_match_query, parse_day_query, parse_count, wants_prediction, pick_from_pred, MODEL_VERSION, DataQualityError, data_confidence
from data_fetcher_v4_3_2 import (
    fetch_team_data, fetch_v4_3_stats, load_team_cache, fetch_top_5_safe_matches, DEMO_MATCHES,
    log_prediction, log_prediction_v2, log_flagged_match,
    FLAGGED_LOG, PREDICTION_LOG, PREDICTION_LOG_V2, get_secrets,
    fetch_day_fixtures, kickoff_times, update_results_in_log,
    explain_prediction, lagos_today, FINISHED_STATUSES, UPCOMING_STATUSES, get_gemini_key,
    VERIFIED_SOURCES,
)

# ---------- page setup ----------
# set_page_config must be the FIRST Streamlit call in the script; Streamlit raises an error
# otherwise. `layout="wide"` uses the full browser width, which the tables need.
st.set_page_config(page_title="Iszyodds", page_icon="⚽", layout="wide")

st.title("⚽ Iszyodds")
st.caption("Football predictions built only from verified fixture data. If a provider returns no genuine data, no prediction is made - nothing is invented to fill the gap.")

# ---------- secrets ----------
# Read the LLM keys once. Everything below reuses these variables (plus gemini_key), so
# there is a single place where keys enter the app. There is no football-site API key any
# more: the free open-data providers in sources.py need at most a free token.
_api_unused, groq_key = get_secrets()
# `with st.sidebar:` puts every widget created inside the block into the left sidebar.
# Nothing here affects the prediction maths - it only configures and reports.
with st.sidebar:
    st.header("Connections")
    # Open-data providers replace the old API-Football panel. Each one says whether it is
    # configured and what it is good for, so the user always knows what backs a "verified"
    # label. Unconfigured is not an error: the app still runs on multi-model consensus.
    try:
        from sources import providers_status
        _providers = providers_status()
    except Exception as _e:  # pragma: no cover - defensive only
        _providers = {}
        st.warning(f"Open-data providers unavailable: {_e}")
    for _pid, _pinfo in _providers.items():
        if _pinfo["configured"]:
            st.success(f"{_pinfo['name']}: ready - {_pinfo['good_for']}")
        else:
            st.info(f"{_pinfo['name']}: not configured (optional, {_pinfo['env']})")
    # "Configured" is not "working": a mistyped token and a rate-limited one look the same
    # in the list above. This button makes ONE real request so setting up a key is verifiable
    # instead of hopeful. Cached messages are bypassed on purpose.
    if st.button("🔌 Test the open-data keys", width='stretch',
                 help="Makes one small request per provider and reports the literal answer."):
        try:
            from sources import test_provider
            for _pid in _providers:
                ok, _msg = test_provider(_pid)
                (st.success if ok else st.warning)(_msg)
        except Exception as _e:
            st.error(f"Key test failed to run: {_e}")
    if groq_key:
        st.success(f"Groq LLM: connected ({groq_key[:6]}...)")
    else:
        st.warning("Groq LLM: not configured")
    gemini_key = get_gemini_key()
    if gemini_key:
        st.success(f"Gemini (Google): connected ({gemini_key[:6]}...) - an independent second source for cross-checking")
    else:
        st.info("Gemini (Google): not configured - add GOOGLE_API_KEY (AIza...) to cross-check Groq's recall")
    # v5.2.0: the local Ollama path was removed. On a hosted app localhost is the server, not
    # your machine, so the "local model" could never answer - it only added a 2-second hang on
    # every page load and a badge that was always red. Two hosted families (Groq + Gemini) do
    # the same job properly: they are genuinely independent, and they are reachable anywhere.
    if not groq_key and not gemini_key:
        st.error("No LLM key configured - the app can still use open data, but nothing can "
                 "cross-check a recalled result.")

    st.divider()

    # ---------- no user-facing mode toggle (v4.5.0) ----------
    # There is a single fixed chain, applied to every request (v5.0.0):
    #   1. open-data providers - free fixtures/results, the independent anchor
    #   2. multi-model recall  - several independent families answer the same question
    #   3. consensus audit     - agreement counts as evidence; disagreement is dropped
    #   4. nothing             - "no verified data, no prediction"
    # Fabricated random data is not part of the chain, so no switch can turn a guess into a
    # pick. What replaces the toggle is full disclosure: every result states its evidence.
    mode = "lenient"     # allow the audited LLM path alongside the open data
    lenient = True

    with st.expander("🔎 Where the data comes from", expanded=False):
        st.markdown(
            "Every pick states the evidence behind it, strongest first:\n"
            "1. **verified** - independent models recalled the result AND the free open-data "
            "provider confirms it\n"
            "2. **cross-checked** - two or more independent model families agree (no anchor "
            "available yet)\n"
            "3. **single source** - one model recalled it and nothing could confirm it; the "
            "stake is capped\n"
            "4. **disputed** - sources disagreed and nothing settled it. The match is still "
            "shown (hiding it helps nobody) at the lowest trust, with the stake capped\n"
            "5. no data at all, or a score the open data contradicts -> **no prediction** "
            "(nothing is invented)\n\n"
            "**Open-data providers:**"
        )
        for _sid, _info in VERIFIED_SOURCES.items():
            st.markdown(f"- **{_info['name']}** - {_info['good_for']} _({_info['free_tier']} free)_")
        st.caption("Configure this list in `data_fetcher_v4_3_2.py` -> `VERIFIED_SOURCES`. "
                   "Sites such as forebet.com are deliberately excluded: scraping breaks "
                   "silently, may breach their terms, and hands the number-extraction to an LLM. "
                   "No football-site API key or subscription is needed anywhere in this app.")

    bankroll = st.number_input("Bankroll ($)", min_value=10, value=1000, step=100)  # the money the stake % is taken from
    cache = load_team_cache()  # {team: id} - also used by the Ask tab
    with st.expander(f"Cached teams ({len(cache)})"):
        st.json(cache)


# ---------- the six tabs ----------
# st.tabs returns one object per tab. Using `with tab1:` later in the file fills that tab,
# which means the script structure mirrors the on-screen layout exactly.

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["🎯 Match", "🛡️ Safe matches", "💬 Ask", "🔬 Backtest", "📊 Audit", "🗂 Logs"])


def run_prediction(home, away, games_played, use_llm, fixture=None):
    """Shared fetch+predict+render. Binds the selected fixture (id, kickoff UTC/Lagos, as_of)
    to the prediction and to the v2 history log. Used by tab1 and tab3."""
    # Shared "fetch data -> predict -> log -> render" flow. Used by tab1 (Match) and
    # tab3 (Ask), so both produce identical output and identical history rows.
    #
    # `fixture` is the selected fixture dict (or None for a free-text/manual match). It is
    # what turns a prediction into a FIXTURE-BOUND prediction: id, league, kickoff in
    # UTC + Lagos time, status, and the as_of cutoff all come from it.
    # --- Stage 1: fixture binding ---
    fixture_id, league_name, kick_utc, kick_local, as_of, result = "", "", "", "", None, ""  # Stage 1 defaults
    if fixture:
        fixture_id = fixture.get("fixture_id") or ""
        league_name = fixture.get("league", "")
        kick_raw = fixture.get("kickoff") or (fixture.get("date", "") + " 00:00")
        kick_utc, kick_local = kickoff_times(kick_raw)
        as_of = fixture.get("kickoff") or None          # Stage 3: no data after kickoff
        if fixture.get("status") in FINISHED_STATUSES and fixture.get("home_goals") is not None:
            hg_, ag_ = fixture["home_goals"], fixture["away_goals"]
            result = "H" if hg_ > ag_ else ("A" if ag_ > hg_ else "D")

    with st.spinner(f"Fetching genuine data ({mode} mode, as_of={str(as_of)[:16] or 'now'})..."):
        # `st.spinner` shows a small "working..." animation while the block runs, which
        # matters here because two network fetches plus a prediction can take seconds.
        h_form, h_season, hs_src, hs_detail, hs_flag = fetch_team_data(home, "home", games_played, use_llm=use_llm, mode=mode, before=as_of)
        a_form, a_season, aw_src, aw_detail, aw_flag = fetch_team_data(away, "away", games_played, use_llm=use_llm, mode=mode, before=as_of)

        # Falsy means None or [] -> at least one side has no usable data. There is no
        # "lenient" escape hatch any more: no verified data means no prediction, and the
        # page says exactly that (with the provider's own error, so the cause is visible).
        if not h_form or not a_form:
            st.error(
                f"**No trustworthy data, so no prediction was made** (this is the intended "
                f"behaviour, not a failure).\n\n"
                f"The open-data providers were asked first, then independent models were asked "
                f"to recall the matches; the answers were not good enough to stand behind.\n\n"
                f"**{home} (home):** {hs_src}\n\n**{away} (away):** {aw_src}\n\n"
                f"Nothing was invented to fill the gap - a guess is never shown as a pick."
            )
            with st.expander("Why the data was unavailable (full audit trail)"):
                st.write(f"Home: {hs_src}")
                st.write(f"Home detail: {hs_detail}")
                st.write(f"Away: {aw_src}")
                st.write(f"Away detail: {aw_detail}")
                st.caption("Common causes: no model key, a model quota (HTTP 429), or the open-data "
                           "anchor contradicting the recall. Sources are configured in "
                           "VERIFIED_SOURCES; providers in sources.py.")
            log_flagged_match(f"{home} vs {away}" + (f" (fixture {fixture_id})" if fixture_id else ""), "both", games_played,
                              f"Home: {hs_detail} | Away: {aw_detail}", f"{hs_src} | {aw_src}", "NO VERIFIED DATA - NO PREDICTION")
            return

        try:
            final_pred, status, diff, diff_enh, is_unverified = predict_v4_3(  # the engine call
                h_form, a_form, home, away, bankroll, lenient=lenient, home_season=h_season, away_season=a_season)
        except DataQualityError as dq:
            # A safety check (form collapse, possession trap, ...) failed on VERIFIED data.
            # That is a real verdict, so it is reported as AVOID - but it is raised, not
            # faked, which is what previously let fabricated data impersonate a judgement.
            st.warning(f"**AVOID - 0% stake**\n\nSafety check failed on verified data: {dq}\n\n"
                       f"Bankroll protected; nothing was staked.")
            log_flagged_match(f"{home} vs {away}" + (f" (fixture {fixture_id})" if fixture_id else ""), "both", games_played,
                              str(dq), f"{hs_src} | {aw_src}", "AVOID - SAFETY CHECK")
            return
        stake_amount, stake_label = calculate_bankroll_stake_v4_3(status, bankroll)
        # The status string produced by the engine ("SURE - 2%", "AVOID 0%", ...) is the
        # single source of truth for risk; this call converts it into money. Keeping stake
        # sizing in one place means the UI can never disagree with the log.

        # --- v2 history: fixture-bound, timezone-aware, with snapshot + model version ---
        data_quality = ("VERIFIED (" + hs_src[:60] + ")") if not is_unverified else "UNVERIFIED (partial)"
        # Log FIRST, render SECOND: the history row is written even if rendering fails, so
        # the audit trail never has holes. Snapshots are the exact data used, truncated to
        # 3500 characters so the CSV stays a reasonable size.
        log_prediction_v2({
            "fixture_id": fixture_id, "home": home, "away": away, "league": league_name,
            "kickoff_utc": kick_utc, "kickoff_local": kick_local, "as_of": str(as_of or ""),
            "mode": mode, "home_source": hs_src, "away_source": aw_src, "data_quality": data_quality,
            "prediction": final_pred, "status": status, "stake": f"${stake_amount:.0f} ({stake_label})",
            "bankroll": bankroll, "is_unverified": is_unverified, "diff": diff_enh, "result": result,
            "home_snapshot": json.dumps(h_form)[:3500], "away_snapshot": json.dumps(a_form)[:3500],
        })
        if "FLAGGED" in status or "AVOID" in status:
            log_flagged_match(f"{home} vs {away}" + (f" (fixture {fixture_id})" if fixture_id else ""), "both", games_played, final_pred, f"{hs_src} | {aw_src}", status)

        # Evidence badge - a recalled (LLM) pick must never look like a verified one.
        # data_confidence() inspects the per-game "source" labels actually used.
        confidence = data_confidence(h_form + a_form)
        badge = {
            "verified": " ✅ verified data",
            "cross-checked": " 🧠 cross-checked between independent models",
            "single source": " 🧠 single source - unconfirmed",
            "disputed": " ⚖️ disputed - sources disagree, weakest evidence",
            "recalled+cross-checked": " 🧠 recalled + cross-checked",
            "recalled (unverified)": " 🧠 recalled (unverified - no independent check)",
            "partial": " ⚠️ partial data",
            "fabricated": " ⚠️ fabricated data",
        }.get(confidence, "")  # shown next to the pick

        if fixture:
            st.write(f"📌 **Fixture #{fixture_id}** — {league_name} — kickoff **{kick_utc} UTC** — **{kick_local}** (Lagos) — status {fixture.get('status')}"
                     + (f" — result {result}" if result else ""))
        # ----- render the result -----
        # Four visual states, chosen by the status string. The colour carries meaning:
        # green = strong verified pick, red = no bet, yellow = AI-mode/partial data,
        # blue = information only.
        if "SURE" in status and not is_unverified:
            st.success(f"{final_pred}\n\n{status}\n\nStake: ${stake_amount:.0f} ({stake_label}) | Bankroll: ${bankroll}")
        elif "FLAGGED" in status or "AVOID" in status:
            st.error(f"{final_pred}\n\n{status} - 0% Stake - Bankroll Protected")
        elif is_unverified or "0.5%" in status:
            st.warning(f"{final_pred}{badge}\n\n🟡 {status}\n\nStake: ${stake_amount:.0f} | Bankroll: ${bankroll}\n\nSource: {hs_src} | {aw_src}")
        else:
            st.info(f"{final_pred}{badge}\n\n{status}\n\nStake: ${stake_amount:.0f}")

        # An expander is a collapsible panel: closed by default, so the page stays readable
        # while every number used by the model is still one click away. This is the "show
        # your work" section of the app.
        with st.expander("📊 Data Sources, Quality & Snapshots"):
            st.write(f"Data quality: {data_quality} | Mode: {mode} | Model: {MODEL_VERSION}")
            st.write(f"Home Source: {hs_src}")
            st.write(f"Away Source: {aw_src}")
            st.write(f"Home detail: {hs_detail}")
            st.write(f"Away detail: {aw_detail}")
            st.write(f"as_of (no data after kickoff): {as_of}")
            st.write(f"**{home} form games:**")
            st.json(h_form)
            if h_season:
                st.write(f"**{home} season games (80% blend source):**")
                st.json(h_season)
            st.write(f"**{away} form games:**")
            st.json(a_form)
        # Optional written explanation. Note that it is only TEXT - the statistics above have
        # already been fixed, so an LLM mistake here cannot change the pick or the stake.
        if use_llm:
            expl = explain_prediction(final_pred, status, home, away, diff, groq_key=groq_key)
            if expl:
                st.caption("🤖 LLM explanation (explanations only - not used for statistics): " + expl)


def show_source_msg(msg, empty):
    """Show a data-source message. When the cloud LLM quota (HTTP 429 / rate limit) is the
    reason, say so explicitly with what to do (wait for the reset, or add the other key)."""
    # Show a data-source message with the right severity.
    # `empty` = "the caller got no data". Combined with error keywords in the text, that is
    # enough to distinguish three cases: quota exhausted (a warning with advice), some other
    # failure (an error), or a normal informative note (a caption).
    is_err = empty and any(k in msg for k in ("HTTP", "error", "key missing", "429", "rate limit", "rate_limit"))
    m_low = msg.lower()
    is_quota = "429" in msg or "rate_limit" in m_low or ("groq" in m_low and "rate limit" in m_low)
    if is_err and is_quota:
        st.warning(f"Cloud LLM quota reached (free tier is exhaustible - 429 rate limit): {msg} "
                   "Tips: add the OTHER provider key (Groq and Gemini have separate quotas, and "
                   "each counts as its own source), or retry after the daily reset (00:00 UTC).")
    elif is_err:
        st.error(f"Data source unavailable: {msg}")
    else:
        st.caption(msg)


def render_scan_result(r, i):
    """Render one live-scan result (tab2/tab3) and log it to the v2 history."""
    # Render ONE row of a Safe Matches / Ask scan and log it to the v2 history.
    # `r` is one result dict from fetch_top_5_safe_matches(); `i` is its 1-based position,
    # so the user can see the ranking. All the numbers were computed elsewhere - this
    # function only formats them, which keeps the two tabs visually identical.
    badge = "" if r["verified"] else " 🤖 AI-mode"
    score = f" | FT {r['score']}" if r.get("score") else ""
    ku, kl = kickoff_times(r.get("kickoff") or r["date"])
    with st.expander(f"#{i} {r['home']} vs {r['away']} — {r['league']} — {r['date']} ({r['status']}){score}", expanded=(i == 1)):  # open only the best pick
        st.write(f"**{r['pred']}**")
        st.write(f"{r['status_text']}{badge} | Stake **${r['stake']:.0f}** ({r['stake_label']}) | Verified: {r['verified']} | diff {r['diff']:.1f}")
        st.write(f"📌 Fixture #{r['fixture_id']} — kickoff {ku} UTC / {kl}" + (f" — result {r['result']}" if r.get("result") else ""))
        tier_names = {0: "verified (open data agrees)", 1: "cross-checked (models agree)",
                      2: "single source (unconfirmed)", 3: "weak: disputed or unused"}  # tier -> words
        st.caption(f"Data: {tier_names.get(r.get('data_tier', 0), '?')} | Home src: {r['home_src']} | Away src: {r['away_src']}")
    log_prediction_v2({
        "fixture_id": r["fixture_id"], "home": r["home"], "away": r["away"], "league": r["league"],
        "kickoff_utc": ku, "kickoff_local": kl, "as_of": str(r.get("kickoff") or ""), "mode": mode,
        "home_source": r["home_src"], "away_source": r["away_src"],
        "data_quality": ("VERIFIED (open-data anchor agrees)" if r["verified"]
                         else ("DISPUTED (sources disagreed)" if r.get("data_tier") == 3
                               else "cross-checked / single source")),
        "prediction": r["pred"], "status": r["status_text"], "stake": f"${r['stake']:.0f} ({r['stake_label']})",
        "bankroll": bankroll, "is_unverified": not r["verified"], "diff": r["diff"], "result": r.get("result", ""),
    })


# ============================================================================
# TAB 1 - MATCH: pick one match and predict it
# ============================================================================
# The selectbox chooses WHERE the fixture comes from. Everything after it is shared:
# pick the match -> choose how many games to look at -> press Predict.
with tab1:
    st.subheader("Match prediction")
    # The four sources below. Today/past/future query the provider API;
    # manual entry needs no data source at all, which is why it is also the fallback.
    src = st.selectbox(
        "Match source",
        ["📅 Today's matches", "✍️ Manual entry", "🗓️ Past match (pick a date)", "🔮 Future matches (next N days)"],
        index=0,
        key="match_src",
        help="Fixtures come from the free open-data providers. Form data is always limited to before the kickoff."
    )
    home = away = None
    selected_fixture = None

    def manual_inputs(key_suffix):
        # Two text boxes side by side. `key` must be UNIQUE per widget in Streamlit, hence
        # the key_suffix: the same boxes appear in several branches of the page, and without
        # distinct keys Streamlit would complain about duplicate widgets.
        c1, c2 = st.columns(2)
        with c1:
            h = st.text_input("Home Team", value="Newcastle", key=f"home_{key_suffix}")
        with c2:
            a = st.text_input("Away Team", value="Everton", key=f"away_{key_suffix}")
        return h, a

    # ----- gather the fixture list for the chosen source -----
    # Each branch fills the same two variables (`matches`, `msg`), so the shared code
    # below does not care which source produced them. This is the classic "normalise
    # the output of several sources, then handle it once" pattern.
    if src == "✍️ Manual entry":
        home, away = manual_inputs("manual")
    else:
        today = lagos_today()  # 'today' in Lagos time, not UTC (providers mostly publish UTC)
        matches, msg = [], ""
        if src.startswith("📅"):
            target = today.isoformat()
            matches, msg, fsrc = fetch_day_fixtures(target, groq_key=groq_key, mode=mode, n=30)
            # today's matches = ALL unplayed matches of the day, including live ones; exclude finished
            matches = [m for m in matches if m["status"] in UPCOMING_STATUSES]  # no finished games today
            msg += f" (today {target}, unplayed + live: {len(matches)})"
        elif src == "🗓️ Past match (pick a date)":
            d = st.date_input("Match date", value=today - timedelta(days=1), max_value=today, key="past_date")
            matches, msg, fsrc = fetch_day_fixtures(d.isoformat(), groq_key=groq_key, mode=mode, n=30)
            if fsrc == "api":
                matches = [m for m in matches if m["status"] in FINISHED_STATUSES]  # a result is needed
                msg += f" (finished only: {len(matches)})"
        else:
            days = st.slider("How many days ahead?", 1, 14, 7, key="future_days")
            # The open-data layer knows how to walk a date range; use it for the whole window
            # instead of pretending the last day of the window is "the" day.
            from sources import fetch_fixtures_range
            today_iso = today.isoformat()
            to_iso = (today + timedelta(days=days)).isoformat()
            matches, msg = fetch_fixtures_range(today_iso, to_iso)
            matches = [m for m in matches if m["status"] in UPCOMING_STATUSES]
            msg += f" (not started / in play: {len(matches)})"
        if not matches:
            # Nothing verified to list. Rather than silently failing, fall back to manual entry
            # and say exactly why - the user can still type a match in by hand.
            st.info("No fixtures from the open-data providers for this selection - using manual entry.")
            home, away = manual_inputs("noapi")
            matches = []
        st.caption(msg)
        if not matches:
            st.info("No matches found for this selection - try another date/range, or use Manual entry.")
            home, away = manual_inputs("fallback")
        else:
            # A dict from DISPLAY TEXT to the fixture itself. Streamlit selectboxes show
            # strings, but the app needs the whole dict afterwards: this mapping gives us
            # both, and the readable string doubles as the label the user picks.
            labels = {}
            for m in matches:
                score = f" {m['home_goals']}-{m['away_goals']}" if m.get("home_goals") is not None else ""
                labels[f"{m['home']} vs {m['away']}  •  {m['league']}  •  {m['date']}  •  {m['status']}{score}"] = m
            choice = st.selectbox(f"👇 Pick a match ({len(matches)} found)", list(labels.keys()), key="fixture_pick")
            m = labels[choice]
            home, away, selected_fixture = m["home"], m["away"], m
            score = f" — FT score {m['home_goals']}-{m['away_goals']}" if m.get("home_goals") is not None else ""
            ku, kl = kickoff_times(m.get("kickoff") or m["date"])
            st.write(f"**Selected: {home} vs {away}** — {m['league']} ({m['country']}) — kickoff {ku} UTC / {kl} — status {m['status']}{score}")

    games_played = st.slider("Games per venue (recent form)", 3, 5, 5)  # sample size
    use_llm = st.checkbox("Add an LLM-written explanation (words only - never statistics)", value=True)
    # Note what this checkbox does NOT do: it never lets the LLM supply statistics in strict
    # mode, and in lenient mode it only disables the two LLM sources. The engine and the
    # modes decide what is allowed.

    if st.button("🔮 Predict", width='stretch'):  # the whole flow runs on click
        if home and away:
            run_prediction(home.strip(), away.strip(), games_played, use_llm, fixture=selected_fixture)
        else:
            st.warning("Enter or pick both teams first.")

# ============================================================================
# TAB 2 - SAFE MATCHES: scan a day and rank the picks
# ============================================================================
# One function call does the whole scan (fetch_top_5_safe_matches); this tab is mostly
# input widgets plus rendering. If nothing is available, a clearly-labelled SAMPLE list is
# shown instead of an empty page.
with tab2:
    st.subheader("Safe matches - scan the day (up to 10)")
    c1, c2 = st.columns(2)
    with c1:
        d = st.date_input("Match date", value=lagos_today(), key="bulk_date")
    with c2:
        max_scan = st.slider("Matches to scan", 5, 15, 10, key="bulk_scan")
    st.caption("Matches of that day that are not finished (today/future) are scanned; ranked by data quality first (verified by open data > cross-checked by models > single source > disputed), then by safety.")
    # `width='stretch'` makes the button fill the column width (newer Streamlit API).
    if st.button("🔍 Fetch safe matches", width='stretch'):
        with st.spinner(f"Scanning up to {max_scan} matches of {d.isoformat()} and predicting each..."):
            top, msg = fetch_top_5_safe_matches(groq_key=groq_key, date_str=d.isoformat(), games_played=5, mode=mode,
                                               use_llm=use_llm, bankroll=bankroll, top_n=10, max_scan=max_scan)
        show_source_msg(msg, not top)  # explain the source/limits
        if not top:
            st.warning("No verified matches could be predicted for that day. The rows below are "
                       "clearly-labelled SAMPLE matches, shown only so you can see the layout.")
            # Fallback path: when the scan returns nothing usable, run the same
            # fetch -> predict -> render steps by hand over the demo list. `_` is a
            # throw-away variable name for the tuple slots this loop does not need.
            for h, a in DEMO_MATCHES:
                with st.spinner(f"Sample: {h} vs {a}..."):
                    hf, hsn, hs_src, _, _ = fetch_team_data(h, "home", 5, use_llm=use_llm, mode=mode)
                    af, asn, aw_src, _, _ = fetch_team_data(a, "away", 5, use_llm=use_llm, mode=mode)
                    if hf and af:
                        try:
                            pred, status, diff, _, is_unv = predict_v4_3(hf, af, h, a, bankroll, lenient=lenient, home_season=hsn, away_season=asn)
                        except DataQualityError:
                            st.write(f"SAMPLE **{h} vs {a}** | no prediction (safety check on verified data)")
                            continue
                        stake, label = calculate_bankroll_stake_v4_3(status, bankroll)
                        st.write(f"SAMPLE **{h} vs {a}** | {pred} | {status} | Stake ${stake:.0f} | Verified: {not is_unv}")
                    else:
                        st.write(f"SAMPLE **{h} vs {a}** | no genuine data ({hs_src} | {aw_src})")
        else:
            for i, r in enumerate(top, 1):  # enumerate(..., 1) numbers from 1
                render_scan_result(r, i)  # one expander per pick

# ============================================================================
# TAB 3 - ASK: natural language
# ============================================================================
# The user's text is parsed in two steps, and the ORDER matters:
#   1. parse_match_query  -> two team names? Then predict that match.
#   2. parse_day_query    -> a day? Then: does the text also ask for predictions
#      (wants_prediction)? If yes, run a scan for `parse_count` matches; if no, just list
#      that day's fixtures.
# This is why "Arsenal vs Chelsea" and "top 5 games tomorrow" behave differently.
with tab3:
    st.subheader("Ask in natural language")
    query = st.text_input("Ask: 'Newcastle vs Everton' | 'predict Arsenal vs Chelsea?' | \"today's matches\" | 'predict any 3 matches on 2026-11-05' | 'top 5 games tomorrow'", key="dyn")
    if st.button("Ask", width='stretch') and query:
        parsed = parse_match_query(query, known_teams=list(load_team_cache().keys()))  # strategy 1 + 2
        if parsed:
            h, a = parsed
            st.caption(f"Match: **{h}** (home) vs **{a}** (away)")
            run_prediction(h, a, 5, use_llm=True, fixture=None)  # no fixture -> unbound pick
        else:
            day = parse_day_query(query)
            if not day:
                st.info("Couldn't find two teams or a day in that - try 'Newcastle vs Everton', \"today's matches\" or 'predict any 3 matches tomorrow'.")
            # A day was found AND the text asks for predictions: actually run them. The
            # count is clamped inside parse_count, so max_scan can never explode.
            elif wants_prediction(query):
                # day + prediction intent -> RUN predictions for the top N matches of that day
                n = parse_count(query, default=3)  # 'any 3 matches' -> 3
                with st.spinner(f"Predicting the top {n} matches of {day}..."):
                    top, msg = fetch_top_5_safe_matches(groq_key=groq_key, date_str=day, top_n=n, max_scan=max(10, n), mode=mode, use_llm=use_llm, bankroll=bankroll)
                show_source_msg(msg, not top)
                if not top:
                    st.warning(f"No predictable matches found for {day}.")
                else:
                    for i, r in enumerate(top, 1):
                        render_scan_result(r, i)
            else:
                matches, msg, fsrc = fetch_day_fixtures(day, groq_key=groq_key, mode=mode, n=25)
            # Otherwise: just LIST that day's fixtures (no predictions). This is the cheap
            # path - one fixture request instead of one data fetch per team per match.
                show_source_msg(f"{msg} — {day}" if matches else msg, not matches)
                if matches:
                    for m in matches[:25]:
                        score = f" {m['home_goals']}-{m['away_goals']}" if m.get("home_goals") is not None else ""
                        ku, kl = kickoff_times(m.get("kickoff") or m["date"])
                        st.write(f"- **{m['home']} vs {m['away']}** — {m['league']} — {kl} ({m['status']}){score}")
                else:
                    st.info("No matches found for that day.")

# ============================================================================
# TAB 4 - BACKTEST: measure real accuracy on a past date
# ============================================================================
# The honest-accuracy feature. For each finished match of the date it fetches form data
# AS OF that match's kickoff (`before=as_of`), predicts, then compares the pick with the
# actual result. Because no data after kickoff is used, the score it reports is a genuine
# out-of-sample measure instead of hindsight.
with tab4:
    st.subheader("Backtest a past date")
    # The invisible `\` marks in the string are just a Python way of writing "the text
    # continues below". The backticks around `as_of` are Markdown for inline code.
    st.caption("Predicts matches of a past date using ONLY data available before each kickoff (`as_of` - no future-data leakage), then scores the pick against the actual result. Matches without a real final score are skipped, never guessed.")
    d = st.date_input("Backtest date", value=lagos_today() - timedelta(days=1), key="bt_date")
    maxn = st.slider("Max matches to test", 3, 20, 10, key="bt_max")
    if st.button("▶ Run backtest", width='stretch'):
        with st.spinner(f"Backtesting {d.isoformat()}..."):
            matches, msg, fsrc = fetch_day_fixtures(d.isoformat(), groq_key=groq_key, mode=mode, n=maxn)
            # A genuine backtest needs a real final score. Recalled fixtures with no score are
            # simply not scoreable - they are not silently treated as correct.
            finished = [m for m in matches
                        if m["status"] in FINISHED_STATUSES and m.get("home_goals") is not None
                        and m.get("away_goals") is not None][:maxn]
            if not finished:
                st.warning("No finished matches with a real score were available for that date, "
                           "so there is nothing to score. Try another date.")
            st.caption(f"{msg} — {len(finished)} matches tested")
            total = correct = skipped = 0  # the three counters
            for m in finished:
                as_of = m.get("kickoff") or m["date"]
                hf, hsn, hs_, _, _ = fetch_team_data(m["home"], "home", 5, use_llm=use_llm, mode=mode, before=as_of)
                af, asn, as_, _, _ = fetch_team_data(m["away"], "away", 5, use_llm=use_llm, mode=mode, before=as_of)
                hg_, ag_ = m.get("home_goals"), m.get("away_goals")
                actual = ("H" if hg_ > ag_ else "A" if ag_ > hg_ else "D") if (hg_ is not None and ag_ is not None) else "?"
                ku, kl = kickoff_times(m.get("kickoff") or m["date"])
                if not hf or not af:
                    skipped += 1
                    st.write(f"— **{m['home']} vs {m['away']}** {hg_}-{ag_} | no data (skipped)")
                    continue
                try:
                    pred, status, diff, _, unv = predict_v4_3(hf, af, m["home"], m["away"], bankroll, lenient=lenient,
                                                              home_season=hsn, away_season=asn)
                except DataQualityError:
                    skipped += 1   # verified data failed a safety check -> not scored
                    continue
                pick = pick_from_pred(pred, m["home"], m["away"])
                decided = "AVOID" not in status and "FLAGGED" not in status  # did the model commit?
                ok = (pick == actual) if (decided and actual != "?") else None  # None = not scored
                total += 1 if decided else 0  # only committed picks count
                correct += 1 if ok else 0
                log_prediction_v2({
                    "fixture_id": m.get("fixture_id"), "home": m["home"], "away": m["away"], "league": m["league"],
                    "kickoff_utc": ku, "kickoff_local": kl, "as_of": str(as_of), "mode": f"backtest-{mode}",
                    "home_source": hs_, "away_source": as_,
                    "data_quality": "VERIFIED (full API stats)" if not unv else "AI-mode (partial)",
                    "prediction": pred, "status": status, "stake": "", "bankroll": bankroll,
                    "is_unverified": unv, "diff": diff, "result": actual,
                    "home_snapshot": json.dumps(hf)[:3500], "away_snapshot": json.dumps(af)[:3500],
                })
                mark = "✅" if ok else ("❌" if ok is not None else "—")  # note: None is not False
                score_disp = f"{hg_}-{ag_}" if hg_ is not None else "?"
                st.write(f"{mark} **{m['home']} vs {m['away']}** {score_disp} ({m['league']}) | pick **{pick}** | actual **{actual}** | {status.split('|')[0].strip()} | verified={not unv}")
            # Accuracy is correct/total over DECIDED picks only - AVOID rows are excluded
            # rather than counted as wrong, which is the fair way to score a model that
            # is allowed to say "no bet".
            if total:
                st.success(f"Backtest accuracy on decided predictions: **{correct}/{total} = {100 * correct / total:.0f}%** ({skipped} skipped for no data)")
            else:
                st.warning("No decided predictions (all AVOID / no genuine data) - that is the strict-mode guarantee.")

# ============================================================================
# TAB 5 - AUDIT: the methodology, in plain words
# ============================================================================
# Static Markdown only - no computation. It is the page you read to decide whether to trust
# the rest of the app, so it deliberately repeats the promises the code enforces.
with tab5:
    st.subheader("Audit - how predictions are made")
    st.markdown("""
    **Fixture binding:** every prediction is tied to a specific fixture - league, kickoff in **UTC and Lagos time (WAT)**, status - and logged with a data snapshot, data sources and result.

    **No football-website API.** There is no API-Football client, no key and no subscription in this project. Two things replace it:
    - **free open-data providers** (football-data.org, TheSportsDB, both JSON, no paid tier) supply fixtures, kickoffs and final results - the independent anchor;
    - **independent model families** (Groq and Google Gemini) are each asked the same question about a team's recent games, and their answers are compared. They are queried separately, not as one failover chain, because "two different families agree" is evidence and "one answered then the other was skipped" is not.

    **The trust ladder** - every game carries exactly one of these labels, and the UI shows it:
    1. **verified** - the models recalled a result and the open-data anchor confirms it.
    2. **cross-checked** - two or more independent model families agree, but no anchor covers that competition.
    3. **single source** - one model recalled it and nothing confirms it. Recorded, but stake-capped and never called verified.
    4. **disputed** - sources disagreed and no open-data result settled it. The match is still shown, because hiding it prevents you from judging it at all; it carries the majority answer (always one that a source actually recalled, never an average), the weakest badge, and the capped stake.
    5. **no prediction** - nothing was returned, or the open data actively contradicts the recall. A recorded score outranks any memory of it, so that case is dropped rather than averaged.

    **Open data comes first, on purpose.** For a finished match the provider's recorded result is used directly - no model is asked to remember it. Models only fill in what the providers do not cover, which is why the app keeps working when a free model is rate-limited.

    **Missing values stay missing.** Per-match detail such as xG, shots and possession has no free open-data source, so it is often `None`. It is listed in `missing_fields` and the model works around it - it is never replaced with an invented number to make a prediction look complete.

    **Honest limits.** Consensus is not truth: two models can share the same wrong memory. An anchor confirms *results*, not performance detail. football-data.org's free tier covers major competitions only, so minor leagues typically land at cross-checked, single-source or disputed. A disputed pick is
    shown so you can see it - it is not evidence you should bet on.

    **No future-data leakage:** when a fixture is selected, team form is fetched with `before=<kickoff>`, so a past match is predicted only from information available before it kicked off. The cutoff is enforced twice - on the model output and on the anchor's dates. The Backtest tab runs a past date and scores picks against actual results, and skips any match without a real final score.

    **Engine:** 80/20 blend = 80% season form (last 15 venue games) + 20% recent form (last N venue games) where that much audited data exists, else recent form only. Shots-on-target weighting, xG overperformance penalty, rest days, opponent-adjusted Elo, home advantage 1.5, threshold 5.0 for a strong pick. Safety checks: form collapse, volatility, missing stats (skipped, not guessed).

    **Honest accuracy:** earlier "85% accuracy" claims were not reproducible and were removed - measure real accuracy with the Backtest tab on past dates.

    **Where the data comes from:** "today" is the current date in Lagos time (providers mostly publish UTC); today's list = all unplayed + live matches of that day, finished excluded. Safe matches scans up to 10 matches of the chosen day, widening the window by up to 2 days through the same providers when the day is genuinely empty, and ranks by data quality first (verified > cross-checked > single source > disputed), then by safety. The Ask tab understands day queries ("today's matches", "predict any 3 matches on 2026-11-05", "top 5 games tomorrow") and runs predictions for that day's top matches. Provider responses are cached 10 minutes to respect the free rate limits (football-data.org: 10 requests/minute). Provider errors, rate limits and missing keys are reported explicitly instead of showing "no fixtures".
    """)

# ============================================================================
# TAB 6 - LOGS: the audit trail
# ============================================================================
# Two columns of history (flagged rows, predictions) plus two action buttons. Note the
# `pandas` import inside each block: it is only needed here, so importing it lazily keeps
# app startup faster for users who never open this tab.
with tab6:
    st.subheader("Logs")
    col1, col2 = st.columns(2)
    with col1:
        if FLAGGED_LOG.exists():
            try:
                import pandas as pd
                df = pd.read_csv(FLAGGED_LOG)  # CSV -> DataFrame
                st.write(f"**{len(df)} flagged:**")
                st.dataframe(df.tail(20), width='stretch')
                st.download_button("Download flagged_matches.csv", df.to_csv(index=False), "flagged_matches.csv", "text/csv")
            except Exception as e:
                st.error(f"Error: {e}")
        else:
            st.info("No flagged entries yet - strict mode flags only when genuine data is missing.")
    with col2:
        if PREDICTION_LOG_V2.exists():
            try:
                import pandas as pd
                df2 = pd.read_csv(PREDICTION_LOG_V2)  # CSV -> DataFrame
                st.write(f"**{len(df2)} predictions:**")
                show = df2.drop(columns=[c for c in ("home_snapshot", "away_snapshot") if c in df2.columns])  # hide big JSON blobs
                st.dataframe(show.tail(20), width='stretch')
                st.download_button("Download prediction_history_v2.csv", df2.to_csv(index=False), "prediction_history_v2.csv", "text/csv")
            except Exception as e:
                st.error(f"Error: {e}")
        elif PREDICTION_LOG.exists():
            st.info("Only legacy v1 history exists (prediction_history.csv) - new predictions use the v2 schema.")
        else:
            st.info("No predictions logged yet")
    c1, c2 = st.columns(2)
    with c1:
        # These two buttons change files, not just the screen:
        #   * Update -> ask the open-data providers for finished fixtures and fill the
        #               "result" column (no football-site API key involved)
        #   * Clear  -> delete the three CSVs
        # `st.rerun()` restarts the script so the tables above show the new state;
        # without it the page would display stale data until the next click.
        if st.button("🔄 Fill in results from open data (H/D/A for finished fixtures)"):
            n, mmsg = update_results_in_log()
            st.info(mmsg)
            if n:
                st.rerun()
    with c2:
        if st.button("Clear Logs"):
            try:
                for p in (FLAGGED_LOG, PREDICTION_LOG, PREDICTION_LOG_V2):  # all three logs
                    if p.exists():
                        p.unlink()  # Path.unlink() deletes the file
                st.success("Logs cleared")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {e}")
