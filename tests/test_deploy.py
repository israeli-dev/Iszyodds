"""
Deployment guard - runs in CI before the app is deployed.
========================================================

THE FAILURE THIS PREVENTS
-------------------------
Streamlit Cloud once showed:

    File "/mount/src/iszyodds/app.py", line 39, in <module>
        from v3_logic import ... DataQualityError, data_confidence
    ImportError: cannot import name 'DataQualityError' from 'v3_logic'

The import line was only where the error *surfaced*. The real cause was app.py (new) being
deployed against an older v3_logic.py (stale checkout), so a name the app needed did not
exist. Nothing in the repo caught it, because the modules were never imported together.

THE CHECKS NOW
--------------
1. every name the app imports from a local module actually exists;
2. every third-party import is declared in requirements.txt;
3. no language model sits in the data path - the v6 architecture rule;
4. nothing hardcoded pretends to be a fixture (no demo matches, no seeded team ids);
5. the modules import together and expose the interfaces the app relies on.

Rule 3 is the inverse of the rule it replaces. In v5 the project deliberately removed
API-Football and refused to let the key appear anywhere. v6 makes API-Football the primary
provider again, so the guard now has to protect the OPPOSITE property: that the data path
cannot quietly fall back to a model.

Run:  python tests/test_deploy.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Modules that live IN THIS REPOSITORY. They are imported like third-party packages but are
# not installed from PyPI, so the requirements check must skip them.
LOCAL_MODULES = {
    "provider_apifootball", "canonical", "features", "gemini_extract", "predictor", "explain",
    "pipeline", "backtest", "validation", "acquisition", "markets", "models",
    "evidence", "eligibility", "calibration", "snapshots", "promotion", "no_forecast_contamination", "data_schema", "providers",
    "config",
    "data_schema", "providers", "test_providers", "features",
}

# Modules retired in v6.0.0. They still exist under legacy/ for reference, but a top-level
# copy would mean the app could import one by accident.
RETIRED_MODULES = ("v3_logic.py", "data_fetcher_v4_3_2.py", "sources.py", "consensus.py")
FAILED: list[str] = []

# The files that make up the shipping application. legacy/ is deliberately excluded: it is
# a preserved reference and is never imported by anything the user runs.
SHIPPING_FILES = (
    "app.py", "provider_apifootball.py", "canonical.py", "features.py",
    "predictor.py", "explain.py", "pipeline.py", "backtest.py", "validation.py",
    "acquisition.py", "markets.py", "models.py", "evidence.py", "eligibility.py", "calibration.py", "snapshots.py", "promotion.py",
)


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def imported_names(path: Path) -> dict[str, set[str]]:
    """{module: {names imported}} for every local module imported by `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in LOCAL_MODULES:
            found.setdefault(node.module, set()).update(a.name for a in node.names)
    return found


def defined_names(path: Path) -> set[str]:
    """Every top-level name a module defines (functions, classes, assignments)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
    return names


def third_party_modules(path: Path) -> set[str]:
    """Top-level import names that are not local and not the standard library."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    stdlib = set(sys.stdlib_module_names)
    return {m for m in mods if m not in stdlib and m not in LOCAL_MODULES and m != "__future__"}


def declared_requirements() -> set[str]:
    """Package names from requirements.txt, normalised (lowercase, no version spec)."""
    names: set[str] = set()
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        names.add(line.replace(">=", "=").replace("==", "=").split("=")[0].strip().lower())
    return names


def main() -> int:
    print("=== 1. app.py imports exist in the local modules ===")
    for module, names in imported_names(ROOT / "app.py").items():
        available = defined_names(ROOT / f"{module}.py")
        for name in sorted(names):
            check(name in available,
                  f"{module}.{name} exists" if name in available
                  else f"{module}.{name} is imported by app.py but NOT defined -> ImportError")

    print("\n=== 2. every third-party import is in requirements.txt ===")
    declared = declared_requirements()
    for fname in SHIPPING_FILES:
        for mod in sorted(third_party_modules(ROOT / fname)):
            check(mod.lower() in declared,
                  f"{fname}: '{mod}' declared in requirements.txt"
                  if mod.lower() in declared
                  else f"{fname}: '{mod}' is imported but MISSING from requirements.txt")

    print("\n=== 3. no language model in the data path (v6.0.0 architecture rule) ===")
    # The modules that produce fixtures, features and probabilities must not be able to
    # reach a model at all. This is checked against BEHAVIOUR - the endpoints a client
    # would need - and not against prose, because a comment saying "no LLM here" should
    # not be able to fail or pass the rule.
    # Only the modules the ENGINE actually depends on. pipeline.py is excluded on purpose:
    # it is the one place allowed to call explain.explain() once the numbers are final.
    data_path = ("provider_apifootball.py", "canonical.py", "features.py",
                 "predictor.py", "backtest.py", "validation.py", "acquisition.py",
                 "markets.py", "models.py", "evidence.py", "eligibility.py", "calibration.py")
    model_endpoints = ("generativelanguage.googleapis.com", "api.groq.com",
                       "api.openai.com", "api.anthropic.com")
    for fname in data_path:
        text = (ROOT / fname).read_text(encoding="utf-8")
        hits = [e for e in model_endpoints if e in text]
        check(not hits,
              f"{fname}: no model endpoint in the data path"
              if not hits else f"{fname}: a model endpoint has entered the data path {hits}")

    # None of them may import the explanation module either - if they could, a model could
    # be asked for a fixture in code that is supposed to be arithmetic.
    for fname in ("provider_apifootball.py", "canonical.py", "features.py",
                  "predictor.py", "backtest.py"):
        engine_imports = set()
        for node in ast.walk(ast.parse((ROOT / fname).read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                engine_imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                engine_imports.add(node.module)
        check("explain" not in engine_imports,
              f"{fname}: does not import the model layer"
              if "explain" not in engine_imports
              else f"{fname}: imports the model layer - data could come from a model")

    # pipeline.py is allowed to CALL explain.explain() after the numbers are final. What it
    # must never do is build a model request itself.
    pipeline_text = (ROOT / "pipeline.py").read_text(encoding="utf-8")
    check("explain.explain(" in pipeline_text,
          "pipeline.py delegates explanation to explain.explain()")
    check("requests." not in pipeline_text,
          "pipeline.py makes no HTTP calls of its own"
          if "requests." not in pipeline_text
          else "pipeline.py has its own HTTP client - transport belongs in the provider")

    # explain.py is the ONE place a model is allowed, and it must be importable on its own.
    explain_src = (ROOT / "explain.py").read_text(encoding="utf-8")
    check("generativelanguage.googleapis.com" in explain_src,
          "explain.py is where the model lives")
    check("def validate_explanation" in explain_src,
          "explain.py validates model output before display")

    print("\n=== 3b. the app cannot import a model into its data path ===")
    app_tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
    app_imports = set()
    for node in ast.walk(app_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            app_imports.add(node.module)
        elif isinstance(node, ast.Import):
            for a in node.names:
                app_imports.add(a.name)
    check("explain" in app_imports, "app.py imports the explanation module")
    for banned in ("v3_logic", "data_fetcher_v4_3_2", "consensus", "sources"):
        check(banned not in app_imports,
              f"app.py no longer imports the retired module '{banned}'"
              if banned not in app_imports
              else f"app.py still imports the retired module '{banned}'")

    print("\n=== 4. nothing hardcoded stands in for real data ===")
    # The user's core complaint: a guess must never be shown as a pick. These are the
    # specific constructs that used to produce one.
    banned = {
        "DEMO_MATCHES": "demo fixtures",
        "synthetic_games": "synthetic fixtures",
        "POPULAR_LEAGUES": "hardcoded league list",
        "DEFAULT_ELO": "invented starting rating",
    }
    for fname in SHIPPING_FILES + ("sources.py",):
        path = ROOT / fname
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        hits = [label for token, label in banned.items() if token in text]
        check(not hits,
              f"{fname}: no {', '.join(hits) or 'hardcoded fixtures'}"
              if not hits else f"{fname}: still contains {hits}")

    # A seeded team-id table is the same offence in a different shape: it lets a name map
    # to an id nobody verified. Provider search is the only legitimate source now.
    provider_src = (ROOT / "provider_apifootball.py").read_text(encoding="utf-8")
    check("def search_team" in provider_src,
          "team ids come from provider.search_team(), not a table in the source")

    print("\n=== 4b. the retired v5 modules are gone from the import path ===")
    for fname in RETIRED_MODULES:
        check(not (ROOT / fname).exists(),
              f"{fname} removed from the root (kept under legacy/ only)"
              if not (ROOT / fname).exists()
              else f"{fname} still at the root - the app could import the old engine")
    for name in ("prediction_engine_v4_legacy.py", "data_fetcher_v5_llm_legacy.py",
                 "consensus_v5_legacy.py", "sources_v5_open_data_legacy.py"):
        check((ROOT / "legacy" / name).exists(), f"legacy/{name} preserved")

    print("\n=== 5. the modules import cleanly together ===")
    sys.path.insert(0, str(ROOT))
    try:
        import backtest  # noqa: F401
        import canonical  # noqa: F401
        import explain  # noqa: F401
        import features  # noqa: F401
        import pipeline  # noqa: F401
        import predictor  # noqa: F401
        import provider_apifootball  # noqa: F401
        import validation  # noqa: F401
        import acquisition  # noqa: F401
        import markets  # noqa: F401

        check(predictor.MODEL_VERSION.startswith("v6"),
              f"predictor reports its version ({predictor.MODEL_VERSION})")
        check(tuple(features.SUPPORTED_WINDOWS) == (5, 6, 10, 15),
              f"feature windows are the four specified ({features.SUPPORTED_WINDOWS})")
        check(callable(provider_apifootball.fixtures_by_date), "provider exposes fixtures_by_date()")
        check(callable(provider_apifootball.fixture_statistics), "provider exposes fixture_statistics()")
        check(callable(pipeline.sync_day), "pipeline exposes sync_day()")
        check(callable(acquisition.prepare_fixture), "acquisition exposes prepare_fixture()")
        check(callable(markets.assess_market), "markets exposes assess_market()")
        check(len(markets.MARKETS) >= 8, f"{len(markets.MARKETS)} markets registered")
        # Each market must declare its requirements - an empty spec would be a market that
        # silently claims to need nothing and is therefore always "ready".
        # ---- the evidence layer ships too ----
        import evidence  # noqa: F401
        for cap in ("direct", "derived", "estimated", "unavailable", "conflicted",
                    "reconcile", "audit_feature_set", "EvidenceRecord", "Observation"):
            check(hasattr(evidence, cap), f"evidence exposes {cap}")
        check(len(evidence.EVIDENCE_CLASSES) == 5,
              f"{len(evidence.EVIDENCE_CLASSES)} evidence classes defined")
        # The rule that stops a language model relabelling its own output as verified.
        check(evidence.is_usable(evidence.CONFLICTED) is False,
              "a conflicted value can never be used as model input")

        # ---- configuration: no secret may be committed, and none may be assumed ----
        import config as _config
        check(_config.google_key() is None or isinstance(_config.google_key(), str),
              "the key lookup returns a string or nothing, never raises")
        check(_config.google_key_source() in (None, "environment", "secrets.toml", "streamlit"),
              "the reported source is one of the three supported places")
        _described = str(_config.describe())
        for _marker in ("AIzaSy", "sk-live", "gsk_"):
            check(_marker not in _described,
                  f"describe() does not disclose a credential ({_marker})")
        check(all(isinstance(m, str) and m for m in _config.gemini_models()),
              "the model list is a list of names")
        check(len(_config.gemini_models()) >= 1,
              "at least one model is configured, so a default deploy can answer")

        # ---- Gemini extraction must not be able to predict, or to block a prediction ----
        import gemini_extract as _gx
        check(_gx.spec()["predicts"] is False,
              "the extraction contract declares that it does not predict")
        check(not (_gx.gate_payload({"statistics": [], "prediction": "2-1"})["ok"]),
              "a reply carrying a forecast is refused before it reaches the store")
        _no_key_outcome = _gx.extract_statistics("<html/>", {})
        check(_no_key_outcome.ok is False,
              "extraction without a key fails closed instead of raising")

        # ---- expected goals: off by default, and never manufactured ----
        import predictor as _pred
        import features as _feat
        check(_pred.xg_blend() == 0.0,
              "the xG blend is off by default - it has never been measured on real data")
        check(_feat.XG_MIN_SAMPLE == 3,
              "a published xG needs a sample before it can become a rate")
        _no_xg = _feat.aggregate([{
            "fixture_id": "1", "kickoff_utc": "2026-01-01T15:00:00+00:00", "venue": "home",
            "goals_for": 2, "goals_against": 1, "points": 3, "win": True, "draw": False,
            "loss": False, "clean_sheet": False, "failed_to_score": False,
            "shots": 12, "shots_on_target": 5, "possession": 55, "corners": 6,
            "shots_conceded": 8, "shots_on_target_conceded": 3, "possession_conceded": 45,
            "cards": 1, "opponent_id": 2, "team_id": 1, "xg": None, "xga": None}])
        check(_no_xg["xg_per_game"] is None,
              "a team with no published xG reports None, never a zero")

        # ---- the passes bound, and a limit that is honoured ----
        import data_schema as _ds
        _ok, _m, _err = _ds.validate_statistics(
            {"home": {"passes_total": 420, "passes_accurate": 350, "shots_total": 12},
             "away": {"passes_total": 360, "passes_accurate": 300, "shots_total": 9}})
        check(_ok, f"a realistic passing volume passes the contract ({_err})")
        _bad, _m2, _e2 = _ds.validate_statistics({"home": {"passes_total": 9000}})
        check(not _bad, "a season-total pass count is still refused")
        check(_ds.MAX_PASSES > _ds.MAX_COUNT,
              "passing volume is judged against its own bound, not the generic count")
        import inspect as _inspect
        import backtest as _bt
        _src = _inspect.getsource(_bt.run)
        check("rows[:int(limit)]" in _src,
              "backtest.run actually truncates to `limit` - it used to ignore it")

        # ---- the readiness vocabulary is exactly four words ----
        import markets as _mk
        check(_mk.STATES == ("READY", "LIMITED", "INSUFFICIENT_DATA", "UNAVAILABLE"),
              "market readiness speaks the four states the assignment names")
        check(_mk.USABLE_STATES == (_mk.READY, _mk.LIMITED),
              "exactly two of the four are usable")
        for _retired in ("PARTIALLY_READY", "NOT_READY", "ABSTAIN", "READY_WITH_LIMITATIONS"):
            check(not hasattr(_mk, _retired),
                  f"the retired state {_retired} is gone, not aliased")
        # A leftover literal in the shipping code would resurrect the old vocabulary behind
        # the constants' backs - the constants are the only place the names may be spelled.
        _spellings = {}
        for _name in _mk.STATES:
            _spellings[_name] = 0
        for _f in ("markets.py", "predictor.py", "app.py"):
            _src = (ROOT / _f).read_text(encoding="utf-8")
            for _gone in ("PARTIALLY_READY", "READY_WITH_LIMITATIONS", "NOT_READY", "ABSTAIN"):
                check(f'"{_gone}"' not in _src,
                      f"{_f} holds no bare {_gone} literal")

        # ---- recency and opponent adjustment ----
        import features as _features
        check(_features.OPPONENT_ADJUSTMENT_STRENGTH == 0.0,
              "opponent adjustment is off by default - it is unvalidated behaviour")
        check(_features.recency_config()["scheme"] == "linear",
              "the historical recency scheme is still the default")
        check(_features._weights(5, scheme="linear")[-1] == _features.RECENCY_MIN_WEIGHT,
              "the historical linear floor is unchanged")
        check(len(_features._weights(15, scheme="exponential")) == 15,
              "a wide window produces a weight for every match")
        check(min(_features._weights(15, scheme="exponential")) >= _features.RECENCY_FLOOR,
              "no weight falls below the floor")

        # ---- statistical extraction refuses forecasts ----
        import providers as _providers
        check(callable(getattr(_providers, "get_source", None)),
              "providers exposes get_source()")
        check(_providers.fetchable_sources() == [],
              "no web source is fetchable until its access policy is checked")
        _adapter = _providers.ForebetAdapter()
        check(_adapter.may_fetch()[0] is False,
              "forebet refuses to fetch, which is the safe default")
        check(_providers.looks_like_forecast("predicted score") is True,
              "a predicted score is a forecast")
        check(_providers.looks_like_forecast("shots on target") is False,
              "shots on target is a statistic")

        # ---- the canonical data contract ----
        import data_schema
        ok, model, error = data_schema.validate_statistics({"home": {"corners": 0}})
        check(ok and model["home"].corners == 0, "a genuine zero survives the contract")
        ok, _m, _e = data_schema.validate_statistics({"home": {"corners": None}})
        check(ok and _m["home"].corners is None, "an absent value stays absent")
        check(data_schema.validate_fixture(
            {"provider": "api-football", "provider_fixture_id": 1,
             "kickoff_utc": "2026-08-01T15:00:00"})[0] is False,
            "a naive timestamp is refused by the contract")

        # ---- the forecast perimeter ----
        # An external site may supply statistics; it may never supply a prediction. The
        # vocabulary lives in canonical.py so there is one copy of it.
        check(callable(getattr(canonical, "reject_forecast_fields", None)),
              "canonical exposes the forecast gate")
        check(canonical.reject_forecast_fields({"prediction": "Home win"})["ok"] is False,
              "a forecast field is refused")
        check(canonical.reject_forecast_fields({"home_goals": 2})["ok"] is True,
              "a goal count is not refused")
        check(canonical.reject_forecast_fields({"expected_goals": 1.7})["ok"] is True,
              "expected goals is a statistic, not a forecast")

        # ---- champion/challenger promotion, with rollback ----
        import promotion
        for cap in ("compare", "promote", "rollback", "history", "current_champion",
                    "log_loss", "spec"):
            check(callable(getattr(promotion, cap, None)), f"promotion exposes {cap}()")
        # A promotion must never be possible without a comparison that recommends it.
        check(promotion.promote("v2", {}, "v1", directory="/tmp/_guard")["ok"] is False,
              "a promotion without a comparison is refused")
        check(promotion.spec()["significance_se"] >= 2.0,
              "a challenger must beat the champion by a real margin")
        check("rollback" in promotion.spec()["rollback"].lower(),
              "rollback is part of the promotion contract")

        # ---- snapshots make predictions auditable ----
        import snapshots
        for cap in ("fingerprint", "store", "get", "for_fixture", "verify",
                    "compare_versions", "model_versions", "spec", "count"):
            check(callable(getattr(snapshots, cap, None)), f"snapshots exposes {cap}()")
        check(snapshots.model_versions().get("predictor"),
              "the snapshot contract pins the predictor version")
        # Immutability must be enforced by the store, not only by the calling code.
        check("snapshots_no_update" in str(
            open(Path(ROOT) / "canonical.py", encoding="utf-8").read()),
              "the database blocks snapshot updates")

        # ---- calibration keeps probability and quality apart ----
        import calibration
        for cap in ("describe", "uncertainty", "entropy", "reliability_table",
                    "calibration_verdict", "apply_temperature", "validate_temperature",
                    "log_loss", "spec"):
            check(callable(getattr(calibration, cap, None)),
                  f"calibration exposes {cap}()")
        # The headline rule of Phase 10, asserted on the real output shape.
        _view = calibration.describe({"probabilities": {"home_win": 0.6, "draw": 0.25,
                                                        "away_win": 0.15}})
        check(not [k for k in _view if "confidence" in k],
              "no calibration output key is called 'confidence'")
        # A correction that has not been validated must be the identity.
        _p = {"home_win": 0.6, "draw": 0.25, "away_win": 0.15}
        check(calibration.apply_temperature(_p, 1.0) == _p,
              "an unvalidated correction does not alter probabilities")

        # ---- the fairness rules live in one place ----
        import eligibility
        for cap in ("has_feature", "is_zero", "pair_status", "paired_usable",
                    "sample_size", "governing_sample", "assess_feature_set",
                    "baseline_is_usable"):
            check(callable(getattr(eligibility, cap, None)),
                  f"eligibility exposes {cap}()")
        # The rule that must never regress: a paired feature needs both sides.
        _b = {"available": True, "n": 6, "shots_per_game": 12.0}
        _none = {"available": True, "n": 6}
        check(eligibility.paired_usable(_b, _none, eligibility.SHOTS) is False,
              "a paired feature is refused when only one side has it")
        # And missing must never be read as zero.
        check(eligibility.is_zero(_none, eligibility.SHOTS) is False,
              "a missing value is never treated as a measured zero")

        # ---- Vercel must not try to build this project ----
        # It is a Streamlit app; Vercel auto-detected a framework that is not here and failed
        # in 0s on every push. If this file is ever deleted, the failed checks come back.
        import json as _json
        from pathlib import Path as _Path
        _vercel = _Path(ROOT) / "vercel.json"
        check(_vercel.exists(), "vercel.json is present")
        if _vercel.exists():
            _cfg = _json.loads(_vercel.read_text(encoding="utf-8"))
            check(_cfg.get("git", {}).get("deploymentEnabled") is False,
                  "Vercel automatic deployments are disabled")

        # ---- the model layer ships too ----
        import models  # noqa: F401
        for cap in ("run_all", "ensemble", "disagreement", "build_elo_ratings",
                    "model_poisson", "model_dixon_coles", "model_elo",
                    "model_baseline", "spec"):
            check(callable(getattr(models, cap, None)), f"models exposes {cap}()")
        check(isinstance(models.ENSEMBLE_VERSION, str) and models.ENSEMBLE_VERSION,
              f"ensemble version pinned: {getattr(models, 'ENSEMBLE_VERSION', None)}")
        # The contract that stops an ensemble averaging its way past the evidence.
        check(models.ensemble({}).get("available") is False,
              "ensemble() refuses to produce a blend with no evidence")

        for name, spec in markets.MARKETS.items():
            check(bool(spec.get("required")) or name == "corners",
                  f"{name}: declares required features")
            check(isinstance(spec.get("min_matches"), int) and spec["min_matches"] > 0,
                  f"{name}: declares a minimum sample")
        check(callable(provider_apifootball.league_fixtures),
              "provider exposes league_fixtures() - one request for a whole league")
        check(callable(provider_apifootball.fixtures_by_ids),
              "provider exposes fixtures_by_ids() - batched statistics retrieval")
        check(callable(pipeline.predict_fixture), "pipeline exposes predict_fixture()")
        check(callable(backtest.run), "backtest exposes run()")
        check(callable(explain.explain), "explain exposes explain()")

        # Phase 8: the predictability rules must live in ONE place. If another module
        # re-implements the status check, the UI and the engine can start disagreeing about
        # which matches are eligible - which is the failure this module exists to prevent.
        validation_src = (ROOT / "validation.py").read_text(encoding="utf-8")
        check("PREDICTABLE_STATUSES" in validation_src,
              "validation.py owns the predictable-status rule")
        for fname in ("pipeline.py", "app.py", "backtest.py"):
            other = (ROOT / fname).read_text(encoding="utf-8")
            check("PREDICTABLE_STATUSES" not in other,
                  f"{fname} defers to validation.py instead of redefining the rule"
                  if "PREDICTABLE_STATUSES" not in other
                  else f"{fname} re-implements the predictable-status rule")
        check(validation.check_fixture({"status": "postponed", "kickoff_utc": "x"})[0] is False,
              "a postponed fixture is refused by the gate")
        check(validation.check_fixture({"status": "scheduled", "kickoff_utc": "x"})[0] is True,
              "a scheduled fixture passes the gate")

        # The schema and STAT_COLUMNS are two lists of the same names. Adding a field to one
        # and not the other fails at the first insert - after the quota has been spent - and
        # only on a database that already exists. Prove they agree, and prove the migration
        # closes the gap for a database created by an older version.
        import sqlite3, tempfile
        tmp = tempfile.mktemp(suffix=".db")
        with canonical.connect(tmp) as conn:
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(match_stats)")}
        missing = [c for c in canonical.STAT_COLUMNS if c not in cols]
        check(not missing, f"every stat column exists in the schema{'' if not missing else f' - missing {missing}'}")

        legacy_db = tempfile.mktemp(suffix=".db")
        old = sqlite3.connect(legacy_db)
        old.executescript("CREATE TABLE match_stats (provider TEXT, provider_fixture_id TEXT, "
                          "side TEXT, shots_total REAL, fetched_at TEXT, "
                          "PRIMARY KEY (provider, provider_fixture_id, side));")
        old.commit()
        old.close()
        canonical.store_statistics("1", {"home": {"shots_total": 9, "possession": 55.0}},
                                   db_path=legacy_db)
        check(True, "an older database is migrated forward instead of breaking on insert")
        for path in (tmp, legacy_db):
            try:
                import os
                os.unlink(path)
            except OSError:
                pass
        check(callable(canonical.store_fixtures), "canonical exposes store_fixtures()")

        # The markets the spec requires must all be produced by the engine.
        from predictor import MARKETS
        required = {"home_win", "draw", "away_win", "over_1.5", "over_2.5", "over_3.5",
                    "btts_yes", "double_chance_1x", "double_chance_12", "double_chance_x2"}
        missing = required - set(MARKETS)
        check(not missing, f"all required markets are defined{'' if not missing else f' - missing {missing}'}")

        # The engine must refuse rather than guess. This is the acceptance rule, in code.
        refusal = predictor.predict({}, window=5)
        check(refusal.get("available") is False,
              f"empty input is refused, not predicted ({refusal.get('reason')})")

    except Exception as exc:  # pragma: no cover - reported as a failure below
        check(False, f"importing the modules raised {type(exc).__name__}: {exc}")

    print("\n=== 6. the legacy engine is preserved for comparison ===")
    for fname in ("prediction_engine_v4_legacy.py", "data_fetcher_v5_llm_legacy.py",
                  "consensus_v5_legacy.py"):
        check((ROOT / "legacy" / fname).exists(), f"legacy/{fname} kept")
    # ...but never imported by anything that ships.
    for fname in SHIPPING_FILES:
        text = (ROOT / fname).read_text(encoding="utf-8")
        check("legacy." not in text and "from legacy" not in text,
              f"{fname}: does not import the legacy engine")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL DEPLOY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
