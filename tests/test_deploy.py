"""Deployment guard - runs in CI before the app is deployed.

The failure this prevents
------------------------
Streamlit Cloud showed:

    File "/mount/src/iszyodds/app.py", line 39, in <module>
        from v3_logic import ... DataQualityError, data_confidence
    ImportError: cannot import name 'DataQualityError' from 'v3_logic'

The import line was only where the error *surfaced*. The real cause was app.py (new) being
deployed against an older v3_logic.py (stale checkout), so a name the app needs did not
exist. Nothing in the repo caught that, because the modules were never imported together.

These tests fail loudly instead:

1. every name app.py imports from the local modules must actually exist;
2. every third-party import must be declared in requirements.txt;
3. the app must survive being imported (catches syntax and module-level errors).

Run:  python tests/test_deploy.py
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Modules that live IN THIS REPOSITORY. They are imported like third-party packages but are
# not installed from PyPI, so the requirements check must skip them (v5.0.0 added sources.py
# and consensus.py; listing them here is what keeps the dependency guard honest).
LOCAL_MODULES = {"v3_logic", "data_fetcher_v4_3_2", "sources", "consensus"}
FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def defined_names(path: Path) -> set[str]:
    """Top-level names a module defines (functions, classes, assignments)."""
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


def imported_names(path: Path) -> dict[str, list[str]]:
    """{local_module: [names imported from it]} for `from module import ...` statements."""
    out: dict[str, list[str]] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module in LOCAL_MODULES:
            out.setdefault(node.module, []).extend(a.name for a in node.names)
    return out


def third_party_modules(path: Path) -> set[str]:
    std = set(sys.stdlib_module_names)
    mods: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split(".")[0])
    return {m for m in mods if m not in std and m not in LOCAL_MODULES}


def declared_requirements() -> set[str]:
    req = ROOT / "requirements.txt"
    names = set()
    for line in req.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            # "streamlit>=1.30" -> "streamlit"
            names.add(line.replace(">=", "=").replace("==", "=").split("=")[0].strip().lower())
    return names


def main() -> int:
    print("=== 1. app.py imports exist in the local modules ===")
    for module, names in imported_names(ROOT / "app.py").items():
        available = defined_names(ROOT / f"{module}.py")
        for name in names:
            check(name in available,
                  f"{module}.{name} exists" if name in available
                  else f"{module}.{name} is imported by app.py but NOT defined -> ImportError")

    print("\n=== 2. every third-party import is in requirements.txt ===")
    declared = declared_requirements()
    for fname in ("app.py", "v3_logic.py", "data_fetcher_v4_3_2.py", "sources.py", "consensus.py"):
        for mod in sorted(third_party_modules(ROOT / fname)):
            check(mod.lower() in declared,
                  f"{fname}: '{mod}' declared in requirements.txt"
                  if mod.lower() in declared
                  else f"{fname}: '{mod}' is imported but MISSING from requirements.txt")

    print("\n=== 3. no football-website API key or client (v5.0.0) ===")
    # The whole point of v5.0.0: the project runs on free open data plus multi-model recall.
    # A stray API-Football key, header or base URL anywhere means the removal regressed.
    api_football_markers = ("x-apisports-key", "api-sports.io", "API_FOOTBALL_KEY")
    for fname in ("app.py", "v3_logic.py", "data_fetcher_v4_3_2.py", "sources.py", "consensus.py"):
        text = (ROOT / fname).read_text(encoding="utf-8")
        hits = [m for m in api_football_markers if m in text]
        check(not hits,
              f"{fname}: no API-Football key/client"
              if not hits else f"{fname}: still references API-Football {hits}")

    print("\n=== 3b. no local-model path (v5.2.0) ===")
    # Ollama was removed because on a hosted app localhost is the SERVER, not the user's
    # machine - the probe could only ever fail. A stray localhost call would reintroduce a
    # guaranteed failure (and a hang) on every page load.
    ollama_markers = ("localhost:11434", "127.0.0.1:11434", "ollama run", "try_ollama")
    for fname in ("app.py", "v3_logic.py", "data_fetcher_v4_3_2.py", "sources.py", "consensus.py"):
        text = (ROOT / fname).read_text(encoding="utf-8")
        hits = [m for m in ollama_markers if m in text]
        check(not hits,
              f"{fname}: no local-model (Ollama) path"
              if not hits else f"{fname}: still references the local model {hits}")

    print("\n=== 4. modules import cleanly together ===")
    sys.path.insert(0, str(ROOT))
    try:
        import v3_logic  # noqa: F401
        import data_fetcher_v4_3_2  # noqa: F401
        import sources  # noqa: F401
        import consensus  # noqa: F401
        check(hasattr(v3_logic, "MODEL_VERSION"), f"v3_logic imports (version {v3_logic.MODEL_VERSION})")
        check(hasattr(v3_logic, "data_confidence"), "v3_logic exposes data_confidence()")
        check(hasattr(v3_logic, "DataQualityError"), "v3_logic exposes DataQualityError")
        check(callable(getattr(sources, "fetch_fixtures_date", None)), "sources exposes fetch_fixtures_date()")
        check(callable(getattr(sources, "result_anchor", None)), "sources exposes result_anchor()")
        check(callable(getattr(consensus, "merge_sources", None)), "consensus exposes merge_sources()")
        check(data_fetcher_v4_3_2.VERIFIED_SOURCES.keys() == {"football-data", "thesportsdb"},
              "VERIFIED_SOURCES lists the two free open-data providers")
        # The trust ladder must map each label to its OWN level - no two rungs collapsing
        # into one word, which would let a disputed pick read like a checked one.
        ladder = [v3_logic.data_confidence([{"source": s}]) for s in
                  ("consensus-verified", "consensus-checked", "consensus-single",
                   "consensus-disputed")]
        check(len(set(ladder)) == 4, f"data_confidence() reports 4 distinct levels {ladder}")
        check(ladder[-1] == "disputed", f"the disputed rung is its own word ({ladder[-1]})")
    except Exception as exc:  # pragma: no cover - reported as a failure below
        check(False, f"importing the modules raised {type(exc).__name__}: {exc}")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL DEPLOY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
