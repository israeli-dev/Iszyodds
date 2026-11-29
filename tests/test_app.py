"""Smoke test - actually runs the Streamlit app and renders every tab.

`python tests/test_deploy.py` proves the imports line up; this proves the app *runs*.
Streamlit's AppTest executes app.py the way the server does, so a broken widget, a bad
format string or an exception inside a tab fails the build instead of the deployment.

Run:  python tests/test_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
FAILED: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS  " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def run_app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()


def main() -> int:
    print("=== app renders ===")
    at = run_app()
    check(not list(at.exception), f"app loads without exceptions ({len(at.tabs)} tabs)"
          if not list(at.exception) else f"app raised: {[str(e.value)[:120] for e in list(at.exception)]}")
    check(len(at.tabs) == 6, f"all six tabs present (found {len(at.tabs)})")
    # The data-mode toggle was removed deliberately; a regression would bring it back.
    check(len(at.sidebar.radio) == 0, "no data-mode toggle in the sidebar")

    print("\n=== tabs that react to input ===")
    at.selectbox(key="match_src").set_value("✍️ Manual entry")
    at.button[0].click().run()
    check(not list(at.exception), "Match tab: predict click works"
          if not list(at.exception) else f"predict raised: {[str(e.value)[:120] for e in list(at.exception)]}")

    at2 = run_app()
    at2.button[1].click().run()
    check(not list(at2.exception), "Safe-matches tab: scan click works"
          if not list(at2.exception) else f"scan raised: {[str(e.value)[:120] for e in list(at2.exception)]}")

    at3 = run_app()
    at3.text_input(key="dyn").set_value("predict 2 matches today")
    at3.button[2].click().run()
    check(not list(at3.exception), "Ask tab: natural-language query works"
          if not list(at3.exception) else f"ask raised: {[str(e.value)[:120] for e in list(at3.exception)]}")

    print()
    if FAILED:
        print(f"{len(FAILED)} CHECK(S) FAILED")
        return 1
    print("ALL APP CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
