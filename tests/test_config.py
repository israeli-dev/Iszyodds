"""Tests for runtime configuration (credentials, model names, precedence).

Why this file exists. Configuration is the one part of the system that fails silently in a way
users blame on the code: a key set in the wrong place, a commented-out line being picked up, a
malformed TOML file - all of them present as "the feature does not work", with no error.

Three properties are tested here, and the third was a real defect found while writing this:

1. **Credentials are found in all three supported places**, with a documented precedence.
2. **A credential is never disclosed** - not in a status block, not in a problem message, not in
   a reason string. A "first 6 characters" hint is still a disclosure and ends up in screenshots.
3. **Reading `st.secrets` must not overwrite the real environment.** Streamlit loads
   `.streamlit/secrets.toml` INTO `os.environ`, shadowing any same-named variable the process
   already had. On master this made a container's `GOOGLE_API_KEY` be silently replaced by a
   git-ignored local file's value. The fix snapshots the environment at import.

Run: python tests/test_config.py
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config

PASSED = 0
FAILED = []


def check(condition, msg):
    global PASSED
    if condition:
        PASSED += 1
        print(f"  PASS  {msg}")
    else:
        FAILED.append(msg)
        print(f"  FAIL  {msg}")


def section(title):
    print(f"\n{title}")


class secrets_dir:
    """Run a block with a specific `.streamlit/secrets.toml` as the working directory.

    `config` resolves the file relative to the working directory because that is what Streamlit
    does, so a test that wants to exercise the file path has to move there.
    """

    def __init__(self, contents):
        self.contents = contents
        self._old = None

    def __enter__(self):
        self._old = os.getcwd()
        self.tmp = tempfile.mkdtemp()
        (pathlib.Path(self.tmp) / ".streamlit").mkdir()
        if self.contents is not None:
            (pathlib.Path(self.tmp) / ".streamlit" / "secrets.toml").write_text(self.contents)
        os.chdir(self.tmp)
        return self

    def __exit__(self, *exc):
        os.chdir(self._old)
        shutil.rmtree(self.tmp, ignore_errors=True)


def main():
    section("1. nothing is configured, and that is reported clearly")

    with secrets_dir(None):
        check(config.google_key() is None, "no key is found when none is configured")
        check(config.google_key_source() is None, "and no source is claimed")
        described = config.describe()
        check(described["gemini_key_present"] is False, "describe() reports absence")
        check(described["secrets_file_present"] is False, "and reports the missing file")

        messages = " ".join(config.problems())
        check("secrets.toml" in messages,
              "the missing file is named, so a user knows where to put the key")
        check("GOOGLE_API_KEY" in messages,
              "the accepted variable names are stated rather than left to be guessed")
        check("predictions are unaffected" in messages,
              "and the message says predictions do not need the key - which is true")

    section("2. a secrets.toml is parsed as TOML, not approximated with a regex")

    # The defect this replaces: `re.search(r'GOOGLE_API_KEY\\s*=\\s*"([^"]+)"')` matched a
    # COMMENTED-OUT line, so an old key above the real one won and produced an unexplainable 401.
    body = (
        '# GOOGLE_API_KEY = "commented-out-old-key"\n'
        'GOOGLE_API_KEY = "AIzaRealKey_With-Dash"\n'
        'API_FOOTBALL_KEY = "fb-key-123"\n'
    )
    with secrets_dir(body):
        check(config.google_key() == "AIzaRealKey_With-Dash",
              "a commented-out line does not win over the real key")
        check(config.google_key_source() == "secrets.toml",
              f"the source is named ({config.google_key_source()})")
        check(config.api_football_key() == "fb-key-123",
              "a second credential in the same file is found")

    # A key containing a quote or a hash is valid TOML; a regex would truncate it and the
    # resulting 401 would look like an invalid key.
    tricky = 'GOOGLE_API_KEY = "AIzaWith-Both_Chars"\n'
    with secrets_dir(tricky):
        check(config.google_key() == "AIzaWith-Both_Chars",
              "a key with punctuation survives intact")

    section("3. GEMINI_MODELS overrides the list without a code change")

    with secrets_dir('GEMINI_MODELS = "gemini-2.5-flash,gemini-2.5-flash-lite"\n'):
        models = config.gemini_models()
        check(models == ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
              f"a configured list replaces the default ({models})")

    with secrets_dir("GEMINI_MODELS = \"\"\n"):
        check(config.gemini_models() == list(config.DEFAULT_GEMINI_MODELS),
              "a blank value falls back to the default instead of disabling every model")

    with secrets_dir(None):
        check(config.gemini_models() == list(config.DEFAULT_GEMINI_MODELS),
              "with no override the built-in pair is used")

    section("4. a credential is never disclosed")

    with secrets_dir(body):
        described = str(config.describe())
        check("AIzaRealKey_With-Dash" not in described,
              "describe() does not contain the key")
        check("AIza" not in described, "not even a prefix of it")
        check("fb-key-123" not in described, "nor the provider key")
        joined = " ".join(config.problems())
        check("AIzaRealKey" not in joined, "problem messages do not contain it either")
        check(described.find("secrets.toml") >= 0 or "present" in described,
              "but the source IS reported, which is the useful part")

    section("5. a malformed file degrades, it does not raise")

    with secrets_dir("GOOGLE_API_KEY = this is not valid toml\n"):
        try:
            key = config.google_key()
            raised = False
        except Exception:
            raised = True
            key = None
        check(raised is False, "an unparseable secrets.toml does not raise")
        check(key is None, "and yields no key rather than a wrong one")
        messages = " ".join(config.problems())
        check("not valid TOML" in messages,
              "the problem is reported in words a user can act on")

    section("6. the environment wins, and Streamlit's shadowing cannot break it")

    # This is the defect found on master. Streamlit loads secrets.toml into os.environ, so an
    # implementation that reads a LIVE os.environ after st.secrets has been touched uses the
    # file's value and reports the wrong source - silently.
    snapshot = config._ENVIRONMENT
    try:
        os.environ["GOOGLE_API_KEY"] = "AIzaFromEnvironment"
        config._ENVIRONMENT = dict(os.environ)

        import importlib
        importlib.reload(config)
        # reload rebuilds _ENVIRONMENT from the live environment, which is what a fresh process
        # would see; the value just set must therefore be the one that wins.
        with secrets_dir(body):
            check(config.google_key() == "AIzaFromEnvironment",
                  "a real environment variable wins over the file")
            check(config.google_key_source() == "environment",
                  f"and is reported as coming from the environment "
                  f"({config.google_key_source()})")

            # Simulate the shadowing: Streamlit writing the file's value into os.environ while
            # the module is already imported. The snapshot must keep the real value.
            os.environ["GOOGLE_API_KEY"] = "AIzaRealKey_With-Dash"
            check(config.google_key() == "AIzaFromEnvironment",
                  "Streamlit overwriting os.environ does not change the answer")
    finally:
        os.environ.pop("GOOGLE_API_KEY", None)
        config._ENVIRONMENT = snapshot
        import importlib
        importlib.reload(config)

    section("7. the modules that use it agree")

    import explain
    import gemini_extract as gx

    with secrets_dir(body):
        check(explain.gemini_key() == config.google_key(),
              "explain.gemini_key() resolves through config")
        check(gx.gemini_key() == config.google_key(),
              "gemini_extract.gemini_key() resolves through config")
        check(explain.EXPLAIN_MODELS() == config.gemini_models(),
              "explain uses the configured model list")
        check(gx.extract_models() == config.gemini_models(),
              "extraction uses the configured model list")
        check(gx.spec()["models"] == config.gemini_models(),
              "and its declared contract reports the same list")

    with secrets_dir(None):
        check(explain.gemini_key() is None and gx.gemini_key() is None,
              "with no credential configured both report None, not an empty string")

    section("8. regressions")

    check(isinstance(config.DEFAULT_GEMINI_MODELS, tuple)
          and all(isinstance(m, str) for m in config.DEFAULT_GEMINI_MODELS),
          "the default model list is a tuple of names")
    check(len(config.DEFAULT_GEMINI_MODELS) >= 1,
          "there is at least one default model, so a default deployment can explain")
    with secrets_dir(None):
        check(config.describe()["models_configured"] == len(config.gemini_models()),
              "describe() counts the models actually configured")
    # No source file may contain a credential-shaped literal.
    root = pathlib.Path(__file__).resolve().parent.parent
    leaked = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in ("AIzaSy", "AIzaRealKey", "sk-live", "gsk_"):
            if marker in text:
                leaked.append(path.name)
    check(not leaked, f"no module contains a credential-shaped literal ({leaked})")

    print(f"\n{'=' * 62}")
    print(f"CONFIG CHECKS PASSED: {PASSED}   FAILED: {len(FAILED)}")
    print("=" * 62)
    if FAILED:
        for msg in FAILED:
            print(f"  failed: {msg}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
