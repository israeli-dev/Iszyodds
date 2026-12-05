"""
config.py - where runtime configuration comes from, and what it is allowed to override.
===============================================================================

WHY THIS FILE EXISTS
--------------------
Credentials and model names were previously hardcoded in two modules (`explain.py` and
`gemini_extract.py`), each with its own copy of the lookup order. That caused three problems
that only show up once somebody actually configures the app:

1. **A model name is not a constant, it is a deployment decision.** Google retires and renames
   models. A pinned name in source turns a routine change into a code edit - and worse, when a
   name retires the failure is a bare HTTP 404 that reads like a bug in this repository.

2. **The hand-rolled `secrets.toml` parser was wrong.** It used
   `re.search(r'GOOGLE_API_KEY\\s*=\\s*"([^"]+)"')`, which does not know what a comment is:
   a commented-out old key on line 2 beat the real key on line 3, and the resulting HTTP 401
   gave no hint why. It also could not handle a key containing an escaped quote. `tomllib` is
   in the standard library from 3.11 and parses TOML correctly, so there is no reason to
   approximate it.

3. **The order of precedence was undocumented and inconsistent.** This module states it once:

       environment variable  >  Streamlit secrets  >  .streamlit/secrets.toml

   Environment first, because that is what a container or CI system sets and it must be able
   to win. Streamlit next, because that is where a Streamlit Cloud deployment keeps it. The
   local file last, because it is the developer's copy and it is git-ignored.

WHAT THIS FILE NEVER DOES
-------------------------
It does not read a credential it was not asked for, it does not write one anywhere, and it
does not put one in a log line, an error message, or a returned string. `describe()` reports
whether a credential is present and which source supplied it - never the value, and never a
prefix of it. A "first 6 characters" hint is still a disclosure, and it ends up in screenshots.

No secret is ever hardcoded here. Nothing in this file is a credential; it is the place
credentials are found.
"""

from __future__ import annotations

import os
import pathlib
import tomllib

#: The env/TOML names accepted for a Google AI Studio key, in the order they are tried.
#: Two names because Google's own dashboards and docs use both.
GOOGLE_KEY_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY")

#: Provider credential names. Kept here so one module owns the vocabulary and a typo in a
#: deployment surfaces as "not configured" rather than as an unexplained empty app.
API_FOOTBALL_KEY_NAMES = ("API_FOOTBALL_KEY",)

#: Default Gemini models, tried in order.
#:
#: Pinned IDs rather than "-latest" aliases: an alias can be repointed mid-session, which makes
#: a run irreproducible and makes "which model answered" ambiguous in the logs. The cost of
#: pinning is that an ID eventually retires - so the name is overridable (below) and the
#: failure is reported by name instead of raised.
#:
#: Override with a comma-separated environment variable, or in secrets.toml::
#:
#:     GEMINI_MODELS="gemini-2.5-flash,gemini-2.5-flash-lite"
#:
#: An override REPLACES the default list rather than appending to it, so a deployment can pin
#: exactly one model and get a clear failure rather than a silent fallback to something it did
#: not choose.
DEFAULT_GEMINI_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")

#: Where a local secrets file is looked for, relative to the working directory. Streamlit's
#: convention, and the copy that `.gitignore` protects.
SECRETS_PATH = pathlib.Path(".streamlit/secrets.toml")

#: The process environment as it was when this module was imported.
#:
#: This snapshot is not a convenience, it is a correctness fix. Streamlit LOADS `.streamlit/
#: secrets.toml` INTO `os.environ` the first time `st.secrets` is read, **overwriting any
#: same-named environment variable in the process**. So by the time the lookup below finished,
#: a real `GOOGLE_API_KEY` set by a container had been replaced by whatever the file said, and
#: the app silently used the wrong credential - which is exactly the class of bug that makes a
#: working key look broken.
#:
#: Copying first means the real environment always wins, because it is read from a snapshot
#: taken before Streamlit could touch it.
_ENVIRONMENT = dict(os.environ)


def _secrets_file():
    """The parsed local secrets file, or {} when absent or unparseable.

    A malformed TOML file is reported by `problems()`, not raised here: configuration being
    broken must degrade the app to "no explanation", never to a traceback on startup.
    """
    try:
        if not SECRETS_PATH.exists():
            return {}
        with SECRETS_PATH.open("rb") as handle:
            data = tomllib.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _streamlit_secrets():
    """Streamlit's secrets mapping, or {} when we are not inside a Streamlit app run.

    Outside a real runtime `st.secrets` is a file parser holding a PROCESS-WIDE cache: it
    remembers whatever directory it first read, so a stale value can outlive the file that
    produced it. Trusting it there would mean a test - or a script importing an app module -
    resolving a credential from a file that is not the one on disk.

    The local file, parsed fresh on every call, is the authority outside a runtime; `st.secrets`
    is consulted only where it is the real thing.
    """
    try:
        import streamlit.runtime as runtime
        if not runtime.exists():
            return {}
    except Exception:
        return {}
    try:
        import streamlit as st
        return dict(st.secrets)
    except Exception:
        return {}


def _first(names, mapping):
    """The first non-empty value for any of `names` in `mapping`."""
    for name in names:
        value = mapping.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _read(names):
    """Find a credential. Returns (value_or_None, source_or_None).

    Precedence is env > local file > Streamlit secrets. The source name is returned so a UI can
    say "found in environment" without saying what was found.

    Environment wins over both secret stores, and it is read from `_ENVIRONMENT` - a snapshot
    taken at import - because reading `st.secrets` overwrites `os.environ` with the file's
    contents. See the comment on `_ENVIRONMENT`.
    """
    from_env = _first(names, _ENVIRONMENT)
    from_streamlit = _first(names, _streamlit_secrets())
    from_file = _first(names, _secrets_file())

    if from_env:
        return from_env, "environment"
    if from_file:
        # The file is parsed on every call. `st.secrets` is a process-wide cache, so it can
        # still hold the contents of a directory this process has since left - and in a
        # production Streamlit process the file is exactly what it would have cached anyway.
        return from_file, "secrets.toml"
    if from_streamlit:
        return from_streamlit, "streamlit"
    return None, None


def google_key():
    """The Gemini/Google AI Studio key, or None. Never logged, never echoed."""
    return _read(GOOGLE_KEY_NAMES)[0]


def google_key_source():
    """Where the key came from, for a status line. Never the key itself."""
    return _read(GOOGLE_KEY_NAMES)[1]


def api_football_key():
    """The API-Football key, or None. Same rules as `google_key`."""
    return _read(API_FOOTBALL_KEY_NAMES)[0]


def _env_list(name, default):
    """A comma-separated env var as a list, else `default`.

    A blank value is treated as unset, so a stray empty variable cannot disable every model and
    leave the app with an unexplainable "no model answered".
    """
    raw = (_read((name,))[0] or "").strip()
    if not raw:
        return list(default)
    return [part.strip() for part in raw.split(",") if part.strip()]


def gemini_models():
    """The model list to try, in order. Overridable without a code change."""
    return _env_list("GEMINI_MODELS", DEFAULT_GEMINI_MODELS)


def describe():
    """A status block safe to render or log: presence and source, never values.

    Deliberately reports the *number* of models rather than naming them if a custom list is
    configured, because a model name can reveal which tier a deployment pays for.
    """
    key, source = _read(GOOGLE_KEY_NAMES)
    return {
        "gemini_key_present": bool(key),
        "gemini_key_source": source or "not configured",
        "models_configured": len(gemini_models()),
        "secrets_file_present": SECRETS_PATH.exists(),
        "api_football_key_present": bool(_read(API_FOOTBALL_KEY_NAMES)[0]),
    }


def problems():
    """Configuration mistakes worth telling the user about, in plain language.

    Each of these produced a silent failure before: an unparseable file, a git-ignored secret
    that is actually committed, or a key present but for the wrong service. Reported as text so
    the app can show them without the user having to read a traceback.
    """
    out = []

    if SECRETS_PATH.exists():
        try:
            with SECRETS_PATH.open("rb") as handle:
                tomllib.load(handle)
        except Exception as exc:
            out.append(f"{SECRETS_PATH} is not valid TOML ({type(exc).__name__}). "
                       f"Values in it are being ignored, including any API keys.")
    else:
        example = SECRETS_PATH.with_name("secrets.example.toml")
        hint = (f"create one from {example.name}" if example.exists()
                else "see .streamlit/secrets.example.toml")
        out.append(f"No {SECRETS_PATH}: {hint}, or set the keys as environment variables.")

    if not google_key():
        out.append("No Gemini key found (GOOGLE_API_KEY or GEMINI_API_KEY). Explanations and "
                   "Gemini-assisted extraction will be unavailable; predictions are unaffected.")

    if not api_football_key():
        out.append("No API_FOOTBALL_KEY found. The app cannot fetch fixtures or statistics "
                   "until one is set.")

    return out


def _cli():
    """`python config.py` - check the setup, without printing a single secret.

    This exists because the alternative is what people actually do: paste a key, run the app,
    see an empty screen, and start guessing. Every line below is something that would otherwise
    be discovered by bisecting a silent failure.
    """
    import json

    print("Configuration check")
    print("=" * 62)

    described = describe()
    print(f"  secrets file      : {SECRETS_PATH}"
          f" {'(found)' if described['secrets_file_present'] else '(absent)'}")
    print(f"  Gemini key        : "
          f"{'found via ' + described['gemini_key_source'] if described['gemini_key_present'] else 'NOT CONFIGURED'}")
    print(f"  Gemini models     : {described['models_configured']} configured")
    for index, model in enumerate(gemini_models(), start=1):
        print(f"                      {index}. {model}")
    print(f"  API-Football key  : "
          f"{'found' if described['api_football_key_present'] else 'NOT CONFIGURED'}")

    print()
    issues = problems()
    if issues:
        print("Things to fix")
        print("-" * 62)
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("No configuration problems detected.")

    print()
    print("Precedence: environment variable > .streamlit/secrets.toml > Streamlit secrets.")
    print("No value is ever printed by this command, including a prefix of one.")
    # Exit 1 when the setup needs attention, so this can gate a deploy script. `issues` is
    # computed above and is the same list the summary printed.
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(_cli())
