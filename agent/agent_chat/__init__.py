"""freecode: interactive coding chat on the current directory."""

import os
import sys

# `python -m agent_chat` puts the current directory first on sys.path, so
# a project of the user with its own `src/` or `agent/` package would
# shadow freecode's: drop it before anything imports them, unless it is
# freecode's own root.
_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CWD = os.path.realpath(os.getcwd())
if _CWD != _ROOT:
    sys.path[:] = [path for path in sys.path
                   if os.path.realpath(path or ".") != _CWD]
