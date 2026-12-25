"""Every file under ``examples/`` imports what exists today.

An example is the first thing a reader runs, and nothing else in this repository imports it: a
module renamed in a sibling library breaks it in silence. Importing one runs no model and opens no
connection, since each starts its work under ``if __name__ == "__main__"``.

The siblings are not dependencies of this library. Where one is not installed the import is a skip
that names it; a sibling that IS installed and no longer has the module or the name is a failure.
The names taken from this library are checked either way, without importing the example.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
from pathlib import Path

import pytest

_EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
_FILES = sorted(_EXAMPLES.rglob("*.py"))
#: What an example may need that ``pip install -e ".[dev]"`` does not bring.
_SIBLINGS = ("cogno_anima", "cogno_synapse", "httpx")


def _imports(path: Path) -> "list[tuple[str, tuple[str, ...]]]":
    """``(module, names)`` for each import statement of the file."""
    found: "list[tuple[str, tuple[str, ...]]]" = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.append((node.module, tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.Import):
            found += [(alias.name, ()) for alias in node.names]
    return found


def test_there_is_an_example_to_import():
    assert _FILES, "the scan found no example: it would pass by importing nothing"


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.name)
def test_an_example_imports(path):
    needed = {module.split(".")[0] for module, _ in _imports(path)}
    absent = [name for name in _SIBLINGS if name in needed and importlib.util.find_spec(name) is None]
    if absent:
        pytest.skip(f"{path.name} needs {', '.join(absent)}, not installed here")
    spec = importlib.util.spec_from_file_location(f"_example_{path.stem}", path)
    assert spec and spec.loader
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.name)
def test_an_example_takes_from_this_library_only_what_it_has(path):
    ours = [(m, names) for m, names in _imports(path) if m.split(".")[0] == "cogno_engram"]
    assert ours, f"{path.name} does not use the library it is an example of"
    for module, names in ours:
        loaded = importlib.import_module(module)
        missing = [n for n in names if not hasattr(loaded, n)
                   and importlib.util.find_spec(f"{module}.{n}") is None]
        assert not missing, f"{path.name}: {module} has no {missing}"
