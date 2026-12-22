"""The packages build on each other in one direction only, and nothing imports a script."""
import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "deeprubik"

# lowest first; a package may import itself and anything before it
LAYERS = [{"utils", "base"}, {"sim"}, {"algebra"}, {"io"}, {"factories"}, {"nnets", "pathfinding", "updaters"}, {"heuristics"},
          {"ladder"}, {"puzzles"}, {"whole"}, {"tokens"}, {"export"}, {"solvers"}, {"cli"}]
LEVEL = {name: i for i, layer in enumerate(LAYERS) for name in layer}

MODULES = sorted(p for p in PACKAGE.rglob("*.py") if p.parent != PACKAGE)


def package_imports(path: Path) -> list[tuple[int, str]]:
    """(line, package) of every import of the package in a file, inside functions too, but not those for type checking."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = {id(n) for node in ast.walk(tree) if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test)
            for n in ast.walk(node)}
    out = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else \
            [a.name for a in node.names] if isinstance(node, ast.Import) else []
        for name in names:
            parts = name.split(".")
            if parts[0] == "deeprubik" and len(parts) > 1:
                out.append((node.lineno, parts[1]))
            assert parts[0] not in ("scripts", "tests"), f"{path}:{node.lineno} imports {name}"
    return out


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.relative_to(PACKAGE).as_posix())
def test_a_module_only_imports_layers_below_its_own(path: Path) -> None:
    own = path.relative_to(PACKAGE).parts[0].removesuffix(".py")
    level = LEVEL[own]
    wrong = [f"line {line}: {other}" for line, other in package_imports(path) if LEVEL[other] > level]
    assert not wrong, f"{own} may not import {wrong}"
