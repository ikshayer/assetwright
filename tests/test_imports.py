"""Workers run inside Blender or a model's own Python, so no other test imports them."""

import ast
from pathlib import Path

import assetwright

PACKAGE = Path(assetwright.__file__).parent


def names_in(path: Path) -> set[str]:
    """What a module defines or imports at its top level; for a package, its modules."""
    if path.is_dir():
        return {p.stem for p in path.iterdir()}
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import | ast.ImportFrom):
            names |= {alias.asname or alias.name for alias in node.names}
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {n.id for target in targets for n in ast.walk(target) if isinstance(n, ast.Name)}
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
    return names


def test_everything_imported_from_the_package_exists():
    missing = []
    for path in PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "assetwright":
                source = PACKAGE.joinpath(*node.module.split(".")[1:])
                known = names_in(source if source.is_dir() else source.with_suffix(".py"))
                missing += [f"{path.name}: {node.module}.{alias.name}"
                            for alias in node.names if alias.name not in known]
    assert missing == []
