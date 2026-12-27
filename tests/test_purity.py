import ast
from pathlib import Path
import sys
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "src" / "avalanche"


def violations(source, path):
    tree = ast.parse(source)
    allowed = sys.stdlib_module_names | {"avalanche"}
    if path == LIB / "backend.py":
        allowed |= {"numpy"}
    # Defaults and decorators execute at import time, unlike the function body.
    lazy = {child for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for statement in node.body for child in ast.walk(statement)}
    dynamic = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
            dynamic.update(a.asname or a.name for a in node.names if a.name in dynamic)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [entry.name for entry in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.module in {"backend", "avalanche.backend"} and any(
                    item.name in {"xp", "*"} for item in node.names):
                yield f"{path}:{node.lineno} cached backend"
            if node.level:
                continue
            modules = [node.module]
        elif isinstance(node, ast.Attribute) and node.attr == "xp" and node not in lazy:
            yield f"{path}:{node.lineno} import-time backend lookup"
            continue
        elif isinstance(node, ast.Call):
            if ast.unparse(node.func).split(".")[-1] in dynamic:
                yield f"{path}:{node.lineno} dynamic import"
            continue
        else:
            continue
        for module in modules:
            root = module.split(".")[0]
            if root not in allowed:
                yield f"{path}:{node.lineno} {module}"


def test_library_imports():
    problems = [issue for path in LIB.rglob("*.py")
                for issue in violations(path.read_text(encoding="utf-8"), path)]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("code", [
    "import os, torch as t", "from numpy import array", "from scipy import stats",
    "import cupy", "from avalanche.backend import xp", "__import__('torch')",
    "def f():\n    import tqdm",
])
def test_detect_forbidden_imports(code):
    assert list(violations(code, LIB / "ops" / "backend.py"))


def test_reject_eager_device_import():
    assert list(violations("import cupy", LIB / "backend.py"))


def test_package_contract():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["dependencies"] == ["numpy>=1.26"]
    extras = config["project"]["optional-dependencies"]
    assert extras == {"dev": ["pytest>=8", "matplotlib"]}
    assert (ROOT / ".github/workflows/ci.yml").is_file()


@pytest.mark.parametrize("source", [
    "from ..backend import xp",
    "from avalanche import backend as be\narrays = be.xp",
    "import avalanche.backend as impl\nmatmul = impl.xp.matmul",
    "from importlib import import_module as load\nload('torch')",
    "import importlib as loader\nloader.import_module('torch')",
])
def test_reject_stale_backend_and_dynamic_import_aliases(source):
    assert list(violations(source, LIB / "ops" / "shape.py"))


def test_permit_call_time_lookup():
    source = "from avalanche import backend as be\ndef zeros():\n    return be.xp.zeros(2)"
    assert not list(violations(source, LIB / "ops" / "shape.py"))


@pytest.mark.parametrize("code", ["import cupy", "from cupyx import scatter_add"])
def test_no_optional_device_imports(code):
    assert list(violations("def f():\n    " + code, LIB / "backend.py"))


def test_only_numpy_backend():
    from avalanche import backend as be
    with pytest.raises(ValueError):
        be.set_backend("cupy")
