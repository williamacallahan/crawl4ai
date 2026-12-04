"""Regression coverage for side-effect-free package metadata evaluation."""

import ast
import os
import shutil
import subprocess
import tomllib
from pathlib import Path


def test_setup_build_does_not_create_crawl4ai_cache(tmp_path: Path) -> None:
    env = os.environ | {"CRAWL4_AI_BASE_DIRECTORY": str(tmp_path)}
    repo_root = Path(__file__).resolve().parents[2]
    uv = shutil.which("uv")
    assert uv is not None

    result = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(tmp_path / "dist")],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert list((tmp_path / "dist").glob("*.whl"))
    assert not (tmp_path / ".crawl4ai").exists()


def test_setup_py_python_requires_matches_pyproject() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    tree = ast.parse((repo_root / "setup.py").read_text(encoding="utf-8"))
    python_requires = next(
        kw.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "setup"
        for kw in node.keywords
        if kw.arg == "python_requires" and isinstance(kw.value, ast.Constant)
    )
    assert python_requires == pyproject["project"]["requires-python"]
