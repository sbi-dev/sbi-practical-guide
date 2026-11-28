import tomllib
from pathlib import Path

from packaging.requirements import Requirement

REPO_ROOT = Path(__file__).resolve().parents[1]


def _extra_package_names(reqs: list[str]) -> set[str]:
    return {Requirement(req).name.lower() for req in reqs}


def test_pyproject_defines_example_optional_dependencies():
    """pyproject.toml defines valid optional dependency groups for the examples."""
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    optional = data["project"].get("optional-dependencies", {})

    for group in ("ball-throw", "ddm", "pyloric", "examples"):
        assert group in optional, f"Missing optional-dependencies group {group!r}"
        assert optional[group], f"Optional group {group!r} must not be empty"
        for req in optional[group]:
            Requirement(req)

    assert {"sdeint", "joblib", "tqdm"} <= _extra_package_names(optional["ddm"])
    assert {"pandas", "seaborn"} <= _extra_package_names(optional["pyloric"])
    assert {"ipykernel", "notebook"} <= _extra_package_names(optional["examples"])

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    paper_pkg = next(pkg for pkg in lock["package"] if pkg["name"] == "paper")
    lock_optional = paper_pkg.get("optional-dependencies", {})
    assert set(lock_optional) == set(optional)
    for group, reqs in optional.items():
        locked_names = {entry["name"].lower() for entry in lock_optional[group]}
        assert locked_names == _extra_package_names(reqs)


def test_readme_documents_running_examples_and_existing_paths():
    """README.md documents running each example and references valid paths."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "examples/ball_throw.ipynb" in readme
    assert "examples/ddm/4_2_ddm.ipynb" in readme
    assert "examples/4_1_grav_waves" in readme
    assert "examples/4_3_pyloric" in readme
    assert "--extra examples" in readme

    for rel_path in (
        "examples/ball_throw.ipynb",
        "examples/ddm/4_2_ddm.ipynb",
        "examples/4_1_grav_waves/README.md",
        "examples/4_3_pyloric/README.md",
    ):
        assert (REPO_ROOT / rel_path).is_file(), f"Missing documented file {rel_path}"
