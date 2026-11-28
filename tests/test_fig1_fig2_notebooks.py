import ast
import json
import shutil
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_code_cells(notebook_path: Path) -> list[str]:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = [
            line
            for line in "".join(cell["source"]).splitlines()
            if not line.lstrip().startswith("%")
        ]
        code = "\n".join(lines).strip()
        if code:
            cells.append(code)
    return cells


def test_fig1_notebook_creates_svg_dir_and_runs(tmp_path, monkeypatch):
    """Running fig1 notebook in a clean copy without pre-existing svg/ succeeds."""
    fig_dir = tmp_path / "paper" / "fig1_introduction"
    fig_dir.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / ".matplotlibrc", tmp_path / ".matplotlibrc")
    nb_copy = fig_dir / "01_create_figure.ipynb"
    shutil.copy2(
        REPO_ROOT / "paper" / "fig1_introduction" / "01_create_figure.ipynb",
        nb_copy,
    )

    monkeypatch.chdir(fig_dir)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    ns: dict = {}
    for code in _load_code_cells(nb_copy):
        ast.parse(code)
        exec(compile(code, str(nb_copy), "exec"), ns)

    assert (fig_dir / "svg" / "time_series_traces.svg").is_file()
    assert (fig_dir / "svg" / "time_series_traces_many.svg").is_file()


def test_fig2_notebook_valid_python_and_no_missing_svg_inputs():
    """Every code cell parses as Python and every SVG input is generated or present."""
    fig2_dir = REPO_ROOT / "paper" / "fig2_ball_throw"
    nb_path = fig2_dir / "01_create_figure.ipynb"
    cells = _load_code_cells(nb_path)

    saved_paths: set[str] = set()
    referenced_svgs: set[str] = set()
    for code in cells:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            arg0 = node.args[0]
            if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
                continue
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "savefig"
            ):
                saved_paths.add(arg0.value)
            elif isinstance(node.func, ast.Name) and node.func.id == "SVG":
                referenced_svgs.add(arg0.value)

    for svg_rel in referenced_svgs:
        # Handle f-string outputs like svg/panel_c_{i}.svg or direct literals.
        assert svg_rel in saved_paths or (fig2_dir / svg_rel).is_file(), (
            f"Missing SVG input {svg_rel!r}"
        )


def test_fig2_notebook_creates_output_dirs_for_panel_a(tmp_path, monkeypatch):
    """Executing fig2 simulator and panel_a cells succeeds without pre-existing png/."""
    fig2_dir = tmp_path / "paper" / "fig2_ball_throw"
    fig2_dir.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / ".matplotlibrc", tmp_path / ".matplotlibrc")
    nb_copy = fig2_dir / "01_create_figure.ipynb"
    shutil.copy2(
        REPO_ROOT / "paper" / "fig2_ball_throw" / "01_create_figure.ipynb",
        nb_copy,
    )

    # Stub optional imports (torch, sbi) so panel_a runs without torch installed.
    fake_torch = types.ModuleType("torch")
    fake_torch.distributions = types.ModuleType("torch.distributions")
    fake_torch.distributions.Exponential = object
    fake_torch.distributions.MultivariateNormal = object
    fake_torch.as_tensor = lambda x, **kwargs: x
    fake_torch.float32 = "float32"
    fake_sbi = types.ModuleType("sbi")
    fake_sbi_inf = types.ModuleType("sbi.inference")
    fake_sbi_inf.NPE = object
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.distributions", fake_torch.distributions)
    monkeypatch.setitem(sys.modules, "sbi", fake_sbi)
    monkeypatch.setitem(sys.modules, "sbi.inference", fake_sbi_inf)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monkeypatch.chdir(fig2_dir)
    monkeypatch.setenv("MPLBACKEND", "Agg")

    # Run through panel_a cell (cells up to the first plt.savefig("png/panel_a.png")).
    cells = _load_code_cells(nb_copy)
    ns: dict = {}
    ran_panel_a = False
    for code in cells:
        exec(compile(code, str(nb_copy), "exec"), ns)
        if "png/panel_a.png" in code:
            ran_panel_a = True
            break

    assert ran_panel_a
    assert (fig2_dir / "svg" / "panel_a.svg").is_file()
    assert (fig2_dir / "png" / "panel_a.png").is_file()
