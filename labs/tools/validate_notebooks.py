#!/usr/bin/env python3
"""
Reusable AI-Infra Jupyter Notebook Linter & Isolated Cold-Start Validator
=========================================================================
Checks any `.ipynb` notebook against the Phase-2 Colab-first standalone quality bar:
  1. Schema check (`nbformat.validate`, v4)
  2. Zero incomplete placeholders (`TODO`, `FIXME`, `NotImplementedError`, `pass # fill`)
  3. Standalone portability:
     - Cell 1 (first code cell) contains hardware/Colab auto-detection & bootstrap
     - ZERO repo-local imports (`from labs...`, `from common...`, `sys.path.insert` into repo)
  4. Pedagogical & visual quality:
     - `# ★ 重点` annotations in code cells (>= 2)
     - `matplotlib` visualization code present
     - Colab `#@param` zero-code ablation controls present (>= 1)
     - Real `assert` self-check statements in code cells (>= 2 via Python AST)
     - Valid Python syntax in all code cells (ignoring IPython `%` / `!` magics)
  5. Isolated Cold-Start Execution (`nbclient`):
     - Copies `.ipynb` into a fresh `/tmp/nb_isolated_<rand>/` directory OUTSIDE the repo
     - Strips `PYTHONPATH` so repo modules cannot leak in
     - Executes top-to-bottom via `nbclient` using `labs/.venv` `python3` kernel
     - Verifies 0 cell exceptions and >= 1 embedded `image/png` plot output
     - Reports per-cell & total execution time, PNG count/size, and optional `--save-executed`

Usage:
    /Users/lin/Desktop/ai-infra/labs/.venv/bin/python \
        /Users/lin/Desktop/ai-infra/labs/tools/validate_notebooks.py \
        /Users/lin/Desktop/ai-infra/labs/notebooks/prototypes/proto_A_gpu_flash_triton_profiler.ipynb
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import nbclient
import nbformat
from nbclient.exceptions import CellExecutionError


PLACEHOLDER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("TODO marker", re.compile(r"\bTODO\b")),
    ("FIXME marker", re.compile(r"\bFIXME\b")),
    ("NotImplementedError", re.compile(r"\bNotImplementedError\b")),
    ("pass # fill placeholder", re.compile(r"\bpass\s*#\s*(?:fill|todo|implement)", re.IGNORECASE)),
]

FORBIDDEN_LOCAL_IMPORT_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("local `labs` import", re.compile(r"^\s*(?:from\s+labs(?:\.|\s)|import\s+labs(?:\.|\s|$))", re.MULTILINE)),
    ("local `common` import", re.compile(r"^\s*(?:from\s+common(?:\.|\s)|import\s+common(?:\.|\s|$))", re.MULTILINE)),
    ("repo sys.path hack", re.compile(r"sys\.path\.(?:insert|append)\([^)]*(?:ai-infra|_LABS_ROOT|parents\[)", re.MULTILINE)),
]

HIGHLIGHT_PATTERN = re.compile(r"#\s*★\s*重点")
COLAB_PARAM_PATTERN = re.compile(r"#@param\b")
MATPLOTLIB_PATTERN = re.compile(r"\b(?:matplotlib|pyplot|plt\.)")


@dataclass
class ValidationReport:
    notebook_path: str
    passed: bool = True
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, object] = field(default_factory=dict)

    def fail(self, msg: str) -> None:
        self.passed = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def _strip_ipython_magics(src: str) -> str:
    """Replace IPython line/cell magics (`%...`, `!...`) with blank comments for AST parsing."""
    cleaned: List[str] = []
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        # Cell magic (e.g. %%bash) — cannot be parsed as Python AST
        return ""
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append("# [magic]")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def lint_notebook(nb: nbformat.NotebookNode, nb_path: Path) -> ValidationReport:
    """Run all static schema, standalone, pedagogical, and AST checks."""
    report = ValidationReport(notebook_path=str(nb_path))

    # 1. nbformat v4 schema validation
    try:
        nbformat.validate(nb)
    except nbformat.ValidationError as exc:
        report.fail(f"nbformat.validate failed: {exc.message}")
        return report

    code_cells = [(idx, c) for idx, c in enumerate(nb.cells) if c.cell_type == "code"]
    md_cells = [(idx, c) for idx, c in enumerate(nb.cells) if c.cell_type == "markdown"]
    if not code_cells:
        report.fail("Notebook has 0 code cells.")
        return report

    # 2. Scan code cells
    highlight_count = 0
    param_count = 0
    assert_count = 0
    has_matplotlib = False

    for cell_idx, cell in code_cells:
        src = cell.source or ""

        # Placeholders
        for label, pat in PLACEHOLDER_PATTERNS:
            if pat.search(src):
                report.fail(f"Cell {cell_idx}: found forbidden placeholder ({label}).")

        # Forbidden local imports
        for label, pat in FORBIDDEN_LOCAL_IMPORT_PATTERNS:
            if pat.search(src):
                report.fail(f"Cell {cell_idx}: found forbidden {label} — notebook must be 100% standalone!")

        highlight_count += len(HIGHLIGHT_PATTERN.findall(src))
        param_count += len(COLAB_PARAM_PATTERN.findall(src))
        if MATPLOTLIB_PATTERN.search(src):
            has_matplotlib = True

        # AST syntax check & real assert count
        py_src = _strip_ipython_magics(src)
        if py_src.strip():
            try:
                tree = ast.parse(py_src)
                assert_count += sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
            except SyntaxError as exc:
                report.fail(f"Cell {cell_idx}: Python SyntaxError at line {exc.lineno}: {exc.msg}")

    # 3. Cell 1 (first code cell) hardware/Colab auto-detect check
    first_code_idx, first_code_cell = code_cells[0]
    first_src = first_code_cell.source or ""
    has_hw_detect = any(
        tok in first_src
        for tok in ("torch.cuda.is_available", "get_device_properties", "nvidia-smi")
    )
    has_colab_detect = any(
        tok in first_src
        for tok in ("google.colab", "COLAB_RELEASE_TAG", "IN_COLAB")
    )
    if not has_hw_detect:
        report.fail(f"First code cell (Cell {first_code_idx}): missing GPU/hardware auto-detect (`torch.cuda.is_available` / `get_device_properties` / `nvidia-smi`).")
    if not has_colab_detect:
        report.fail(f"First code cell (Cell {first_code_idx}): missing Colab environment detection/bootstrap (`google.colab` / `COLAB_RELEASE_TAG`).")

    # 4. Pedagogical requirements
    if highlight_count < 2:
        report.fail(f"Expected >= 2 `# ★ 重点` highlight annotations in code cells, found {highlight_count}.")
    if not has_matplotlib:
        report.fail("Missing `matplotlib` chart generation in code cells.")
    if param_count < 1:
        report.fail(f"Expected >= 1 Colab `#@param` zero-code ablation control, found {param_count}.")
    if assert_count < 2:
        report.fail(f"Expected >= 2 `assert` self-check statements in code cells, found {assert_count}.")

    report.stats.update(
        {
            "total_cells": len(nb.cells),
            "code_cells": len(code_cells),
            "markdown_cells": len(md_cells),
            "highlight_annotations": highlight_count,
            "colab_params": param_count,
            "assert_statements": assert_count,
        }
    )
    return report


def _count_outputs(nb: nbformat.NotebookNode) -> Tuple[int, int, int]:
    """Return (png_count, total_png_bytes, text_output_count)."""
    png_count = 0
    png_bytes = 0
    text_count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            out_type = out.get("output_type", "")
            if out_type in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "image/png" in data:
                    png_count += 1
                    b64 = data["image/png"]
                    if isinstance(b64, list):
                        b64 = "".join(b64)
                    png_bytes += int(len(b64) * 3 / 4)
                if "text/plain" in data:
                    text_count += 1
            elif out_type == "stream":
                text_count += 1
    return png_count, png_bytes, text_count


def execute_isolated(
    nb_path: Path,
    report: ValidationReport,
    timeout: int = 300,
    kernel_name: str = "python3",
    save_executed: bool = False,
) -> None:
    """Copy notebook to a clean `/tmp/nb_isolated_<rand>/` outside repo and execute top-to-bottom."""
    base_tmp = "/tmp" if Path("/tmp").is_dir() else None
    tmp_dir = Path(tempfile.mkdtemp(prefix="nb_isolated_", dir=base_tmp))
    try:
        iso_nb_path = tmp_dir / nb_path.name
        shutil.copy2(nb_path, iso_nb_path)

        nb = nbformat.read(iso_nb_path, as_version=4)
        # Clear existing outputs so we strictly test fresh cold-start execution
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None

        # Strip PYTHONPATH so repo-local directories can NEVER leak into isolated kernel
        old_pythonpath = os.environ.pop("PYTHONPATH", None)
        t_start = time.perf_counter()
        cell_timings: List[Tuple[int, float]] = []
        try:
            client = nbclient.NotebookClient(
                nb,
                timeout=timeout,
                kernel_name=kernel_name,
                resources={"metadata": {"path": str(tmp_dir)}},
                allow_errors=False,
            )
            with client.setup_kernel():
                for idx, cell in enumerate(nb.cells):
                    if cell.cell_type != "code":
                        continue
                    c0 = time.perf_counter()
                    client.execute_cell(cell, idx, execution_count=len(cell_timings) + 1)
                    cell_timings.append((idx, time.perf_counter() - c0))
        except CellExecutionError as exc:
            report.fail(f"Isolated execution failed in {tmp_dir}: {exc.ename}: {exc.evalue}\n{exc.traceback}")
            return
        except Exception as exc:  # noqa: BLE001
            report.fail(f"Isolated execution error: {type(exc).__name__}: {exc}")
            return
        finally:
            if old_pythonpath is not None:
                os.environ["PYTHONPATH"] = old_pythonpath

        total_s = time.perf_counter() - t_start
        png_count, png_bytes, text_count = _count_outputs(nb)
        if png_count < 1:
            report.fail("Isolated execution produced 0 embedded `image/png` plot outputs (expected >= 1).")

        # Re-validate executed notebook schema
        try:
            nbformat.validate(nb)
        except nbformat.ValidationError as exc:
            report.fail(f"Executed notebook failed nbformat.validate: {exc.message}")
            return

        if save_executed and report.passed:
            nbformat.write(nb, nb_path)

        report.stats.update(
            {
                "isolated_dir": str(tmp_dir),
                "execution_time_s": round(total_s, 2),
                "cell_timings_s": {f"cell_{i}": round(dt, 2) for i, dt in cell_timings},
                "png_outputs": png_count,
                "png_total_kb": round(png_bytes / 1024.0, 1),
                "text_outputs": text_count,
            }
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def validate_one(
    nb_path: Path,
    do_execute: bool = True,
    timeout: int = 300,
    kernel_name: str = "python3",
    save_executed: bool = False,
) -> ValidationReport:
    if not nb_path.exists():
        rep = ValidationReport(notebook_path=str(nb_path))
        rep.fail(f"File not found: {nb_path}")
        return rep

    nb = nbformat.read(nb_path, as_version=4)
    report = lint_notebook(nb, nb_path)
    if do_execute and report.passed:
        execute_isolated(
            nb_path,
            report,
            timeout=timeout,
            kernel_name=kernel_name,
            save_executed=save_executed,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Lint and isolated cold-start validate AI-Infra Jupyter notebooks")
    parser.add_argument("notebooks", nargs="+", type=Path, help="Path(s) to .ipynb file(s)")
    parser.add_argument("--no-execute", action="store_true", help="Only run static lint checks without nbclient execution")
    parser.add_argument("--timeout", type=int, default=300, help="Per-cell execution timeout in seconds")
    parser.add_argument("--kernel", type=str, default="python3", help="Jupyter kernel name (default: python3)")
    parser.add_argument(
        "--save-executed",
        action="store_true",
        help="Write clean cold-start executed outputs back into the source .ipynb when all checks pass",
    )
    parser.add_argument("--json", action="store_true", help="Output machine-readable JSON summary")
    args = parser.parse_args()

    reports: List[ValidationReport] = []
    all_passed = True
    for p in args.notebooks:
        rep = validate_one(
            p.resolve(),
            do_execute=not args.no_execute,
            timeout=args.timeout,
            kernel_name=args.kernel,
            save_executed=args.save_executed,
        )
        reports.append(rep)
        if not rep.passed:
            all_passed = False

    if args.json:
        payload = [
            {"notebook": r.notebook_path, "passed": r.passed, "errors": r.errors, "warnings": r.warnings, "stats": r.stats}
            for r in reports
        ]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for r in reports:
            status = "PASS" if r.passed else "FAIL"
            print(f"\n[{status}] {r.notebook_path}")
            for k, v in r.stats.items():
                print(f"  - {k}: {v}")
            for w in r.warnings:
                print(f"  ! WARN: {w}")
            for e in r.errors:
                print(f"  x ERROR: {e}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
