"""Build-time helper utilities for Module 4 (Inference Optimization) Jupyter Notebooks.

NOTE: This module is ONLY imported by build scripts under `labs/tools/nb_src/inference/`.
Generated `.ipynb` files under `labs/notebooks/` are 100% standalone and NEVER import
anything from `labs/` or `nb_src/`.
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

REPO_URL = "https://github.com/KurisuZhang/ai-infra-learning"
BRANCH = "main"
NOTEBOOKS_DIR = Path(__file__).resolve().parents[3] / "notebooks"


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


def colab_badge_md(filename: str) -> str:
    colab_url = f"https://colab.research.google.com/github/KurisuZhang/ai-infra-learning/blob/{BRANCH}/labs/notebooks/{filename}"
    github_url = f"{REPO_URL}/blob/{BRANCH}/labs/notebooks/{filename}"
    return (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({colab_url}) "
        f"[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)]({github_url})"
    )


def rtx6000_badge_md(filename: str) -> str:
    github_url = f"{REPO_URL}/blob/{BRANCH}/labs/notebooks/{filename}"
    return (
        f"![RTX PRO 6000 96GB Blackwell Exclusive](https://img.shields.io/badge/RTX%20PRO%206000%20(96GB%20Blackwell)-%E4%B8%93%E5%B1%9E%E5%AE%9E%E9%AA%8C-76B900?logo=nvidia&logoColor=white) "
        f"[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)]({github_url})"
    )


def make_notebook(cells: list[nbf.NotebookNode], gpu_type: str = "L4") -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
        "accelerator": "GPU",
        "colab": {
            "provenance": [],
            "toc_visible": True,
            "gpuType": gpu_type,
        },
    }
    nb.cells = cells
    return nb


def save_notebook(nb: nbf.NotebookNode, filename: str) -> Path:
    NOTEBOOKS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = NOTEBOOKS_DIR / filename
    nbf.validate(nb)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Built & schema-validated: {out_path} ({len(nb.cells)} cells)")
    return out_path
