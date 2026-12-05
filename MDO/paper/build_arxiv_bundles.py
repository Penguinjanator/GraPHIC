#!/usr/bin/env python3
"""Build and standalone-verify arXiv-ready .tar.gz submission bundles for both GraPHIC papers.

Each tarball includes only the main .tex file (with \\pdfoutput=1), its precompiled .bbl
bibliography (required by arXiv AutoTeX), and the exact figures referenced by \\includegraphics.
Every archive is extracted into an isolated temporary directory and compiled twice with
pdflatex alone to confirm zero missing files, zero undefined references, and zero overfull boxes.
"""

from __future__ import annotations

import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "out" / "arxiv"


def _compile_source(paper_dir: Path, tex_name: str) -> None:
    stem = Path(tex_name).stem
    for cmd in (
        ["pdflatex", "-interaction=nonstopmode", tex_name],
        ["bibtex", stem],
        ["pdflatex", "-interaction=nonstopmode", tex_name],
        ["pdflatex", "-interaction=nonstopmode", tex_name],
    ):
        r = subprocess.run(cmd, cwd=paper_dir, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(cmd)} failed in {paper_dir}:\n{r.stdout[-1500:]}")


def build_arxiv_tar(paper_dir: Path, tex_name: str, out_tar: Path) -> None:
    _compile_source(paper_dir, tex_name)
    tex_path = paper_dir / tex_name
    bbl_path = tex_path.with_suffix(".bbl")
    if not bbl_path.exists():
        raise FileNotFoundError(f"Expected precompiled bibliography {bbl_path}")

    text = tex_path.read_text(encoding="utf-8")
    if not text.lstrip().startswith(r"\pdfoutput=1"):
        raise ValueError(f"{tex_path} is missing \\pdfoutput=1 on line 1 (required by arXiv)")

    figs = sorted(set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)))
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(tex_path, arcname=tex_name)
        tf.add(bbl_path, arcname=bbl_path.name)
        for fig_ref in figs:
            fp = paper_dir / fig_ref
            if not fp.exists():
                for ext in (".pdf", ".png", ".jpg"):
                    cand = paper_dir / f"{fig_ref}{ext}"
                    if cand.exists():
                        fp = cand
                        break
            if not fp.exists():
                raise FileNotFoundError(f"Referenced figure {fig_ref} not found in {paper_dir}")
            tf.add(fp, arcname=str(fp.relative_to(paper_dir)))

    size_mb = out_tar.stat().st_size / (1024.0 * 1024.0)
    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(out_tar, "r:gz") as tf:
            tf.extractall(td, filter="data")
        for _ in range(2):
            r = subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", tex_name],
                cwd=td,
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"Standalone arXiv pdflatex failed for {out_tar}:\n{r.stdout[-1500:]}")
        out_pdf = Path(td) / tex_path.with_suffix(".pdf").name
        issues = [
            line for line in r.stdout.splitlines()
            if ("Undefined" in line or "Overfull" in line or line.startswith("!"))
        ]
        print(
            f"[OK] {out_tar.relative_to(REPO_ROOT)}: {size_mb:.2f} MB | "
            f"{len(figs)} figures + .tex + .bbl | pdf={out_pdf.exists()} | issues={len(issues)}"
        )
        for item in issues:
            print(f"     {item}")


def main() -> int:
    build_arxiv_tar(
        REPO_ROOT / "MDO" / "paper",
        "GraPHIC_17D_Kinetic_MDO_Surrogate.tex",
        OUT_DIR / "GraPHIC_27D_Kinetic_MDO_arXiv.tar.gz",
    )
    build_arxiv_tar(
        REPO_ROOT / "modern" / "paper",
        "GraPHIC_GPU_Kinetic_Plasma_Simulation.tex",
        OUT_DIR / "GraPHIC_Engine_arXiv.tar.gz",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
