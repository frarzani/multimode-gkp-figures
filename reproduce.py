"""Build the manuscript figures in an empty staging directory."""

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
drawings = {
    1: "fig1",
    5: "fig_bell_qubit_circuits",
    7: "secVII_schematic",
    13: "fig_ghz_protocols_review",
    14: "fig_ghz_measurements_review",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError(
            "Run without optimization so numerical assertions are enabled."
        )
    if not shutil.which("pdflatex"):
        raise RuntimeError("Install pdfLaTeX with standalone, TikZ and Latin Modern.")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = row.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise RuntimeError(f"Data integrity check failed for {name}")
    os.environ.update(
        MPLBACKEND="Agg",
        SOURCE_DATE_EPOCH="1704067200",
        FORCE_SOURCE_DATE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        for folder in ("plots", "circuits", "data"):
            shutil.copytree(ROOT / folder, base / folder)
        out = base / "build"
        out.mkdir()
        for i in range(1, 15):
            name = f"fig{i:02}"
            print("Building", name, flush=True)
            if i in drawings:
                cmd = [
                    "pdflatex",
                    "-no-shell-escape",
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    "-output-directory=" + str(out),
                    "-jobname=" + name,
                    r"\pdftrailerid{}\input{" + drawings[i] + ".tex}",
                ]
                result = subprocess.run(
                    cmd,
                    cwd=base / "circuits",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                )
                if result.returncode:
                    raise RuntimeError(result.stdout.decode(errors="replace")[-1600:])
            else:
                if i == 6:
                    subprocess.run(
                        [sys.executable, "plots/bell_check.py"], cwd=base, check=True
                    )
                subprocess.run(
                    [sys.executable, "plots/" + name + ".py"], cwd=base, check=True
                )
            if not (out / (name + ".pdf")).read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"No PDF for {name}")
        subprocess.run([sys.executable, "plots/check_values.py"], cwd=base, check=True)
        dest = ROOT / "build"
        dest.mkdir(exist_ok=True)
        for f in [*sorted(out.glob("*.pdf")), out / "single_pulse.json"]:
            shutil.copyfile(f, dest / f.name)
        (dest / "SHA256SUMS").write_text(
            "".join(f"{digest(f)}  {f.name}\n" for f in sorted(out.glob("*.pdf")))
        )
        print("Built all 14 figures in build/")


if __name__ == "__main__":
    main()
