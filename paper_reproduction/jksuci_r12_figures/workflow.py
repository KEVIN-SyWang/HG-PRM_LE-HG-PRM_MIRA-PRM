"""Run the R12 figure workflow against an authorized frozen archive."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA256 = "98e3beba70f20f999deefaf0c640be870d51a7e2af042ee9d263d5fc03b7a157"


def verify_archive(archive: Path) -> str:
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    sha256 = digest.hexdigest()
    if sha256 != ARCHIVE_SHA256:
        raise ValueError(f"R3.1 archive SHA-256 mismatch: expected {ARCHIVE_SHA256}, got {sha256}")
    return sha256


def render_all(archive: Path, out: Path) -> None:
    archive = archive.resolve()
    out = out.absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose an output directory that does not exist: {out}")
    verify_archive(archive)
    out.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".r12-figures-", dir=out.parent) as work:
        temp = Path(work)
        stage = temp / "output"
        example_rows = stage / "example_rows"
        env = {**os.environ, "MPLCONFIGDIR": str(temp / "matplotlib")}
        jobs = [
            ("native_examples/select_requests.py", "--archive", archive, "--out", example_rows),
            ("native_examples/render.py", "--data", example_rows, "--out", stage / "examples"),
            ("native_rescue/render.py", "--archive", archive, "--out", stage / "rescue"),
            (
                "timing_variability/render.py", "--archive", archive,
                "--data", stage / "timing_rows", "--out", stage / "timing",
            ),
        ]
        for script, *args in jobs:
            subprocess.run(
                [sys.executable, "-B", str(ROOT / script), *map(str, args)],
                check=True,
                env=env,
            )
        stage.rename(out)

    print(f"R12 figures and source tables written to {out}")
