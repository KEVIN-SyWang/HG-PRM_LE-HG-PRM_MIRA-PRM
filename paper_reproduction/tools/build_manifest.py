from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "MANIFEST.txt"


def main() -> None:
    rows = ["relative_path\tsize_bytes\tsha256"]
    for path in sorted(candidate for candidate in ROOT.rglob("*") if candidate.is_file()):
        relative = path.relative_to(ROOT)
        if path == DESTINATION or any(
            part in {"__pycache__", ".pytest_cache", ".matplotlib"}
            for part in relative.parts
        ):
            continue
        rows.append(
            f"{relative.as_posix()}\t{path.stat().st_size}\t"
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}"
        )
    DESTINATION.write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
