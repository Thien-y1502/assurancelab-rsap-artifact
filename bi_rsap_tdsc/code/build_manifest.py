"""Build SHA256SUMS.txt and verify zero NaNs / empty artifacts across results/."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
CODE_DIR = ROOT / "code"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_csv(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"Empty CSV detected: {path}")
    for idx, r in enumerate(rows):
        for k, v in r.items():
            if v is None:
                raise RuntimeError(f"Null cell in {path} row {idx} col {k}")
            if v.lower() in {"nan", "inf", "-inf"}:
                raise RuntimeError(f"Non-finite value {v!r} in {path} row {idx} col {k}")
    return len(rows)


def audit_json(path: Path) -> None:
    def _check(obj: object, ctx: str) -> None:
        if isinstance(obj, float) and not math.isfinite(obj):
            raise RuntimeError(f"Non-finite float in {path} at {ctx}: {obj}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check(v, f"{ctx}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                _check(v, f"{ctx}[{i}]")

    data = json.loads(path.read_text(encoding="utf-8"))
    _check(data, "$")


def main() -> int:
    result_files = sorted(
        p for p in RESULTS_DIR.iterdir()
        if p.is_file() and p.name != "SHA256SUMS.txt"
    )
    code_files = sorted(
        p for p in CODE_DIR.iterdir()
        if p.is_file() and p.suffix == ".py"
    )
    if not result_files:
        raise RuntimeError("No result files found in results/")

    lines: list[str] = []
    stats_out: list[str] = []
    for p in result_files:
        if p.suffix == ".csv":
            n = audit_csv(p)
            stats_out.append(f"  [OK CSV ] {p.name:42s} ({n:5d} rows)")
        elif p.suffix == ".json":
            audit_json(p)
            stats_out.append(f"  [OK JSON] {p.name:42s} ({p.stat().st_size:7d} bytes)")
        lines.append(f"{sha256_file(p)}  results/{p.name}")

    for p in code_files:
        lines.append(f"{sha256_file(p)}  code/{p.name}")

    manifest_path = RESULTS_DIR / "SHA256SUMS.txt"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Audited & hashed all artifacts:")
    for s in stats_out:
        print(s)
    print(f"Wrote {len(lines)} SHA-256 entries to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
