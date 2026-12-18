"""Check the archived sessions and likelihoods without fitting or calling a provider."""
import json
import math
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import inv3fast
import run3

BLOCKS = {"A", "B1", "B2", "C", "D", "E", "F", "VH"}


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for suffix in ("A-E", "F_VH"):
            path = ROOT / "data" / f"llm_sessions_raw_blocks_{suffix}.tar.gz"
            with tarfile.open(path, "r:gz") as archive:
                archive.extractall(work, filter="data")

        raw = work / "llm_sessions_A-E"
        extra = work / "llm_sessions_F_VH"
        models = run3.models(raw)
        if len(models) != 10:
            raise ValueError(f"Expected 10 models, found {len(models)}")

        expected = {(extra if b in {"F", "VH"} else raw) / f"llm_{m}_{b}.json": (m, b)
                    for m in models for b in BLOCKS}
        if set(work.rglob("*.json")) != set(expected):
            raise ValueError("Missing or unexpected session files")
        for path, (model, block) in expected.items():
            record = json.loads(path.read_bytes())
            if (record["model"], record["block"]) != (model, block):
                raise ValueError(f"Model or block mismatch in {path.name}")
            keys = ("V", "H") if block == "VH" else ("sessions",)
            if not all(record.get(k) for k in keys):
                raise ValueError(f"Missing records in {path.name}")

        counts = run3.make_tasks(raw, work)
        if counts["fit"] != 650:
            raise ValueError(f"Unexpected task counts: {counts}")
        errors = [inv3fast.check_fast(run3.data(raw, m)["A"]) for m in models]
        if not all(math.isfinite(e) and e < 1e-10 for e in errors):
            raise ValueError(f"Calibration likelihoods disagree: {errors}")
        print(f"OK: {len(models)} models, {len(expected)} files, {counts['fit']} fit tasks")
        print(f"Maximum relative likelihood error: {max(errors):.3g}")


if __name__ == "__main__":
    main()
