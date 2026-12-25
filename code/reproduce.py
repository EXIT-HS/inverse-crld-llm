"""Verify the paper's selected fits against the raw sessions and regenerate tables."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import zipfile

import evalF
import inv3
import postprocess
import run3

DATA = Path(__file__).resolve().parents[1] / "data"
HASHES = {
    "llm_sessions_raw_blocks_A-E.tar.gz": "20398d1e9449b558c0de27e8a8a6ec556db32a9c1687257709bb06e93deb7556",
    "llm_sessions_raw_blocks_F_VH.tar.gz": "140aeb7dd70021a679731429c3a7a7f0f64082960c3d14ee2787e8eb07c70fe4",
    "analysis_results.zip": "622ebecfeff97ddf4958ebc3b23e046470507d80806ad573410d9ae10fb91535",
}


def unpack(work):
    for name, expected in HASHES.items():
        path = DATA / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archive checksum mismatch for {name}")
        if name.endswith(".gz"):
            with tarfile.open(path) as archive:
                archive.extractall(work, filter="data")
    results = work / "results"
    results.mkdir()
    with zipfile.ZipFile(DATA / "analysis_results.zip") as archive:
        for stage in [*run3.FN, "optcheck_verify5"]:
            name = f"{stage}.json"
            (results / name).write_bytes(archive.read(name))
    return work / "llm_sessions_A-E", work / "llm_sessions_F_VH", results


def check_score(label, actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-10):
        raise ValueError(f"{label}: computed {actual}, saved {expected}")


def verify(raw, extra, results):
    models = run3.models(raw)
    expected = {(m, c, f) for m in models for c in inv3.CLASSES for f in [None, *range(12)]}
    fits = run3.load_stage(results, "fit")
    for row in fits:
        m, c, fold, u = row["model"], row["cls"], row["fold"], row["u"]
        expected.remove((m, c, fold))
        blocks = run3.data(raw, m)
        train = blocks["A"]
        if fold is None:
            checks = {b: (eps, None, row["eval"][b]) for b, eps in blocks.items()}
            if c == "BL":
                for b in ("C", "D"):
                    checks[b + "_Np2"] = blocks[b], 2.0, row["eval"][b + "_Np2"]
        else:
            sids, by = run3.sessions_of(train)
            heldout = sids[fold]
            if row["heldout"]["sid"] != heldout:
                raise ValueError(f"Wrong held-out session for {m} {c} fold {fold}")
            train = [ep for ep in train if ep["sid"] != heldout]
            checks = {heldout: (by[heldout], None, row["heldout"])}
        check_score((m, c, fold), inv3.negll_slow(c, u, train), row["nll"])
        check_score("training count", inv3.n_obs(train), row["n"])
        for b, (eps, size, saved) in checks.items():
            check_score((m, c, b), -inv3.negll_slow(c, u, eps, size), saved["ll"])
            check_score("evaluation count", inv3.n_obs(eps), saved["n"])
    if expected:
        raise ValueError(f"Missing {len(expected)} fits")
    evalF.main([results, extra])
    full = {(r["model"], r["cls"]): r["u"] for r in fits if r["fold"] is None}
    for r in run3.load_stage(results, "evalF"):
        m, c = r["model"], r["cls"]
        u = full[m, c]
        check_score((m, c, "F"), -inv3.negll_slow(c, u, run3.data(extra, m)["F"]), r["ll"])
    print(f"Verified {len(fits)} full and cross-validation fits, including transfer scores.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Fresh directory for numbers.json and CSVs")
    out = parser.parse_args().output
    if out.exists() and any(out.iterdir()):
        parser.error(f"Choose an empty directory instead of {out}")
    with TemporaryDirectory() as tmp:
        raw, extra, results = unpack(Path(tmp))
        verify(raw, extra, results)
        postprocess.main([raw, extra, results, out])
    numbers = json.loads((out / "numbers.json").read_bytes())
    print(f"{numbers['n_sessions']} sessions, {numbers['n_decisions_game']} game responses, "
          f"{numbers['vh_n_calls']} validity/probe responses, {len(list(out.glob('*.csv')))} tables")


if __name__ == "__main__":
    main()
