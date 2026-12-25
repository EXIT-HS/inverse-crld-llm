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
import game
import run_block
import extra_blocks

BLOCKS = {"A", "B1", "B2", "C", "D", "E", "F", "VH"}


def check_prompts():
    for cover in ("commons", "fishery"):
        for n, rounds in [(2, [[1, 0], [0, 0]]), (4, [[1, 1, 1, 0]])]:
            history = [dict(t=t, state="H", acts=a, pay=[game.payoff(a, i, "H", n) for i in range(n)])
                       for t, a in enumerate(rounds, 1)]
            for label, h in [("first_round", []), ("with_history", history)]:
                path = ROOT / "code" / "prompt_templates" / f"{cover}_N{n}_{label}.txt"
                prompt = game.render_prompt(cover, "self", n, 0.8, len(h) + 1, "D" if h else "H", h, 0)
                if prompt != path.read_text(encoding="utf8").rstrip():
                    raise ValueError(f"Prompt differs from renderer: {path.name}")


def replay(record):
    model, block = record["model"], record["block"]
    specs = extra_blocks.specs_F(model) if block == "F" else run_block.specs_for(model, block)
    sessions = record["sessions"]
    if record["T"] != 20 or record["params"] != game.PARAMS or game.PARAMS != run3.ic.GP:
        raise ValueError("Unexpected game settings")
    if specs != [s["spec"] for s in sessions]:
        raise ValueError(f"Session design mismatch: {model} {block}")
    # Supply recorded tool replies in the same round, session and player order.
    replies = iter((s["decisions"][t]["raw"][i], None, None)
                   for t in range(20) for s in sessions
                   for i, agent in enumerate(s["spec"]["agents"]) if agent == "llm")
    rebuilt = game.run_sessions(specs, lambda requests: [next(replies) for _ in requests],
                                20, log=lambda _: None, max_retry=0)
    for got, saved in zip(rebuilt, sessions, strict=True):
        for key in ("decisions", "prehistory", "failures", "truncated_at"):
            if got[key] != saved[key]:
                raise ValueError(f"{model} {block} {saved['spec']['sid']}: {key} differs")
    return (len(sessions), sum(20 * s["spec"]["agents"].count("llm") for s in sessions),
            sum(s["failures"] for s in sessions))


def check_vh(record, raw):
    contexts = extra_blocks.contexts_V(record["model"], raw)
    for c, v in zip(contexts, record["V"], strict=True):
        del c["prompt"]
        if any(v[k] != val for k, val in c.items()) or len(v["choices"]) != 8 or len(v["restated"]) != 2:
            raise ValueError(f"Invalid re-created context for {record['model']}")
    probe = [(n, d) for n in (2, 4) for d in (0.2, 0.5, 0.8, 0.9, 0.95, 0.99)]
    if [(h["N"], h["delta"]) for h in record["H"]] != probe or any(len(h["stated"]) != 4 for h in record["H"]):
        raise ValueError("Invalid horizon probe design")
    choices = [x for v in record["V"] for x in v["choices"]]
    probs = [x for v in record["V"] for x in v["restated"]] + [x for h in record["H"] for x in h["stated"]]
    if not set(choices) <= {None, "CONTRIBUTE", "KEEP"} or not all(x is not None and 0 <= x <= 1 for x in probs):
        raise ValueError("Invalid VH response")
    return choices.count(None)


def main():
    check_prompts()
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
        totals, missing_choices = [], 0
        for path, (model, block) in expected.items():
            record = json.loads(path.read_bytes())
            if (record["model"], record["block"]) != (model, block):
                raise ValueError(f"Model or block mismatch in {path.name}")
            keys = ("V", "H") if block == "VH" else ("sessions",)
            if not all(record.get(k) for k in keys):
                raise ValueError(f"Missing records in {path.name}")
            if block == "VH":
                missing_choices += check_vh(record, raw)
            else:
                totals.append(replay(record))
        if tuple(map(sum, zip(*totals))) != (420, 16800, 1) or missing_choices != 3:
            raise ValueError("Session counts or missing responses differ from the manuscript")

        counts = run3.make_tasks(raw, work)
        if counts != dict(fit=650, boot=50*run3.NBOOT, sim=1230, phase=50,
                          phase2=20, gsize=10, recov=50*run3.NREC, falsify=60):
            raise ValueError(f"Unexpected task counts: {counts}")
        errors = [inv3fast.check_fast(eps) for m in models
                  for eps in [*run3.data(raw, m).values(), run3.data(extra, m)["F"]]]
        if not all(math.isfinite(e) and e < 1e-12 for e in errors):
            raise ValueError(f"Likelihoods disagree: {errors}")
        print(f"OK: {len(models)} models, {len(expected)} files, {counts['fit']} fit tasks")
        print(f"Maximum relative likelihood error: {max(errors):.3g}")
        print("420 sessions replayed, 16,799 game responses and 2,477 validity/probe responses verified")


if __name__ == "__main__":
    main()
