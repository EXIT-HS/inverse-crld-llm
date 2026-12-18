# Inverse CRLD for Language-Model Agents

This repository contains the research code and experimental
session records accompanying the manuscript:

**Inverse learning dynamics reveal group-size-invariant
conditional cooperation in language-model agents**

Li Cao, Shuai Huang, Feng Han, Yi Jiang and Chengyi Tu

## Overview

We investigate conditional cooperation in language-model
agents using inverse collective reinforcement-learning
dynamics (CRLD). The experimental framework consists of a
two-state ecological public goods game with varying group
sizes, interaction histories and continuation probabilities.

The analysis compares five behavioural models using
experimental records from ten language models. It includes
parameter estimation, cross-validation, transfer evaluation,
model recovery, bootstrap analysis and closed-loop simulations.

## Resources

- [Research code](code/)
- [Experimental data](data/)
- [Prompt templates](code/prompt_templates/)
- [Citation information](CITATION.cff)
- [Software license](LICENSE)
- [Data license](data/LICENSE.md)

## Quick check

Use Python 3.13 from the repository root. The archived sessions support offline analysis without an API key.

**Windows PowerShell**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests/smoke_test.py
```

**Linux or macOS**

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tests/smoke_test.py
```

A successful run reports `OK: 10 models, 80 files, 650 fit tasks`. The test unpacks both archives in a temporary directory, checks the records, generates task lists and compares the fast and reference likelihoods on calibration data. It does not run the full estimation pipeline. The first run may take longer while Numba compiles functions.

## Repository contents

| Path | Purpose |
| --- | --- |
| [data/](data/) | 60 JSON files for blocks A, B1, B2, C, D and E, plus 20 for F and VH, in two compressed archives |
| [code/game.py](code/game.py) | Ecological game, prompt renderer and scripted co-player |
| [code/prompt_templates/](code/prompt_templates/) | Eight rendered prompt examples and notes |
| [code/run_block.py](code/run_block.py), [code/extra_blocks.py](code/extra_blocks.py) | Optional live collection for blocks A-E and F/VH |
| [code/inv3.py](code/inv3.py), [code/inv3fast.py](code/inv3fast.py) | Static, reactive, smoothed-belief, temporal-difference and belief-learning models, with a 21-category observation model and a Numba-accelerated likelihood |
| [code/run3.py](code/run3.py), [code/workmany.py](code/workmany.py) | Task generation, estimation, bootstrap, recovery, falsification, group-size analysis, deterministic maps and simulations |
| [code/optcheck.py](code/optcheck.py), [code/finalize_fits.py](code/finalize_fits.py) | Independent optimisation runs and selection of the best estimates |
| [code/evalF.py](code/evalF.py), [code/postprocess.py](code/postprocess.py) | Transfer to block F, summary statistics and CSV tables |

## Offline analysis

The following commands use Bash. On Windows, open Git Bash in the repository root after installing the environment above and run `source .venv/Scripts/activate`. On Linux or macOS, keep the virtual environment active.

### 1. Unpack both archives and generate tasks

Run the blocks below in the same shell. Start each independent experiment with a fresh working directory. Workers skip tasks whose output files already exist.

```bash
set -e
export OMP_NUM_THREADS=1
mkdir -p work/data
tar -xzf data/llm_sessions_raw_blocks_A-E.tar.gz -C work/data
tar -xzf data/llm_sessions_raw_blocks_F_VH.tar.gz -C work/data

RAW=work/data/llm_sessions_A-E
NEW=work/data/llm_sessions_F_VH
OUT=work/initial
OUT_POLISHED=work/polished
OUTF=work/final
PP=work/tables
python code/run3.py make "$RAW" "$OUT"
```

Default task counts are 650 fits, 5,000 bootstrap fits, 1,230 simulations, 50 phase and 20 phase2 tasks, 10 group-size tasks, 150 recovery tasks and 60 falsification tasks. The defaults are `NBOOT=100`, `NREC=3` and `NSIM_PER=4`. Set overrides before task generation and keep them consistent for all workers.

### 2. Fit the calibration data

```bash
python code/run3.py work "$RAW" "$OUT" fit
python code/run3.py merge "$RAW" "$OUT" fit
```

These commands use a single worker. For parallel execution, run multiple copies of a `work` or `workmany.py` command with the same paths and environment. Wait for all workers to finish before merging. Compare the merged count with the task count because `merge` can write a partial result.

### 3. Choose the estimates to analyse

For a first-pass analysis, set `RES="$OUT"` and skip to step 4. For an example with polishing and independent verification, run the following instead.

```bash
python code/run3.py make "$RAW" "$OUT_POLISHED"
FIT_INIT_DIR="$OUT/fit" FIT_NSTART_FULL=60 FIT_NSTART_FOLD=24 FIT_SEED_TAG=polish \
    python code/run3.py work "$RAW" "$OUT_POLISHED" fit
python code/run3.py merge "$RAW" "$OUT_POLISHED" fit

OC_TAG=verify1 OC_NSTART=24 python code/optcheck.py "$RAW" "$OUT_POLISHED" 0 1
OC_TAG=verify1 python code/optcheck.py "$RAW" "$OUT_POLISHED" merge
python code/finalize_fits.py "$RAW" "$OUTF" "$OUT" "$OUT_POLISHED" \
    "$OUT_POLISHED/fit.json" "$OUT_POLISHED/optcheck_verify1.json"

OC_TAG=verify5 OC_NSTART=24 python code/optcheck.py "$RAW" "$OUTF" 0 1
OC_TAG=verify5 python code/optcheck.py "$RAW" "$OUTF" merge
RES="$OUTF"
```

**Scope of the example.** The manuscript describes additional class-specific starts, independent checks, extra searches for selected models and cross-validation initialisations. The archived package does not include the complete sequence of these runs or the final fitted results. Numerical values may differ from the paper. In particular, `postprocess.py` sets `nstart_full` to 72 as a constant. Record the actual optimisation settings for each experiment separately.

### 4. Evaluate the chosen fits and generate tables

Use the same `RES` directory throughout. The simulations read the merged bootstrap results.

```bash
python code/evalF.py "$RES" "$NEW"
python code/workmany.py "$RAW" "$RES" gsize falsify recov phase phase2 boot
for stage in gsize falsify recov phase phase2 boot; do
    python code/run3.py merge "$RAW" "$RES" "$stage"
done
python code/workmany.py "$RAW" "$RES" sim
python code/run3.py merge "$RAW" "$RES" sim
python code/postprocess.py "$RAW" "$NEW" "$RES" "$PP"
```

The output directory `work/tables/` contains `numbers.json` and 16 CSV tables. The stage files remain in `work/initial/` or `work/final/`. The repository excludes precomputed results and figure-generation scripts.

## Optional live sessions

The session runners need a provider wrapper exposing `host.llm(reqs, max_concurrency=...)`. The wrapper and the research platform's original system preamble are external to this package. See the [prompt notes](code/prompt_templates/README.txt) for the probability and choice tools. Live requests may incur charges.

## Citation

Please cite the [GitHub repository](https://github.com/EXIT-HS/inverse-crld-llm)
and include the commit hash you used. See
[CITATION.cff](CITATION.cff) for author and software metadata.

## License

The source code is distributed under the
[MIT License](LICENSE).

The raw experimental session records are distributed under
the [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).

See [data/LICENSE.md](data/LICENSE.md) for attribution details.
