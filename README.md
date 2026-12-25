# Inverse CRLD for Language-Model Agents

Code and data for *Inverse learning dynamics reveal group-size-invariant conditional cooperation in language-model agents* by Li Cao, Shuai Huang, Feng Han, Hao Zheng, Yi Jiang and Chengyi Tu.

## Overview

We apply inverse collective reinforcement-learning dynamics (CRLD) to a two-state collapse-risk public goods game across ten language models. Five behavioural classes (`ST`, `RE`, `SB`, `TD`, `BL`) are fitted to calibration sessions against a scripted partner and tested without refitting in unseen two- and four-agent societies.

[Code](code/) | [Data](data/) | [Prompt templates](code/prompt_templates/) | [Citation](CITATION.cff) | [Software license (MIT)](LICENSE) | [Data license (CC BY 4.0)](data/LICENSE.md)

## Setup and quick verification

Requires Python 3.13. All offline checks and reproduction scripts run without an API key.

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python tests/smoke_test.py
python -m unittest discover -s tests
```

`tests/smoke_test.py` replays all 420 recorded sessions, checks the prompt examples and validity contexts, and verifies that the Numba-accelerated and reference likelihoods agree across blocks A–F (`OK: 10 models, 80 files, 650 fit tasks`).

## Reproduce manuscript tables, source data and figures

To verify all 50 full fits and 600 leave-one-session-out folds from the saved estimates in `data/analysis_results.zip` and regenerate `numbers.json` and the 16 summary CSVs into a fresh output directory:

```bash
python code/reproduce.py work/paper
```

To regenerate the LaTeX tables, 18 figure source-data CSVs and all nine figures (requires Matplotlib):

```bash
python -m pip install matplotlib==3.10.1
mkdir -p work/paper-tex
python -m zipfile -e data/analysis_results.zip work/paper-results
python code/tables.py work/paper work/paper-results work/paper-tex
python code/source_data.py work/paper work/paper-results work/source_data
python code/figures.py work/paper work/paper-results work/figures
```

Tested with Python 3.13.2, NumPy 2.2.4, SciPy 1.15.2, pandas 2.2.3, Numba 0.61.2 and Matplotlib 3.10.1.

## Dataset summary

| Block | Design | Sessions | Requested responses |
| --- | --- | ---: | ---: |
| A | Two players, scripted partner (calibration) | 120 | 2,400 |
| B (`B1`, `B2`) | Two players, self-play with prehistory | 120 | 4,800 |
| C | Four crews, fishery | 30 | 2,400 |
| D | Four players, commons | 30 | 2,400 |
| E | Two crews, fishery | 60 | 2,400 |
| F | Two players, crossed prehistory × start state | 60 | 2,400 |
| **Total** | **20 rounds per session** | **420** | **16,800** |

One response in block C failed after retries (leaving **16,799** stated probabilities; the environment drew from 0.5 and excluded that decision from the likelihood). The separate validity and probe block (`VH`) contains **2,477 of 2,480** requested responses (1,597 of 1,600 direct choices, 400 restated probabilities and 480 horizon/group-size probes).

## Repository contents

| Path | Description |
| --- | --- |
| [data/](data/) | Raw session archives (`llm_sessions_raw_blocks_A-E.tar.gz`, `llm_sessions_raw_blocks_F_VH.tar.gz`) and saved stage outputs (`analysis_results.zip`) |
| [code/reproduce.py](code/reproduce.py) | Verify selected fits and regenerate study summaries |
| [code/figures.py](code/figures.py), [code/tables.py](code/tables.py), [code/source_data.py](code/source_data.py) | Generate figures, LaTeX tables and figure source data |
| [code/game.py](code/game.py) | Ecological public goods game, prompt renderer and scripted partner |
| [code/prompt_templates/](code/prompt_templates/) | Rendered prompt examples and tool-call notes |
| [code/inv3.py](code/inv3.py), [code/inv3fast.py](code/inv3fast.py) | Behavioural model classes, 21-category observation model and likelihoods |
| [code/run3.py](code/run3.py), [code/workmany.py](code/workmany.py) | Task generation, fitting, bootstrap, recovery, falsification, group-size, deterministic map and closed-loop simulation |
| [code/optcheck.py](code/optcheck.py), [code/finalize_fits.py](code/finalize_fits.py) | Multi-start optimisation verification and selection |
| [code/evalF.py](code/evalF.py), [code/postprocess.py](code/postprocess.py) | Block F evaluation and summary aggregation |
| [code/run_block.py](code/run_block.py), [code/extra_blocks.py](code/extra_blocks.py) | Live data collection scripts (blocks A–E and F/VH) |
| [tests/](tests/) | Offline session replay and pipeline unit tests |

## Optional fresh re-estimation and live collection

The commands below illustrate re-running estimation from scratch (Bash; on Windows use Git Bash). Because fresh multi-start optimisation uses an abbreviated schedule and stochastic starts, estimates may differ slightly from the saved optimum; use `code/reproduce.py` above to reproduce reported manuscript values exactly.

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

# 1. Fit calibration data and run polishing/verification
python code/run3.py make "$RAW" "$OUT"
python code/run3.py work "$RAW" "$OUT" fit
python code/run3.py merge "$RAW" "$OUT" fit

python code/run3.py make "$RAW" "$OUT_POLISHED"
FIT_INIT_DIR="$OUT/fit" FIT_NSTART_FULL=60 FIT_NSTART_FOLD=24 FIT_SEED_TAG=polish \
    python code/run3.py work "$RAW" "$OUT_POLISHED" fit
python code/run3.py merge "$RAW" "$OUT_POLISHED" fit

OC_TAG=verify1 OC_NSTART=24 python code/optcheck.py "$RAW" "$OUT_POLISHED" 0 1
OC_TAG=verify1 python code/optcheck.py "$RAW" "$OUT_POLISHED" merge
python code/finalize_fits.py "$RAW" "$OUTF" "$OUT" "$OUT_POLISHED" \
    "$OUT_POLISHED/fit.json" "$OUT_POLISHED/optcheck_verify1.json"

# 2. Run downstream analyses and aggregate tables
python code/evalF.py "$OUTF" "$NEW"
python code/workmany.py "$RAW" "$OUTF" gsize falsify recov phase phase2 boot
for stage in gsize falsify recov phase phase2 boot; do
    python code/run3.py merge "$RAW" "$OUTF" "$stage"
done
python code/workmany.py "$RAW" "$OUTF" sim
python code/run3.py merge "$RAW" "$OUTF" sim
python code/postprocess.py "$RAW" "$NEW" "$OUTF" "$PP"
```

**Scope note:** This repository excludes the provider API wrapper (`host.llm`), the research platform's fixed system preamble, and the full intermediate search logs from the original multi-stage optimisation campaign. Running `code/run_block.py` or `code/extra_blocks.py` for new live sessions requires supplying your own provider wrapper.

## Citation and licence

Please cite the [GitHub repository](https://github.com/EXIT-HS/inverse-crld-llm) (with commit hash) and see [CITATION.cff](CITATION.cff). Software is licensed under the [MIT License](LICENSE); raw session archives are licensed under [CC BY 4.0](data/LICENSE.md).
