# Retrieve First or Show All? Tool Selection in Small LLM Agents

DASE7506 final research project. We ask how a fixed Qwen2.5-1.5B-Instruct agent's final-state success and total input tokens change when BM25 shows only four tools from catalogs of eight or sixteen. The third condition repairs BM25 candidate sets with gold tool annotations for diagnosis.

The experiment runs entirely on a local, in-memory inventory workbench. A task asks the agent to move or label an item, and the write tool requires the opaque ID returned by a lookup. The grader checks the complete final state, including protected objects and fields. The same 60 test tasks (30 moves and 30 labels) appear in all six cells. Development and test tasks have disjoint templates and scene seeds.

## File index

| Source file | What it does |
| --- | --- |
| [`src/cli.py`](src/cli.py) | Provides the `download`, `demo`, and `run` commands. |
| [`src/agent.py`](src/agent.py) | Selects tools for Full, BM25 Top-4, and Oracle Top-4, then runs the bounded JSON tool-calling loop. |
| [`src/bench.py`](src/bench.py) | Defines the 8- and 16-tool workbench catalogs, validates tool arguments, and implements state changes. |
| [`src/model.py`](src/model.py) | Downloads and checks the pinned Qwen files, runs local inference, and counts model input tokens. |
| [`src/tasks.py`](src/tasks.py) | Generates and loads the fixed tasks and grades the final workbench state against each task's target. |
| [`src/analyze.py`](src/analyze.py) | Replays saved trajectories and regenerates the metrics, table, and figure without running model inference. |

| Configuration or reproduction file | What it contains |
| --- | --- |
| [`config/experiment.json`](config/experiment.json) | Model revision, catalog sizes, selection methods, BM25 parameters, decoding budget, batch size, and seed. |
| [`config/checkpoint.json`](config/checkpoint.json) | Exact model and tokenizer revision, required files, and SHA-256 checksums. |
| [`config/cuda-wheels.txt`](config/cuda-wheels.txt) | Pinned download URLs and hashes for the cuBLAS and cuDNN wheels. |
| [`requirements-cuda.lock`](requirements-cuda.lock), [`requirements-cpu.lock`](requirements-cpu.lock) | Exact dependency versions for the CUDA and CPU environments. |
| [`scripts/env.sh`](scripts/env.sh), [`scripts/setup.sh`](scripts/setup.sh), [`scripts/reproduce.sh`](scripts/reproduce.sh) | Set project-local paths, install locked dependencies, and run full reproduction from one command. |
| [`data/dev.jsonl`](data/dev.jsonl), [`data/test.jsonl`](data/test.jsonl) | The 12 development and 60 formal test tasks, with initial states and grading targets. |
| [`results/formal_trajectories.jsonl.gz`](results/formal_trajectories.jsonl.gz) | All 360 formal trajectories used to recompute the reported results. |

## Formal GPU results

| Catalog | Method | State success | Both tools recalled | Mean input tokens |
| ---: | :--- | ---: | ---: | ---: |
| 8 | Full | 48.3% | 100.0% | 3,453.9 |
| 8 | BM25 Top-4 | 36.7% | 63.3% | 2,255.4 |
| 8 | Oracle Top-4 | 58.3% | 100.0% | 2,183.8 |
| 16 | Full | 55.0% | 100.0% | 5,070.2 |
| 16 | BM25 Top-4 | 11.7% | 15.0% | 2,507.9 |
| 16 | Oracle Top-4 | 76.7% | 100.0% | 2,080.5 |

BM25 saved 34.7% and 50.5% of mean input tokens at sizes 8 and 16, respectively. Its paired success differences were -11.7 and -43.3 percentage points. The 95% paired interval was [-26.7, +3.3] points at size 8 and [-58.3, -28.3] at size 16. At size 16, Oracle completed 39 of the 51 tasks where BM25 omitted a required tool. In that same Oracle condition, 10 runs failed after making a protected change despite having both required tools.

The full 360-trajectory run took 207.7 seconds including model load, with 3,893 MiB peak allocated CUDA memory as reported by PyTorch. The results include the [trace archive](results/formal_trajectories.jsonl.gz), [table](results/table.csv), and [paired analysis](results/summary.json).

![Final-state success and mean input tokens at catalog sizes 8 and 16.](results/cost_and_success.svg)

## Set up from a clean checkout

Use Linux x86-64 with Python 3.12 and a Python installation able to run `python3 -m pip` to install the pinned uv bootstrap, plus Git and curl. For the main run use an NVIDIA GPU with a driver compatible with PyTorch CUDA 12.8. We used an RTX 5060 Ti 16 GB. The CPU lock supports the actual model demo and a small smoke run. Allow approximately 15 GiB for the CUDA environment, project-local caches, and model download.

Clone the public repository and run setup from its root:

```bash
git clone https://github.com/Eillot1031/DASE7506_Final_Project.git
cd DASE7506_Final_Project
source scripts/env.sh
bash scripts/setup.sh cuda
.venv-cuda/bin/python -m src.cli download
.venv-cuda/bin/python -m unittest discover -s tests -v
.venv-cuda/bin/python -m src.cli demo --size 16
```

The setup script installs uv 0.13.13 in `.runtime/bootstrap/` and uses `requirements-cuda.lock`. It downloads and verifies the two large cuBLAS and cuDNN wheels directly from PyPI when they are missing. The formal environment uses PyTorch 2.7.1+cu128, Transformers 4.53.3, and Matplotlib 3.10.3. The published run records all runtime versions, device, dtype, generation settings, and the input hashes. Virtual environments, downloads, model data, caches, and temporary files stay under the checkout. Run `source scripts/env.sh` in each new shell before using the entries below.

The checkpoint is `Qwen/Qwen2.5-1.5B-Instruct` at `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` on [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Both the model and tokenizer come from that revision. The download command fetches the files listed in `config/checkpoint.json`, verifies every SHA-256, and reuses already verified files. It resumes partial downloads. If a partial fails hash verification, remove the specific `.part` file named in the error and run the command again. The model weights have the upstream Apache 2.0 license. This project produced no trained checkpoint. The fixed datasets are checked into `data/`. They can also be regenerated with `python -m src.tasks` using the project Python.

### Download the checkpoint from GitHub Releases

The [checkpoint release](https://github.com/Eillot1031/DASE7506_Final_Project/releases/tag/qwen2.5-1.5b-instruct-989aa7980e4c) mirrors the same upstream revision, including the model weights, tokenizer, and Apache 2.0 license. The default reproduction command fetches the original files from Hugging Face. To use the GitHub mirror, run the following from the repository root after setting up the CUDA environment. The release parts require about 3 GB of temporary space in addition to the extracted checkpoint.

```bash
source scripts/env.sh
mirror='https://github.com/Eillot1031/DASE7506_Final_Project/releases/download/qwen2.5-1.5b-instruct-989aa7980e4c'
mkdir -p .runtime/release-checkpoint .runtime/models/qwen2.5-1.5b-instruct
(
    set -euo pipefail
    cd .runtime/release-checkpoint
    for asset in SHA256SUMS qwen2.5-1.5b-instruct.part-00.bin qwen2.5-1.5b-instruct.part-01.bin; do
        curl -fLsS --retry 3 "$mirror/$asset" -o "$asset"
    done
    sha256sum -c SHA256SUMS
    cat qwen2.5-1.5b-instruct.part-00.bin qwen2.5-1.5b-instruct.part-01.bin |
        tar -xf - -C ../models/qwen2.5-1.5b-instruct
)
.venv-cuda/bin/python -m src.cli download
```

The SHA-256 check validates the release parts before extraction. The final command checks each extracted model and tokenizer file against the pinned upstream manifest.

### Run the terminal demo

For an interactive demo or a free instruction:

```bash
.venv-cuda/bin/python -m src.cli demo --interactive
.venv-cuda/bin/python -m src.cli demo --instruction 'Move the blue sample holder to tray B.'
```

The default instruction has an independent, known target. Other instructions run on the same workbench and show the trace and state without a target grade. For a CPU smoke test:

```bash
bash scripts/setup.sh cpu
.venv-cpu/bin/python -m src.cli download
.venv-cpu/bin/python -m unittest discover -s tests -v
.venv-cpu/bin/python -m src.cli demo --device cpu --size 8
```

In the saved CUDA demo at size 16, both Full and BM25 passed the state check. Full used 3,646 input tokens and BM25 used 1,794. The following is an excerpt from the BM25 trace in `results/demo.json`:

```text
Visible: find_item, move_item, move_tray, label_tray
move_item(item_id="blue sample holder", tray_id="B") -> Unknown item_id
find_item(name="blue sample holder") -> item_id="itm_6cbca5"
move_item(item_id="itm_6cbca5", tray_id="B") -> tray_id="B"
{"final":"The blue sample holder has been moved to tray B."}
Grade: success, protected state unchanged
```

Two formal failures appear in [the selected traces](results/example_traces.json):

- **test-002, BM25 at 16 tools.** The candidate set omitted `label_item`. The model called `label_tray(tray_id="A", label="RETURN")` and later found the target bottle. It left the bottle's label at `unreviewed` and changed the protected tray label.
- **test-010, Oracle at 16 tools.** The model labeled the requested red sample holder `RETURN`. It then looked up the blue sample holder and applied the same label to that item. Exact state scoring rejected the additional write.

## Reproduce the formal matrix

The one-command setup, verified model download, formal inference, and analysis entry point is:

```bash
bash scripts/reproduce.sh
```

Once set up, the separate entries are:

```bash
source scripts/env.sh
.venv-cuda/bin/python -m src.cli run --split test --out runs/reproduced
.venv-cuda/bin/python -m src.analyze runs/reproduced --out runs/recomputed
```

Inference writes one JSON file per task and condition. Rerun the same command to resume. It skips completed files and rejects an output directory if the data, inference code, settings, or runtime differs. To recover one missing file, use `--size 16 --method bm25 --task-id test-003` with the same output directory. These filters are repeatable. On CUDA, it regenerates that task's original batch and saves only the requested missing record, preserving the batch arrangement. Run a single writer per output directory. The analyzer requires 360 unique rows by default. To inspect an incomplete diagnostic set, pass `--allow-partial`. To run the development matrix, use `--split dev` with a distinct output directory in both commands.

Formal inference uses BF16, greedy decoding, up to 10 active tasks per batch, six generations per task, and 72 new tokens per generation. The same Qwen chat template and JSON protocol are used across conditions. All conditions display retained tools in canonical registry order. BM25 uses lowercase ASCII alphanumeric tokens on the original request and indexes tool names and descriptions. Score ties break by registry order. Oracle guarantees the two required tools and fills remaining slots from the BM25 ranking. The oracle filter uses evaluation annotations. The prompt itself carries no annotations. On other GPU, driver or library builds, minor numerical differences can affect greedy outputs.

## Recompute the published figures without inference

Use either environment. The following needs the CPU lock and no model download:

```bash
source scripts/env.sh
bash scripts/setup.sh cpu
.venv-cpu/bin/python -m src.analyze results/formal_trajectories.jsonl.gz --out runs/log-replay
cmp results/table.csv runs/log-replay/table.csv
cmp results/summary.json runs/log-replay/summary.json
```

The analyzer replays the stored model outputs against the fixed tasks, checks the step feedback and final state, validates complete coverage, and regenerates the six-cell table, success/cost figure, diagnostic trace selection, and paired contrasts. It sums non-padding tokenizer input lengths across all model generations, including the final reply and failed calls. Fast replay accepts the lengths measured at inference time. After `src.cli download`, add `--verify-tokenizer` to the analysis command to reconstruct and recount every logged model input without running inference.

Compare `results/table.csv` with the report's Table I. `results/summary.json` contains unrounded paired effects and 95% percentile intervals from 10,000 seeded task-pair resamples. Token savings are the mean token difference divided by the Full mean. A success difference is BM25 minus Full in percentage points. The report rounds both to one decimal place. See `results/hardware_and_timing.json` for measured duration and device memory, and `results/cost_and_success.svg` for a vector version of the figure.
