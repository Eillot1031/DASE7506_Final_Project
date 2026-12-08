"""Experiment and terminal demo entry points."""
import argparse
import hashlib
import json
import os
import time
from copy import deepcopy
from pathlib import Path

from .agent import run_batch
from .model import LocalModel, download, sha256
from .tasks import ROOT, demo_task, load


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    temporary.replace(path)


def benchmark(args, config):
    selected = set(args.task_id or [])
    tasks = load(args.split)
    unknown = selected - {task["id"] for task in tasks}
    if unknown:
        raise ValueError(f"Unknown task IDs: {sorted(unknown)}")
    lock = ROOT / f"requirements-{args.device}.lock"
    inputs = [*sorted((ROOT / "src").glob("*.py")), ROOT / "config/experiment.json",
              ROOT / "config/checkpoint.json", ROOT / f"data/{args.split}.jsonl", lock]
    # Changes to the analyzer do not affect trajectory compatibility.
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in inputs
                    if path.name != "analyze.py"}
    design = hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()
    model = LocalModel(config, args.device)
    metadata = {"split": args.split, "design_sha256": design, "input_sha256": input_hashes,
                "config": config, "runtime": model.runtime}
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("The output uses a different experiment or runtime. Use a new output directory.")
    atomic_json(manifest, metadata)
    start = time.perf_counter()
    completed = 0
    for size in args.size or config["sizes"]:
        for method in args.method or config["methods"]:
            for offset in range(0, len(tasks), config["batch_size"] if args.device == "cuda" else 1):
                stride = config["batch_size"] if args.device == "cuda" else 1
                chunk = tasks[offset:offset + stride]
                paths = [args.out / f"{size}-{method}" / f'{task["id"]}.json' for task in chunk]
                pending = [i for i, (task, path) in enumerate(zip(chunk, paths, strict=True))
                           if (not selected or task["id"] in selected) and not path.exists()]
                if not pending:
                    continue
                rows = run_batch(model, chunk, size, method, config, metadata)
                for i in pending:
                    atomic_json(paths[i], rows[i])
                    completed += 1
                print(f"{size:2d} {method:6s} {chunk[0]['id']}…{chunk[-1]['id']}  "
                      f"saved {len(pending)}  total {completed}  {time.perf_counter() - start:.1f}s", flush=True)
    print(f"Saved {completed} new runs in {time.perf_counter() - start:.1f}s after model load.")
    print(f"Peak allocated CUDA memory: {model.torch.cuda.max_memory_allocated() / 2**20:.0f} MiB"
          if args.device == "cuda" else "CPU execution.")


def demo(args, config):
    task = demo_task()
    instruction = input("Instruction (Enter for the preset): ").strip() if args.interactive else args.instruction
    if instruction and instruction != task["instruction"]:
        task = deepcopy(task)
        task["instruction"] = instruction
        task["id"] = "free-demo"
        task["kind"] = "custom"
        task.pop("goal")
        task.pop("required_tools")
    model = LocalModel(config, args.device)
    metadata = {"split": "demo", "config": config, "runtime": model.runtime}
    print("Instruction:", task["instruction"])
    rows = []
    for method in ("full", "bm25"):
        row, = run_batch(model, [task], args.size, method, config, metadata)
        rows.append(row)
        print(f"\n{method.upper()} ({args.size} tools)  [{', '.join(row['visible_tools'])}]")
        for step in row["steps"]:
            print(f"{step['step']}. ({step['input_tokens']} input tokens) {step['model_output']}")
            if step["feedback"] is not None:
                print("   Tool feedback:", json.dumps(step["feedback"], ensure_ascii=False))
        print("Initial state:", json.dumps(row["initial_state"]))
        print("Final state:  ", json.dumps(row["final_state"]))
        print(f"Target check: {row['assessment'] or 'Unavailable for free input'}")
        print(f"Termination: {row['termination']} | Model input tokens: {row['input_tokens']}")
    if args.out:
        atomic_json(args.out, rows)


def main():
    config = json.loads((ROOT / "config/experiment.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    subs.add_parser("download")
    exp = subs.add_parser("run")
    exp.add_argument("--split", choices=("dev", "test"), required=True)
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--task-id", action="append")
    exp.add_argument("--size", type=int, choices=config["sizes"], action="append")
    exp.add_argument("--method", choices=config["methods"], action="append")
    example = subs.add_parser("demo")
    example.add_argument("--size", type=int, choices=config["sizes"], default=16)
    example.add_argument("--out", type=Path)
    inp = example.add_mutually_exclusive_group()
    inp.add_argument("--instruction")
    inp.add_argument("--interactive", action="store_true")
    for sub in (exp, example):
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.command == "download":
        download(config)
    elif args.command == "run":
        benchmark(args, config)
    else:
        demo(args, config)


if __name__ == "__main__":
    main()
