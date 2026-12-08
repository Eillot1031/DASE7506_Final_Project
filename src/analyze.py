"""Validate saved trajectories and recompute experimental metrics without a model."""
import argparse
import csv
import gzip
import json
import random
from collections import Counter
from pathlib import Path
from statistics import mean

from .agent import Episode
from .tasks import ROOT, load


def read_rows(source):
    if source.is_dir():
        return [json.loads(path.read_text()) for path in sorted(source.glob("*/*.json"))]
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def validate(rows, split, config, partial, tokenizer=None):
    tasks = {task["id"]: task for task in load(split)}
    expected = {(size, method, task_id) for size in config["sizes"] for method in config["methods"]
                for task_id in tasks}
    seen = {}
    experiment = rows[0]["experiment"] if rows else None
    if experiment is None or experiment["config"] != config or experiment["split"] != split:
        raise ValueError("Logs are empty or do not match the requested configuration and split.")
    for row in rows:
        key = (row["size"], row["method"], row["task_id"])
        if key in seen or key not in expected or row["experiment"] != experiment:
            raise ValueError(f"Duplicate, unexpected or incompatible row {key}.")
        task = tasks[row["task_id"]]
        episode = Episode(task, row["size"], row["method"], config)
        for step in row["steps"]:
            if episode.termination or step["input_tokens"] <= 0 or not 0 < step["output_tokens"] <= config["max_new_tokens"]:
                raise ValueError(f"Invalid logged step in {key}.")
            if tokenizer is not None:
                input_ids = tokenizer.apply_chat_template(
                    episode.messages, tokenize=True, add_generation_prompt=True
                )
                if len(input_ids) != step["input_tokens"]:
                    raise ValueError(f"Tokenizer input count mismatch in {key}, step {step['step']}.")
            episode.advance(step["model_output"], step["input_tokens"], step["output_tokens"])
        if not episode.termination or episode.log(experiment) != row:
            raise ValueError(f"Log replay or grading mismatch in {key}.")
        seen[key] = row
    if not partial and seen.keys() != expected:
        raise ValueError(f"Expected {len(expected)} unique runs, found {len(seen)}.")
    return seen, len(tasks)


def tag(row):
    if row["assessment"]["success"]:
        return "success"
    if not row["all_recalled"]:
        return "missing_required_tool"
    if not row["assessment"]["protected_state_unchanged"]:
        return "protected_state_changed"
    if row["termination"] == "budget":
        return "budget_with_recall"
    return "final_without_goal_with_recall"


def percent(n, d):
    return 100 * n / d if d else None


def grouping(rows, expected_n, config):
    groups = {}
    for size in config["sizes"]:
        for method in config["methods"]:
            group = {task_id: row for (s, m, task_id), row in rows.items() if (s, m) == (size, method)}
            if not group:
                continue
            group_rows = list(group.values())
            n = len(group_rows)
            successful = sum(row["assessment"]["success"] for row in group_rows)
            recalled = sum(row["all_recalled"] for row in group_rows)
            failure_types = Counter(tag(row) for row in group_rows if not row["assessment"]["success"])
            tool_errors = Counter(step["feedback"]["error"] for row in group_rows for step in row["steps"]
                                  if step["feedback"] is not None and not step["feedback"]["ok"])
            omitted = Counter(name for row in group_rows
                              for name in set(row["required_tools"]) - set(row["visible_tools"]))
            families = {}
            for kind in sorted({row["kind"] for row in group_rows}):
                family = [row for row in group_rows if row["kind"] == kind]
                families[kind] = {
                    "n": len(family),
                    "successes": sum(row["assessment"]["success"] for row in family),
                    "recalled": sum(row["all_recalled"] for row in family),
                }
            stats = {
                "size": size, "method": method, "n": n, "expected": expected_n,
                "successes": successful, "success_pct": percent(successful, n),
                "recalled": recalled, "recall_pct": percent(recalled, n),
                "mean_input_tokens": mean(row["input_tokens"] for row in group_rows),
                "mean_generations": mean(row["generations"] for row in group_rows),
                "mean_tool_attempts": mean(row["tool_attempts"] for row in group_rows),
                "mean_executed_tools": mean(row["executed_tools"] for row in group_rows),
                "success_among_recalled": sum(row["assessment"]["success"] and row["all_recalled"] for row in group_rows),
                "failure_types": dict(sorted(failure_types.items())),
                "omitted_tools": dict(sorted(omitted.items())),
                "by_task_family": families,
                "step_errors": dict(sorted(tool_errors.items())),
                "budget_terminations": sum(row["termination"] == "budget" for row in group_rows),
            }
            groups[size, method] = (group, stats)
    return groups


def paired(groups, config):
    comparisons = []
    for size in config["sizes"]:
        if (size, "full") not in groups or (size, "bm25") not in groups:
            continue
        full = groups[size, "full"][0]
        bm = groups[size, "bm25"][0]
        oracle = groups.get((size, "oracle"), ({}, None))[0]
        pairs = [(full[i], bm[i]) for i in sorted(full.keys() & bm.keys())]
        if not pairs:
            continue
        n = len(pairs)
        success = [int(b["assessment"]["success"]) - int(f["assessment"]["success"]) for f, b in pairs]
        tokens = [(f["input_tokens"], b["input_tokens"]) for f, b in pairs]
        rng = random.Random(7506)
        acc_boot, token_boot = [], []
        for _ in range(10000):
            ids = rng.choices(range(n), k=n)
            acc_boot.append(100 * mean(success[i] for i in ids))
            total_full = sum(tokens[i][0] for i in ids)
            token_boot.append(100 * (1 - sum(tokens[i][1] for i in ids) / total_full))
        misses = [i for i in sorted(bm.keys() & oracle.keys()) if not bm[i]["all_recalled"]]
        comparisons.append({
            "size": size, "paired_n": n, "success_delta_pp": 100 * mean(success),
            "success_delta_ci": [sorted(acc_boot)[i] for i in (249, 9749)],
            "bm25_only_success": success.count(1), "full_only_success": success.count(-1),
            "token_saving": mean(f - b for f, b in tokens),
            "token_saving_pct": 100 * (1 - sum(b for _, b in tokens) / sum(f for f, _ in tokens)),
            "token_saving_ci": [sorted(token_boot)[i] for i in (249, 9749)],
            "bm25_misses_with_oracle_pair": len(misses),
            "oracle_success_on_bm25_miss": sum(oracle[i]["assessment"]["success"] for i in misses),
        })
    return comparisons


def plot(groups, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"full": ("Full", "#26476a", "o"), "bm25": ("BM25 Top-4", "#bd4d24", "s"),
              "oracle": ("Oracle Top-4", "#167969", "D")}
    plt.rcParams.update({"font.size": 10, "svg.hashsalt": "dase7506"})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.25))
    plot_sizes = sorted({size for size, _ in groups})
    for method, (label, color, marker) in styles.items():
        points = [(size, groups[size, method][1]) for size in plot_sizes if (size, method) in groups]
        for ax, metric in zip(axes, ("success_pct", "mean_input_tokens"), strict=True):
            ax.plot([s for s, _ in points], [stats[metric] for _, stats in points], label=label,
                    color=color, marker=marker, linewidth=1.6, markersize=5)
    for ax, label in zip(axes, ("Final-state success (%)", "Mean input tokens per task"), strict=True):
        ax.set(xlabel="Catalog size (tools)", ylabel=label, xticks=plot_sizes)
        ax.grid(axis="y", alpha=.27)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 105)
    axes[1].set_ylim(bottom=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .86))
    for fmt in ("png", "svg"):
        fig.savefig(destination / f"cost_and_success.{fmt}", dpi=220,
                    metadata={"Date": None} if fmt == "svg" else None)
    svg = destination / "cost_and_success.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


def examples(rows):
    order = sorted(rows, key=lambda x: (x[0] != 16, x[2], x[1]))
    failure = next((rows[key] for key in order if key[1] == "bm25"
                    and not rows[key]["all_recalled"]
                    and rows.get((key[0], "oracle", key[2]), {}).get("assessment", {}).get("success")), None)
    in_set = next((rows[key] for key in order if key[1] == "oracle"
                   and rows[key]["all_recalled"] and not rows[key]["assessment"]["success"]), None)
    return [row for row in (failure, in_set) if row is not None]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--verify-tokenizer", action="store_true", help="Recount every prompt with the local tokenizer")
    parser.add_argument("--pack", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "config/experiment.json").read_text())
    tokenizer = None
    if args.verify_tokenizer:
        from transformers import AutoTokenizer

        from .model import MODEL_DIR
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    rows, expected_n = validate(read_rows(args.source), args.split, config, args.allow_partial, tokenizer)
    results = grouping(rows, expected_n, config)
    summary = {"split": args.split, "experiment": next(iter(rows.values()))["experiment"],
               "observed_runs": len(rows), "expected_runs": expected_n * len(config["sizes"]) * len(config["methods"]),
               "groups": [stats for _, stats in results.values()], "paired": paired(results, config)}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.out / "table.csv").open("w", newline="") as out:
        fields = [key for key, value in summary["groups"][0].items() if not isinstance(value, dict)]
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary["groups"])
    (args.out / "example_traces.json").write_text(json.dumps(examples(rows), indent=2) + "\n")
    if args.pack:
        with args.pack.open("wb") as out, gzip.GzipFile(filename="", fileobj=out, mode="wb", mtime=0) as archive:
            for key in sorted(rows):
                archive.write((json.dumps(rows[key], ensure_ascii=False, separators=(",", ":")) + "\n").encode())
    plot(results, args.out)
    print(f"Verified and analyzed {len(rows)}/{summary['expected_runs']} runs.")
    for group in summary["groups"]:
        print(f'{group["size"]:2d} {group["method"]:6s} n={group["n"]:2d}  '
              f'success={group["success_pct"]:5.1f}%  recall={group["recall_pct"]:5.1f}%  '
              f'mean tokens={group["mean_input_tokens"]:7.1f}')


if __name__ == "__main__":
    main()
