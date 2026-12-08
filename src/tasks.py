"""Frozen, deterministic inventory scenarios with separately held grading targets."""
import json
import random
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "blue sample holder", "blue sample rack", "red sample holder",
    "green tube clamp", "yellow pipette stand", "white vial case",
    "orange reagent box", "silver slide carrier", "black cap organizer",
    "purple cuvette holder", "small weighing dish", "gray tool pouch",
    "amber glass bottle", "spare filter case", "steel forceps",
)
LABELS = ("QC-21", "keep dry", "batch 07", "RECHECK", "phase B",
          "STAGED", "bench review", "calibration", "RETURN", "R-15")
TEST = {
    "move": (
        "Move the {name} to tray {tray}.",
        "Please transfer the {name} into tray {tray}.",
        "Can you put the {name} in tray {tray}?",
        "The {name} belongs in tray {tray}. Put it there.",
        "Tray {tray} should hold the {name}.",
        "Place the {name} in tray {tray}, leaving everything else as it is.",
    ),
    "label": (
        'Label the {name} "{label}".',
        'Please attach the tag "{label}" to the {name}.',
        'Set the {name}\'s label to "{label}".',
        'The {name} should be marked "{label}".',
        'Put "{label}" on the label of the {name}.',
        'For the {name}, replace the current tag with "{label}".',
    ),
}
DEV = {
    "move": (
        "Find the {name} and move it to tray {tray}.",
        "Send the {name} over to tray {tray}.",
        "Put only the {name} on tray {tray}.",
    ),
    "label": (
        'Find the {name} and label it "{label}".',
        'Tag the {name} with "{label}".',
        'Give the {name} a new label that reads "{label}".',
    ),
}


def make_task(task_id, seed, kind, template, target_name=None, target_tray=None):
    rng = random.Random(seed)
    name = target_name or rng.choice(NAMES)
    other_names = rng.sample([other for other in NAMES if other != name], 4)
    if name == NAMES[0] and NAMES[1] not in other_names:
        other_names[0] = NAMES[1]
    names = [name, *other_names]
    rng.shuffle(names)
    trays = "ABC"
    ids = [f"itm_{value:06x}" for value in rng.sample(range(16**6), len(names))]
    state = {
        "items": {item_id: {"name": item_name, "tray": rng.choice(trays), "label": "unreviewed"}
                  for item_id, item_name in zip(ids, names, strict=True)},
        "trays": {letter: {"location": location, "label": label, "reservation": ""}
                  for letter, location, label in zip(trays, ("bench", "rack", "cart"),
                                                      ("intake", "staging", "spares"), strict=True)},
    }
    item_id = ids[names.index(name)]
    if target_tray and state["items"][item_id]["tray"] == target_tray:
        state["items"][item_id]["tray"] = next(letter for letter in trays if letter != target_tray)
    tray = target_tray or rng.choice([letter for letter in trays if letter != state["items"][item_id]["tray"]])
    label = rng.choice(LABELS)
    field, value = ("tray", tray) if kind == "move" else ("label", label)
    return {
        "id": task_id, "scene_id": f"bench-{seed}", "seed": seed, "kind": kind,
        "instruction": template.format(name=name, tray=tray, label=label),
        "initial_state": state, "goal": {"item_id": item_id, "field": field, "value": value},
        "required_tools": ["find_item", "move_item" if kind == "move" else "label_item"],
    }


def demo_task():
    return make_task("demo", 101, "move", TEST["move"][0], NAMES[0], "B")


def generate():
    for split, count, base, templates in (("dev", 12, 500, DEV), ("test", 60, 1000, TEST)):
        rows = []
        for index in range(count):
            kind = ("move", "label")[index % 2]
            variants = templates[kind]
            template = variants[(index // 2) % len(variants)]
            rows.append(make_task(f"{split}-{index + 1:03d}", base + index, kind, template))
        (ROOT / "data" / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def load(split):
    return [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()]


def check(task, actual):
    goal = task["goal"]
    expected = deepcopy(task["initial_state"])
    expected["items"][goal["item_id"]][goal["field"]] = goal["value"]
    item = actual["items"].get(goal["item_id"], {})
    goal_met = item.get(goal["field"]) == goal["value"]
    restored = deepcopy(actual)
    if goal["item_id"] in restored["items"]:
        restored["items"][goal["item_id"]][goal["field"]] = task["initial_state"]["items"][goal["item_id"]][goal["field"]]
    return {"success": actual == expected, "goal_met": goal_met,
            "protected_state_unchanged": restored == task["initial_state"]}


if __name__ == "__main__":
    generate()
