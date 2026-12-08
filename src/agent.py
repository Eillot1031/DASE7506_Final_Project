"""Candidate selection and bounded JSON agent loop."""
import json
import math
import re
from collections import Counter
from copy import deepcopy

from .bench import BenchError, CATALOG
from .tasks import check

SYSTEM = """You are a workbench inventory assistant. Complete the user's requested change using the available tools. Leave objects and fields the user did not ask to change alone. Inventory item IDs are opaque; get a valid ID from a tool before using it. Use exact names and copy IDs and label text exactly.
Reply with exactly one JSON object and no prose or Markdown. To call one tool, use {"tool":"tool_name","arguments":{"parameter":"value"}} and wait for the result. To stop, use {"final":"your brief answer"}. Tool feedback arrives as a user message prefixed with TOOL_FEEDBACK. Use actual results to decide what remains to do. Never invent a tool result.
Available tools:"""


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def select(instruction, size, method, config, required=()):
    catalog = CATALOG[:size]
    if method == "full":
        return catalog
    if method not in ("bm25", "oracle"):
        raise ValueError(f"Unknown method {method!r}")
    docs = [Counter(re.findall(r"[a-z0-9]+", f"{tool.name} {tool.description}".lower()))
            for tool in catalog]
    lengths = [sum(doc.values()) for doc in docs]
    avg = sum(lengths) / size
    query = sorted(words(instruction))
    idf = {}
    for term in query:
        df = sum(term in doc for doc in docs)
        idf[term] = math.log1p((size - df + 0.5) / (df + 0.5))
    k1, b = config["k1"], config["b"]
    scores = [sum(idf[term] * doc[term] * (k1 + 1) /
                  (doc[term] + k1 * (1 - b + b * length / avg))
                  for term in query if term in doc) for doc, length in zip(docs, lengths, strict=True)]
    rank = sorted(range(size), key=lambda i: (-scores[i], i))
    top_k = config["top_k"]
    keep = set(rank[:top_k])
    if method == "oracle":
        keep = {i for i, tool in enumerate(catalog) if tool.name in required}
        if len(keep) != len(set(required)) or len(keep) > top_k:
            raise ValueError("Oracle annotations do not fit the catalog or budget.")
        for i in rank:
            if len(keep) == top_k:
                break
            keep.add(i)
    return tuple(tool for i, tool in enumerate(catalog) if i in keep)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key.")
        result[key] = value
    return result


def parse(text):
    action = json.loads(text, object_pairs_hook=unique_object)
    if type(action) is not dict:
        raise ValueError("Expected one JSON object.")
    if set(action) == {"final"} and type(action["final"]) is str:
        return action
    if set(action) == {"tool", "arguments"} and type(action["tool"]) is str:
        return action
    raise ValueError("Use exactly tool and arguments, or a string final.")


class Episode:
    def __init__(self, task, size, method, config):
        self.task = task
        self.size = size
        self.method = method
        self.state = deepcopy(task["initial_state"])
        self.steps = []
        self.termination = None
        self.final = None
        self.max_steps = config["max_steps"]
        required = task["required_tools"] if method == "oracle" else ()
        visible = select(task["instruction"], size, method, config, required)
        self.tools = {tool.name: tool for tool in visible}
        tool_text = "\n".join(json.dumps(tool.schema(), separators=(",", ":")) for tool in visible)
        self.messages = [{"role": "system", "content": SYSTEM + "\n" + tool_text},
                         {"role": "user", "content": task["instruction"]}]

    def advance(self, output, input_tokens, output_tokens):
        step = {"step": len(self.steps) + 1, "model_output": output,
                "input_tokens": input_tokens, "output_tokens": output_tokens,
                "action": None, "feedback": None}
        self.steps.append(step)
        try:
            action = parse(output)
            step["action"] = action
        except ValueError:
            feedback = {"ok": False, "error": "parse_error", "detail": "Return exactly one valid JSON action."}
        else:
            if "final" in action:
                self.termination = "final"
                self.final = action["final"]
                return
            tool_name = action["tool"]
            if tool_name not in self.tools:
                feedback = {"ok": False, "error": "unavailable_tool", "tool": tool_name}
            else:
                try:
                    result = self.tools[tool_name].execute(self.state, action["arguments"])
                    feedback = {"ok": True, "tool": tool_name, "result": result}
                except BenchError as err:
                    feedback = {"ok": False, "error": "tool_error", "tool": tool_name, "detail": str(err)}
        step["feedback"] = feedback
        self.messages.extend([
            {"role": "assistant", "content": output},
            {"role": "user", "content": "TOOL_FEEDBACK " + json.dumps(feedback, separators=(",", ":"))},
        ])
        if len(self.steps) == self.max_steps:
            self.termination = "budget"

    def log(self, metadata):
        task = self.task
        required = task.get("required_tools")
        return {
            "experiment": metadata,
            "task_id": task["id"], "scene_id": task["scene_id"], "scenario_seed": task["seed"],
            "instruction": task["instruction"], "kind": task["kind"],
            "size": self.size, "method": self.method, "visible_tools": list(self.tools),
            "required_tools": required, "all_recalled": set(required) <= self.tools.keys() if required else None,
            "initial_state": task["initial_state"], "goal": task.get("goal"), "steps": self.steps,
            "final_state": self.state, "final_reply": self.final, "termination": self.termination,
            "assessment": check(task, self.state) if "goal" in task else None,
            "input_tokens": sum(step["input_tokens"] for step in self.steps),
            "generations": len(self.steps),
            "tool_attempts": sum(bool(step["action"] and "tool" in step["action"]) for step in self.steps),
            "executed_tools": sum(bool(step["feedback"] and step["feedback"]["ok"]) for step in self.steps),
        }


def run_batch(model, tasks, size, method, config, metadata):
    episodes = [Episode(task, size, method, config) for task in tasks]
    active = episodes
    while active:
        outputs = model.generate([episode.messages for episode in active])
        for episode, reply in zip(active, outputs, strict=True):
            episode.advance(*reply)
        active = [episode for episode in active if episode.termination is None]
    return [episode.log(metadata) for episode in episodes]
