"""Pinned Qwen checkpoint, verification and local greedy inference."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

from .tasks import ROOT

MODEL_DIR = ROOT / ".runtime/models/qwen2.5-1.5b-instruct"


def download(config):
    manifest = json.loads((ROOT / "config/checkpoint.json").read_text())
    if (manifest["model"], manifest["revision"]) != (config["model"], config["revision"]):
        raise ValueError("Checkpoint manifest disagrees with experiment configuration.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in manifest["sha256"].items():
        destination = MODEL_DIR / name
        if destination.exists() and sha256(destination) == expected:
            print("Verified", name, flush=True)
            continue
        partial = destination.with_name(destination.name + ".part")
        if partial.exists() and sha256(partial) == expected:
            partial.replace(destination)
            print("Verified", name, flush=True)
            continue
        url = f'https://huggingface.co/{config["model"]}/resolve/{config["revision"]}/{name}'
        commands = ["curl", "-fLsS", "--retry", "3", "--output", str(partial)]
        subprocess.run(commands + ["--continue-at", "-", url], check=True)
        if sha256(partial) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}. Remove {partial} and retry.")
        partial.replace(destination)
        print("Verified", name, flush=True)


def sha256(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


class LocalModel:
    def __init__(self, config, device):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use the cu128 environment, or --device cpu for a smoke run.")
        torch.manual_seed(config["seed"])
        if device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        precision = torch.bfloat16 if device == "cuda" else torch.float32
        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, local_files_only=True, torch_dtype=precision, attn_implementation="sdpa"
        ).to(device).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.generation = GenerationConfig(
            do_sample=False, num_beams=1, use_cache=True, max_new_tokens=config["max_new_tokens"],
            eos_token_id=eos, pad_token_id=self.tokenizer.pad_token_id,
        )
        self.runtime = {
            "device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
            "backend": device, "precision": str(precision), "attention": "sdpa",
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": str(torch.__version__), "torch_cuda_build": torch.version.cuda,
            "driver": subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True).splitlines()[0] if device == "cuda" else None,
            "transformers": transformers.__version__,
            "packages": {name: importlib.metadata.version(name) for name in
                         ("huggingface-hub", "numpy", "safetensors", "tokenizers", "matplotlib")},
            "generation": self.generation.to_diff_dict(),
        }

    def generate(self, histories):
        prompts = [self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                   for messages in histories]
        inputs = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        lengths = inputs.attention_mask.sum(dim=1).tolist()
        width = inputs.input_ids.shape[1]
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs.to(self.device), generation_config=self.generation)
        replies = []
        for ids, length in zip(outputs[:, width:].tolist(), lengths, strict=True):
            stop = next((i + 1 for i, token in enumerate(ids) if token in self.eos), len(ids))
            text = self.tokenizer.decode(ids[:stop], skip_special_tokens=True)
            replies.append((text, length, stop))
        return replies
