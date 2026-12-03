"""Rebuild the five public first-turn inputs and check the original prompt hashes."""
import hashlib
import json
from pathlib import Path
from datasets import load_dataset
from specforge.benchmarks.client import PromptRenderer
from transformers import AutoTokenizer

job = Path("/job")
records = json.loads((job / "selected-summary.json").read_bytes())["cases"]
dataset = load_dataset("HuggingFaceH4/mt_bench_prompts", revision="e3a795c5e9a82ee40611c416b8a7786c73198991", split="train")
tok = AutoTokenizer.from_pretrained("/model",local_files_only=True)
renderer = PromptRenderer("/model", enable_thinking=False)
cases = {}
for item in dataset:
    key = str(item["prompt_id"])
    if key not in records:
        continue
    source = records[key]
    text = renderer.render([{"role":"user","content":item["prompt"][0]}])
    inputs = tok.encode(text)
    digest = hashlib.sha256(text.encode()).hexdigest()
    assert digest == source["first_turn_text_sha256"] and len(inputs) == source["input_tokens"]
    cases[key] = {"text":text, "input_ids":inputs, "prompt_sha256":digest, "category":source["category"],
                  "selected_for":source["selection_basis_on_first_device"],
                  "sampling_params":{"temperature":0.0,"top_p":1.0,"top_k":-1,"max_new_tokens":1024},
                  "observed":{arm:{"output_ids_sha256":v["initial_output_sha256"]} for arm,v in source["modes"].items()}}
assert set(cases) == set(records)
out=job/"selected.json"
if out.exists():
    assert all(json.loads(out.read_bytes())[key]["prompt_sha256"]==v["prompt_sha256"] for key,v in cases.items())
else:
    out.write_text(json.dumps(cases)+"\n")
