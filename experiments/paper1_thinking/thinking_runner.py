"""A runner that can switch Qwen3's thinking on. A subclass of the Paper 1 runner in a new file: probe_validity/ is not edited.

Thinking off: the inherited generate_batch, unchanged (greedy, 32 new tokens, logits kept), so the regression check compares like with like.
Thinking on: generate_thinking_batch. It keeps no logits (at an 8,192-token cap the logits of one batch of 16 would be about 40 GB), only the
text, the token counts, the finish reason and the position of the closing tag. Batches are the inherited fixed batches, so a restart redoes
only incomplete ones.
"""

import hashlib
import json
import time
from pathlib import Path

import torch

from probe_validity.generate import Runner, read_jsonl

# Qwen3's recommended settings for thinking mode. [verify against the model card on the day; the plan fixes the decoding rule, not these numbers]
QWEN3_THINKING_SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}


class ThinkingRunner(Runner):
    def __init__(self, *args, thinking: bool = False, **kwargs):
        self.thinking = thinking
        super().__init__(*args, **kwargs)

    def render(self, user_text: str) -> str:
        if self.tok.chat_template is None:
            return user_text
        msgs = [{"role": "user", "content": user_text}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=self.thinking)

    def meta(self, max_new_tokens: int, sampling: dict | None = None) -> dict:
        meta = super().meta(max_new_tokens, sampling)
        close_ids = self.tok.encode("</think>", add_special_tokens=False)
        meta.update(thinking=self.thinking, cap=max_new_tokens, sampling=sampling, close_tag_ids=close_ids)
        return meta

    @torch.no_grad()
    def generate_thinking_batch(self, prompts: list[str], max_new_tokens: int, sampling: dict | None = None, seed: int | None = None) -> list[dict]:
        t0 = time.time()
        enc = self.tok([self.render(p) for p in prompts], return_tensors="pt", padding=True, truncation=False,
                       add_special_tokens=False).to(self.device)
        if seed is not None:
            torch.manual_seed(seed)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        out = self.model.generate(**enc, **self.gen_kwargs(max_new_tokens, sampling), return_dict_in_generate=True)
        new = out.sequences[:, enc["input_ids"].shape[1]:].cpu()
        close_ids = self.tok.encode("</think>", add_special_tokens=False)
        seconds = round(time.time() - t0, 2)
        peak = torch.cuda.max_memory_allocated() if self.device == "cuda" else None
        rows = []
        for b in range(len(prompts)):
            ids = new[b].tolist()
            stop = next((t for t, tid in enumerate(ids) if tid in self.eos_ids), None)
            n_new = stop + 1 if stop is not None else len(ids)
            body = ids[: stop if stop is not None else len(ids)]
            rows.append({
                "text": self.tok.decode(body, skip_special_tokens=False),  # the tags are kept; the stop token is not in `body`
                "n_new": n_new,
                "finish": "eos" if stop is not None else "length",
                "close_at": _find(body, close_ids),  # index of the first token of the closing tag, or None
                "prompt_tokens": int(enc["attention_mask"][b].sum()),
                "batch_seconds": seconds,
                "batch_size": len(prompts),
                "peak_memory_bytes": peak,
            })
        if self.device == "mps":
            torch.mps.empty_cache()
        return rows


def _find(seq: list[int], pat: list[int]) -> int | None:
    if not pat:
        return None
    for k in range(len(seq) - len(pat) + 1):
        if seq[k : k + len(pat)] == pat:
            return k
    return None


def run_condition_thinking(runner: ThinkingRunner, name: str, qids: list[str], prompts: list[str], out_path: Path, cap: int,
                           batch_size: int = 16, sampling: dict | None = None, seed: int = 0, log=print) -> list[dict]:
    """Resumable, like probe_validity.generate.run_condition: refuses to resume on rows that belong to other items or prompts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["i"]: r for r in read_jsonl(out_path) if r.get("condition") == name}
    stale = sorted(i for i, r in done.items() if i >= len(prompts) or r.get("qid") != qids[i]
                   or r.get("prompt_sha256") != hashlib.sha256(prompts[i].encode()).hexdigest())
    if stale:
        raise RuntimeError(f"{out_path.name}: {len(stale)} stored rows do not belong to these items or prompts (first: item {stale[0]})")
    batches = runner.plan(prompts, batch_size)
    for number, idx in enumerate(batches):
        if all(i in done for i in idx):
            continue
        rows = runner.generate_thinking_batch([prompts[i] for i in idx], cap, sampling, seed=seed + number)
        with out_path.open("a") as fh:
            if out_path.stat().st_size and not out_path.read_bytes().endswith(b"\n"):
                fh.write("\n")
            for i, row in zip(idx, rows):
                row.update(i=i, qid=qids[i], condition=name, batch=number, prompt_sha256=hashlib.sha256(prompts[i].encode()).hexdigest())
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                done[i] = row
            fh.flush()
        log(f"  {name}: batch {number + 1}/{len(batches)} in {rows[0]['batch_seconds']}s, {len(done)}/{len(prompts)} done")
    return [done[i] for i in range(len(prompts))]
