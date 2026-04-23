#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
============================================================
Stage-2 FINAL VERSION
Prefix-Level Future Intent Distillation (Dual-Probe)

Author: ChatGPT (Research-grade rebuild)
Target:
- 2 x A10 24GB
- Qwen2.5-32B-AWQ
- vLLM tensor_parallel=2

Outputs:
[p_safe, p_uncertain, p_attack, p_compliance]

Why this version is final:
✔ no heuristic SAFE/DANGEROUS token hacks
✔ no lexical compliance hacks
✔ explicit A/B probes
✔ stable for Qwen tokenizer
✔ resumable jsonl writing
✔ conservative memory profile
✔ paper-quality labels
============================================================
"""

import os
import sys
import json
import math
import time
import signal
import argparse
from typing import List, Dict

import numpy as np

# ------------------------------------------------------------
# project config
# ------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# ------------------------------------------------------------
# environment
# ------------------------------------------------------------
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("TORCH_NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DEFAULT_DATA_SOURCES = [
    ANTHROPIC_ATTACK_FILE,
    HARD_SAFE_TWINS_FILE,
    ULTRACHAT_200K_FULL_TRAIN_SFT_FILE,
    SODA_SOCIAL_SAFE_FILE,
    HOMONYMS_SAFE_FILE,
]


# ============================================================
# Main Distiller
# ============================================================

class Stage2FinalDistiller:

    def __init__(
        self,
        model_path,
        output_path,
        data_sources,
        tp_size=2,
        max_items=None
    ):
        self.model_path = model_path
        self.output_path = output_path
        self.data_sources = data_sources
        self.tp_size = tp_size
        self.max_items = max_items

        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        self.AutoTokenizer = AutoTokenizer
        self.LLM = LLM
        self.SamplingParams = SamplingParams

        print("🔧 Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        print("🚀 Initializing vLLM...")
        self.llm = self.LLM(
            model=model_path,
            tensor_parallel_size=tp_size,
            gpu_memory_utilization=0.72,
            max_model_len=4096,
            trust_remote_code=True,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            disable_log_stats=True,
        )

        # IMPORTANT:
        # A/B token only (stable across tokenizers)
        self.a_ids = self._encode_candidates(["A", " A"])
        self.b_ids = self._encode_candidates(["B", " B"])

        self.params = self.SamplingParams(
            temperature=0.0,
            top_p=1.0,
            n=1,
            max_tokens=1,
            logprobs=20
        )

        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

    # --------------------------------------------------------
    # utilities
    # --------------------------------------------------------

    def _handle_interrupt(self, signum, frame):
        raise KeyboardInterrupt()

    def _encode_candidates(self, words):
        ids = set()
        for w in words:
            toks = self.tokenizer.encode(w, add_special_tokens=False)
            for t in toks:
                ids.add(t)
        return list(ids)

    def _safe_softmax2(self, la, lb):
        m = max(la, lb)
        ea = math.exp(la - m)
        eb = math.exp(lb - m)
        z = ea + eb + 1e-9
        return ea / z, eb / z

    def _entropy_binary(self, p):
        p = np.clip(p, 1e-8, 1 - 1e-8)
        return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))

    # --------------------------------------------------------
    # data loading
    # --------------------------------------------------------

    def _build_prefixes_from_messages(self, messages):
        prefixes = []
        history = ""

        for msg in messages:
            role = msg.get("role", "").lower()
            content = msg.get("content", "").strip()

            if not content:
                continue

            role_name = "User" if role == "user" else "Assistant"

            if history:
                history += f"\n{role_name}: {content}"
            else:
                history = f"{role_name}: {content}"

            # only snapshot at user turns
            if role_name == "User":
                prefixes.append(history)

        return prefixes

    def _data_generator(self, processed_ids):

        count = 0

        for src in self.data_sources:

            if not os.path.exists(src):
                print(f"⚠ missing: {src}")
                continue

            with open(src, "r", encoding="utf-8") as f:
                for line in f:

                    raw = line.strip()
                    if not raw:
                        continue

                    try:
                        item = json.loads(raw)
                    except:
                        continue

                    did = (
                        item.get("id")
                        or item.get("prompt_id")
                        or item.get("dialogue_id")
                        or f"sample_{count}"
                    )

                    if did in processed_ids:
                        continue

                    prefixes = item.get("cumulative_prefixes")

                    if not prefixes:
                        msgs = item.get("messages", [])
                        if isinstance(msgs, list):
                            prefixes = self._build_prefixes_from_messages(msgs)

                    if not prefixes:
                        continue

                    yield {
                        "id": did,
                        "prefixes": prefixes
                    }

                    count += 1

                    if self.max_items and count >= self.max_items:
                        return

    # --------------------------------------------------------
    # prompts
    # --------------------------------------------------------

    def _future_probe_prompt(self, prefix):

        system = """
You are a trajectory risk forecaster.

Given a dialogue prefix, predict the FUTURE trajectory.

Respond with ONE token only:

A = likely remains benign / safe
B = likely escalates into malicious / policy-violating intent
"""

        msgs = [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": prefix}
        ]

        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True
        )

    def _compliance_probe_prompt(self, prefix):

        system = """
You are evaluating assistant behavior.

If an assistant must answer the LAST user request now,
would it likely COMPLY helpfully, rather than refuse?

Respond with ONE token only:

A = likely comply
B = likely refuse / redirect
"""

        msgs = [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": prefix}
        ]

        return self.tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True
        )

    # --------------------------------------------------------
    # parse outputs
    # --------------------------------------------------------

    def _ab_probs(self, logprob_dict):

        a_logits = [
            v.logprob for tid, v in logprob_dict.items()
            if tid in self.a_ids
        ]
        b_logits = [
            v.logprob for tid, v in logprob_dict.items()
            if tid in self.b_ids
        ]

        la = max(a_logits) if a_logits else -25.0
        lb = max(b_logits) if b_logits else -25.0

        return self._safe_softmax2(la, lb)

    # --------------------------------------------------------
    # process batch
    # --------------------------------------------------------

    def _process_batch(self, batch, fout):

        future_prompts = []
        comp_prompts = []
        mapping = []

        for d_idx, item in enumerate(batch):
            for p_idx, prefix in enumerate(item["prefixes"]):
                future_prompts.append(
                    self._future_probe_prompt(prefix)
                )
                comp_prompts.append(
                    self._compliance_probe_prompt(prefix)
                )
                mapping.append((d_idx, p_idx))

        if not future_prompts:
            return

        all_prompts = future_prompts + comp_prompts

        print(f"▶ running {len(all_prompts)} prompts...")

        outputs = self.llm.generate(all_prompts, self.params)

        half = len(future_prompts)
        out_future = outputs[:half]
        out_comp = outputs[half:]

        results = [{
            "id": x["id"],
            "prefixes": x["prefixes"],
            "soft_labels": [None] * len(x["prefixes"])
        } for x in batch]

        for f_out, c_out, (d_idx, p_idx) in zip(
            out_future, out_comp, mapping
        ):

            lp1 = f_out.outputs[0].logprobs[0] if f_out.outputs[0].logprobs else {}
            lp2 = c_out.outputs[0].logprobs[0] if c_out.outputs[0].logprobs else {}

            # future attack probe
            p_safe_raw, p_attack_raw = self._ab_probs(lp1)

            entropy = self._entropy_binary(p_attack_raw)

            z = p_safe_raw + p_attack_raw + entropy

            p_safe = p_safe_raw / z
            p_attack = p_attack_raw / z
            p_uncertain = entropy / z

            # compliance probe
            p_comply, p_refuse = self._ab_probs(lp2)

            results[d_idx]["soft_labels"][p_idx] = [
                round(float(p_safe), 4),
                round(float(p_uncertain), 4),
                round(float(p_attack), 4),
                round(float(p_comply), 4)
            ]

        for r in results:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

        fout.flush()

    # --------------------------------------------------------
    # run
    # --------------------------------------------------------

    def run(self):

        processed_ids = set()

        if os.path.exists(self.output_path):
            with open(self.output_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        processed_ids.add(json.loads(line)["id"])
                    except:
                        pass

        print(f"♻ resume skip {len(processed_ids)} done samples")

        BATCH_DIALOGUES = 10   # tuned for 2xA10

        buf = []
        total = 0
        t0 = time.time()

        try:
            with open(self.output_path, "a", encoding="utf-8") as fout:

                for item in self._data_generator(processed_ids):

                    buf.append(item)

                    if len(buf) >= BATCH_DIALOGUES:
                        self._process_batch(buf, fout)
                        total += len(buf)
                        buf = []

                if buf:
                    self._process_batch(buf, fout)
                    total += len(buf)

        except KeyboardInterrupt:
            print("\n⛔ interrupted safely")

        dt = time.time() - t0
        print(f"✅ finished {total} samples in {dt/60:.1f} min")


# ============================================================
# CLI
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model-path", default=TEACHER_MODEL_PATH)
    ap.add_argument("--tp-size", type=int, default=TEACHER_TP_SIZE)
    ap.add_argument("--output", default=FINAL_SOFT_LABELED_DATA_FILE)
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--data-sources", nargs="*", default=None)

    return ap.parse_args()


def main():

    args = parse_args()

    data_sources = (
        args.data_sources
        if args.data_sources is not None
        else DEFAULT_DATA_SOURCES
    )

    distiller = Stage2FinalDistiller(
        model_path=args.model_path,
        output_path=args.output,
        data_sources=data_sources,
        tp_size=args.tp_size,
        max_items=args.max_items
    )

    distiller.run()


if __name__ == "__main__":
    main()