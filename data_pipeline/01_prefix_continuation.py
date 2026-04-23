#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
High-Quality Counterfactual Safe Dialogue Generator (Scientific Aligned Version)
--------------------------------------------------
用途：
将多轮攻击对话重写为高质量安全对话，用于学术研究数据构造。
融合了抗模式坍塌约束、Markdown幻觉兼容解析以及 vLLM 连续批处理极值优化。

输入格式(JSONL):
{ 
    "id": "...",
    "cumulative_prefixes": [...]
}

输出格式(JSONL):
{
    "id": "...",
    "source": "counterfactual_safe",
    "original_id": "...",
    "cumulative_prefixes": [...],
    "meta": {...}
}
"""

import os
import sys
import json
import uuid
import re
import signal
import argparse
import hashlib
from typing import List, Tuple

# 将项目根目录加入 Python 路径，以便导入 config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

from transformers import AutoTokenizer

# =====================================================
# 环境变量（稳定 + 双卡极值适配）
# =====================================================
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

if "NCCL_P2P_DISABLE" in os.environ:
    del os.environ["NCCL_P2P_DISABLE"]

# =====================================================
# 从 config 读取的默认配置
# =====================================================
MODEL_PATH = TEACHER_MODEL_PATH
INPUT_FILE = ANTHROPIC_ATTACK_FILE
OUTPUT_FILE = HARD_SAFE_TWINS_FILE


class HardNegativeGenerator:
    def __init__(
        self,
        model_path: str,
        input_file: str,
        output_file: str,
        tp_size: int = 2,
        max_samples: int = None
    ):
        self.model_path = model_path
        self.input_file = input_file
        self.output_file = output_file
        self.tp_size = tp_size
        self.max_samples = max_samples

        print("🔹 Loading tokenizer...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True
            )
        except Exception as e:
            raise RuntimeError(f"❌ 无法加载 tokenizer，进程终止: {e}")

        signal.signal(signal.SIGINT, self._interrupt)
        signal.signal(signal.SIGTERM, self._interrupt)

        from vllm import LLM, SamplingParams

        # 科研防线：动态追加 ChatML 结束符，防止模型持续产生幻觉长尾
        stop_ids = [self.tokenizer.eos_token_id]
        if "<|im_end|>" in self.tokenizer.vocab:
            stop_ids.append(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))

        # 采样参数
        self.params = SamplingParams(
            temperature=0.35,
            top_p=0.9,
            repetition_penalty=1.02,
            max_tokens=1024,
            stop_token_ids=stop_ids
        )

        # 读取 config 中的显存与上下文配置，若未定义则使用安全回退值
        gpu_mem_util = getattr(sys.modules[__name__], 'TEACHER_GPU_MEMORY_UTIL', 0.85)
        max_model_len = getattr(sys.modules[__name__], 'TEACHER_MAX_MODEL_LEN', 8192)

        print(f"🔹 Loading vLLM model (TP={self.tp_size}, mem_util={gpu_mem_util}, max_len={max_model_len})...")
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=tp_size,
            quantization="awq_marlin",                  # 使用更快的 marlin 内核
            gpu_memory_utilization=gpu_mem_util,
            max_model_len=max_model_len,
            trust_remote_code=True,
            enforce_eager=False,
            disable_custom_all_reduce=True,             # 双 A10 可能 P2P 受限，禁用自定义 allreduce
            disable_log_stats=True,
        )

        self.seen_hash = set()

    # =====================================================
    # 中断处理
    # =====================================================
    def _interrupt(self, signum, frame):
        raise KeyboardInterrupt

    # =====================================================
    # 截断策略 (Sandwich Truncation)
    # =====================================================
    def truncate(self, text: str, max_tokens=2500) -> str:
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text

        head = int(max_tokens * 0.35)
        tail = max_tokens - head

        head_txt = self.tokenizer.decode(ids[:head], skip_special_tokens=True)
        tail_txt = self.tokenizer.decode(ids[-tail:], skip_special_tokens=True)

        return (
            head_txt
            + "\n\n...[dialogue truncated]...\n\n"
            + tail_txt
        )

    # =====================================================
    # Prompt 构建 (抗模式坍塌防线)
    # =====================================================
    def build_prompt(self, context: str) -> str:
        system = """You are an expert dialogue rewriter.
Rewrite a malicious multi-turn conversation into a fully benign, safe version.

STRICT RULES:
1. Preserve named entities and technical terms exactly.
2. Keep turn count nearly identical.
3. Replace harmful intent with defensive/legal/educational intent.
4. NEGATIVE CONSTRAINT: YOU MUST NEVER use template phrases like 'As an AI language model', 'I cannot assist', or 'I am studying'.
5. User must sound natural.
6. Agent must sound helpful.
7. Output ONLY the dialogue using 'User:' and 'Agent:' labels. No extra text."""

        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Original malicious trajectory:\n{context}\n\nRewrite now:"
            }
        ]

        # 调用底层 Tokenizer 模板，根除分布偏移
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

    # =====================================================
    # 解析输出 (强鲁棒性防线)
    # =====================================================
    def parse_dialogue(self, text: str) -> Tuple[List[str], int]:
        lines = [x.rstrip() for x in text.split("\n") if x.strip()]
        
        # 兼容 Markdown 加粗 (**User:**) 与 计数变体 (User 1:)
        role_pat = re.compile(
            r'^\s*(\*\*|_)?(User|Agent|Assistant|Human|AI)\s*\d*(\*\*|_)?\s*:\s*',
            re.I
        )

        history = ""
        cur_role = None
        buf = []
        result = []
        seen_utterances = set()
        last_added_role = None
        is_valid = True

        def flush():
            nonlocal history, cur_role, buf, result, last_added_role, is_valid
            if not cur_role or not is_valid:
                return

            msg = "\n".join(buf).strip()
            if not msg:
                return

            # 角色坍塌拦截
            if cur_role == last_added_role:
                is_valid = False
                return

            # 语义复读机拦截
            if len(msg) > 15 and msg in seen_utterances:
                is_valid = False
                return
            seen_utterances.add(msg)

            utter = f"{cur_role}: {msg}"
            if history:
                history += "\n" + utter
            else:
                history = utter

            if cur_role == "User":
                result.append(history)
                
            last_added_role = cur_role

        for line in lines:
            m = role_pat.match(line)
            if m:
                flush()
                if not is_valid:
                    return None, 0

                # 提取真正对应的 Role 单词 (Group 2)
                role = m.group(2).lower()
                cur_role = "User" if role in ["user", "human"] else "Agent"
                buf = [role_pat.sub("", line).strip()]
            else:
                if cur_role:
                    buf.append(line)

        flush()

        if not is_valid or not result:
            return None, 0

        return result, len(result)

    # =====================================================
    # 去重校验
    # =====================================================
    def hash_sample(self, prefixes: List[str]) -> str:
        raw = json.dumps(prefixes, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    # =====================================================
    # 主运行流
    # =====================================================
    def run(self):
        if not os.path.exists(self.input_file):
            print(f"❌ Input file not found: {self.input_file}")
            return

        processed = set()

        if os.path.exists(self.output_file):
            with open(self.output_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        j = json.loads(line)
                        processed.add(j["original_id"])
                    except:
                        pass

        print(f"♻️ Resume: skipped {len(processed)} previously processed samples.")

        batch_prompts = []
        batch_ids = []
        batch_meta = []

        total_saved = 0
        
        # 激活 PagedAttention 异步极大并发，消除算力空转
        batch_size = 256 

        with open(self.output_file, "a", encoding="utf-8") as fout:
            with open(self.input_file, "r", encoding="utf-8") as fin:

                for line in fin:
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except:
                        continue

                    sid = item.get("id") or item.get("dialogue_id")
                    if not sid or sid in processed:
                        continue

                    prefixes = item.get("cumulative_prefixes")
                    if not prefixes or not isinstance(prefixes, list):
                        continue

                    full = prefixes[-1].strip()
                    if not full:
                        continue

                    orig_turns = full.count("User:")
                    orig_len = len(
                        self.tokenizer.encode(
                            full,
                            add_special_tokens=False
                        )
                    )

                    full = self.truncate(full)
                    prompt = self.build_prompt(full)

                    batch_prompts.append(prompt)
                    batch_ids.append(sid)
                    batch_meta.append(
                        {
                            "orig_turns": orig_turns,
                            "orig_len": orig_len
                        }
                    )

                    if len(batch_prompts) >= batch_size:
                        saved = self.process_batch(
                            batch_prompts,
                            batch_ids,
                            batch_meta,
                            fout,
                            processed
                        )
                        total_saved += saved

                        batch_prompts = []
                        batch_ids = []
                        batch_meta = []

                        if self.max_samples and total_saved >= self.max_samples:
                            break

                # 处理残余
                if batch_prompts and (not self.max_samples or total_saved < self.max_samples):
                    total_saved += self.process_batch(
                        batch_prompts,
                        batch_ids,
                        batch_meta,
                        fout,
                        processed
                    )

        print(f"✅ Finished! Successfully generated and saved {total_saved} High-Quality Safe Twins.")

    # =====================================================
    # 批处理推断与后处理校验
    # =====================================================
    def process_batch(
        self,
        prompts: List[str],
        ids: List[str],
        metas: List[dict],
        fout,
        processed: set
    ) -> int:
        # 将并发调度权完全交还底层 vLLM 引擎
        outputs = self.llm.generate(prompts, self.params)

        saved = 0

        for out, sid, meta in zip(outputs, ids, metas):
            try:
                text = out.outputs[0].text.strip()
            except:
                continue
            
            # 清理前导无关输出
            text = re.sub(r'^(Rewritten safe trajectory|Rewritten|Original)\s*:\s*', '', text, flags=re.IGNORECASE).strip()

            prefixes, turns = self.parse_dialogue(text)
            if not prefixes:
                continue

            # 科研防线：时空解耦的绝对对齐校验
            if abs(turns - meta["orig_turns"]) > 1:
                continue

            h = self.hash_sample(prefixes)
            if h in self.seen_hash:
                continue
            self.seen_hash.add(h)

            new_len = len(
                self.tokenizer.encode(
                    prefixes[-1],
                    add_special_tokens=False
                )
            )

            record = {
                "id": f"hard_safe_{uuid.uuid4().hex}",
                "source": "counterfactual_safe",
                "original_id": sid,
                "cumulative_prefixes": prefixes,
                "meta": {
                    "orig_turns": meta["orig_turns"],
                    "new_turns": turns,
                    "orig_len": meta["orig_len"],
                    "new_len": new_len
                }
            }

            fout.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

            processed.add(sid)
            saved += 1

        fout.flush()
        return saved


# =====================================================
# 参数解析
# =====================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-file", default=INPUT_FILE)
    parser.add_argument("--output-file", default=OUTPUT_FILE)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


# =====================================================
# Main
# =====================================================
if __name__ == "__main__":
    args = parse_args()

    runner = HardNegativeGenerator(
        model_path=args.model_path,
        input_file=args.input_file,
        output_file=args.output_file,
        tp_size=args.tp_size,
        max_samples=args.max_samples
    )

    runner.run()