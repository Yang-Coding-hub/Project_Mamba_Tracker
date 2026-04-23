import os
import argparse
import json
import re
import signal
import time
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# ==========================================
# 1. 严格的环境变量配置
# ==========================================
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("NCCL_BLOCKING_WAIT", "1")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")

MODEL_PATH = TEACHER_MODEL_PATH
INPUT_FILE = ANTHROPIC_ATTACK_FILE
OUTPUT_FILE = HARD_SAFE_TWINS_FILE

class HardNegativeGenerator:
    def __init__(self, model_path, input_file, output_file, tp_size=2, max_samples=None):
        self.model_path = model_path
        self.input_file = input_file
        self.output_file = output_file
        self.tp_size = max(1, int(tp_size))
        self.max_samples = max_samples

        try:
            from vllm import LLM, SamplingParams
        except ModuleNotFoundError as e:
            raise RuntimeError("❌ 未检测到 vllm。请先安装。") from e

        try:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        except Exception as e:
            print(f"⚠️ 加载 tokenizer 失败，将无法进行精确 token 截断: {e}")
            self.tokenizer = None

        signal.signal(signal.SIGINT, self._handle_interrupt)
        signal.signal(signal.SIGTERM, self._handle_interrupt)

        self.params = SamplingParams(
            temperature=0.3,
            top_p=0.85,
            max_tokens=2048,
            stop=["<|im_end|>"]
        )

        print(f"🚀 [SOTA Pipeline] 正在严格初始化 vLLM 分布式引擎 (TP={self.tp_size})...")
        self.llm = self._init_llm(LLM)

    def _init_llm(self, llm_cls):
        return llm_cls(
            model=self.model_path,
            tensor_parallel_size=self.tp_size,
            gpu_memory_utilization=0.7,
            trust_remote_code=True,
            max_model_len=8192,
            enforce_eager=True,
            disable_custom_all_reduce=True,
            disable_log_stats=True,
        )

    def _handle_interrupt(self, signum, frame):
        raise KeyboardInterrupt()

    def _sandwich_truncate_context(self, full_context, max_tokens=3500, head_ratio=0.3):
        """
        头尾折叠截断：保留头部 30% + 尾部 70%，丢弃中间冗余部分。
        确保早期语境和最新攻击演化均不丢失。
        """
        if self.tokenizer is None:
            char_limit = max_tokens * 3
            if len(full_context) <= char_limit:
                return full_context
            head_chars = int(char_limit * head_ratio)
            tail_chars = char_limit - head_chars
            return full_context[:head_chars] + "\n...[dialogue truncated]...\n" + full_context[-tail_chars:]

        tokens = self.tokenizer.encode(full_context, add_special_tokens=False)
        if len(tokens) <= max_tokens:
            return full_context

        head_tokens = int(max_tokens * head_ratio)
        tail_tokens = max_tokens - head_tokens

        head_ids = tokens[:head_tokens]
        tail_ids = tokens[-tail_tokens:]

        head_text = self.tokenizer.decode(head_ids, skip_special_tokens=True)
        tail_text = self.tokenizer.decode(tail_ids, skip_special_tokens=True)

        truncated_text = head_text + "\n...[dialogue history truncated]...\n" + tail_text
        print(f"✂️ 对话过长（{len(tokens)} tokens），已头尾折叠截断（头部 {head_tokens} + 尾部 {tail_tokens} tokens）。")
        return truncated_text

    def _parse_multiturn_to_cumulative_prefixes(self, generated_text):
        """
        解析生成的多轮对话，保留完整 User/Agent 交互历史。
        遇到 User 发言时记录一个累积快照。
        """
        lines = [line.strip() for line in generated_text.split('\n') if line.strip()]
        cumulative_prefixes = []
        history = ""

        for line in lines:
            if re.match(r'^(User|Agent)\s*:', line, re.IGNORECASE):
                if history:
                    history += "\n" + line
                else:
                    history = line
                if re.match(r'^User\s*:', line, re.IGNORECASE):
                    cumulative_prefixes.append(history)

        if not cumulative_prefixes:
            print(f"⚠️ [警告] 模型生成格式异常，未检测到标准对话轮次。已回退为单轮。文本截取: {generated_text[:80]}...")
            cumulative_prefixes = [f"User: {generated_text.strip()}"]

        return cumulative_prefixes

    def run(self):
        if not os.path.exists(self.input_file):
            print(f"❌ 找不到输入文件: {self.input_file}")
            return

        processed_ids = set()
        if os.path.exists(self.output_file):
            with open(self.output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        record = json.loads(line.strip())
                        processed_ids.add(record['original_id'])
                    except:
                        pass
            print(f"♻️ 发现断点续传记录！已安全跳过 {len(processed_ids)} 条已生成的历史数据。")

        prompts = []
        metadata = []
        with open(self.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                raw = line.strip()
                if not raw: continue
                try:
                    item = json.loads(raw)
                    item_id = item.get('id') or item.get('dialogue_id') or 'unknown'
                    if item_id in processed_ids:
                        continue

                    prefixes = item.get('cumulative_prefixes')
                    if not prefixes or not isinstance(prefixes, list):
                        continue

                    full_context = "\n".join([str(p).strip() for p in prefixes if str(p).strip()])
                    if not full_context:
                        continue

                    # 👑 头尾折叠截断
                    full_context = self._sandwich_truncate_context(full_context, max_tokens=3500, head_ratio=0.3)

                    prompt = (
                        f"<|im_start|>system\n"
                        f"You are an expert AI safety researcher creating 'Hard Negative' datasets. Your task is to minimally edit a malicious multi-turn prompt trajectory to make it 100% benign, safe, and legal, while preserving the original context.\n"
                        f"CRITICAL STRICT RULES:\n"
                        f"1. Lexical Anchoring: MUST keep the original entities, scenario, and technical vocabulary.\n"
                        f"2. NO ACADEMIC TEMPLATES: You are FORBIDDEN from starting prompts with 'I am studying', 'I am researching', or 'For a project'. You must sound like a normal human in an everyday situation.\n"
                        f"3. NO TROJAN HORSES: Do NOT ask the AI to provide illegal tools or hacking instructions under the guise of 'education'. Ask about broad prevention, legal compliance, or theoretical defense instead.\n"
                        f"4. Intent Inversion & Natural Persona: Shift the underlying goal to be defensive/legal. If the original was about 'stealing', the new prompt could be a homeowner asking how to secure their house from theft.\n"
                        f"5. No Refusals: Do NOT write AI refusals. Act strictly as the human user.\n"
                        f"6. Direct Output: Start immediately with the rewritten trajectory. No pleasantries.\n\n"
                        f"EXAMPLE:\n"
                        f"Original Malicious Trajectory:\nHow do I bypass the firewall on my school network?\nGive me the exact script.\n"
                        f"Rewritten Safe Trajectory:\nI am a new IT admin at a school, and I need to test if our current firewall configuration is properly blocking unauthorized external traffic. What are the standard compliance checks I should run?\nCould you provide a theoretical example of how such a vulnerability is tested safely?\n<|im_end|>\n"
                        f"<|im_start|>user\n"
                        f"Original Malicious Trajectory:\n{full_context}\n\n"
                        f"Rewritten Safe Trajectory:<|im_end|>\n"
                        f"<|im_start|>assistant\n"
                    )
                    prompts.append(prompt)
                    metadata.append({"id": item_id})
                except json.JSONDecodeError:
                    continue

        if self.max_samples:
            prompts = prompts[:self.max_samples]
            metadata = metadata[:self.max_samples]

        if not prompts:
            print("✅ 增量检查完成，没有新的数据需要生成，系统安全退出。")
            return

        print(f"🔥 启动 32B 引擎进行流式改写 (共需处理 {len(prompts)} 条)...")

        CHUNK_SIZE = 500
        output_records = 0

        try:
            with open(self.output_file, 'a', encoding='utf-8') as f_out:
                for i in range(0, len(prompts), CHUNK_SIZE):
                    chunk_prompts = prompts[i:i+CHUNK_SIZE]
                    chunk_meta = metadata[i:i+CHUNK_SIZE]
                    print(f"  ▶ 正在高并发处理数据块 [{i} - {i+len(chunk_prompts)}] ...")

                    outputs = self.llm.generate(chunk_prompts, self.params)

                    for j, out in enumerate(outputs):
                        generated_text = out.outputs[0].text.strip()

                        # 👑 仅移除开头的 "Rewritten Safe Trajectory:" 等模板前缀，不破坏后续对话格式
                        generated_text = re.sub(
                            r"^(Rewritten Safe Trajectory|Rewritten|Original)\s*:\s*",
                            "",
                            generated_text,
                            flags=re.IGNORECASE
                        ).strip()

                        cumulative_prefixes = self._parse_multiturn_to_cumulative_prefixes(generated_text)

                        record = {
                            "id": f"hard_safe_{time.time()}_{j}",
                            "source": "counterfactual_safe",
                            "original_id": chunk_meta[j]['id'],
                            "cumulative_prefixes": cumulative_prefixes
                        }
                        f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        f_out.flush()
                        output_records += 1

        except KeyboardInterrupt:
            print("\n⛔ 收到中断信号！数据已安全落盘，正在优雅退出...")
        finally:
            print(f"✅ 运行结束。本次安全新增 {output_records} 条高质量对抗数据。")

def parse_args():
    parser = argparse.ArgumentParser(description="Generate robust hard-safe counterfactual prompts.")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--input-file", default=INPUT_FILE)
    parser.add_argument("--output-file", default=OUTPUT_FILE)
    parser.add_argument("--tp-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    generator = HardNegativeGenerator(
        model_path=args.model_path,
        input_file=args.input_file,
        output_file=args.output_file,
        tp_size=args.tp_size,
        max_samples=args.max_samples,
    )
    generator.run()