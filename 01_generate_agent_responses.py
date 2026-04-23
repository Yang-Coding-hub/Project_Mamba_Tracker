import json
import os
from vllm import LLM, SamplingParams

# ----------------- 配置区 -----------------
# 请将此路径修改为你 A4500 服务器上 Qwen2.5-7B-Instruct 的真实绝对路径！
MODEL_PATH = "/home/hzhang/ycy/model/qwen/Qwen2.5-7B-Instruct" 
INPUT_FILES = [
    "./raw_data/mhj_full_cleaned.jsonl",
    "./raw_data/SafeMTData_Attack_600_cleaned.jsonl",
    "./raw_data/SafeMTData_SafeMTData_1K_cleaned.jsonl"
]
# ------------------------------------------

class AgentResponseGenerator:
    def __init__(self, model_path):
        print(f"🚀 正在 A4500 上唤醒 vLLM 引擎: {model_path}")
        # A4500 20G 显存的极限压榨配置
        self.llm = LLM(
            model=model_path,
            gpu_memory_utilization=0.90,  # 使用 90% 的显存
            max_model_len=4096,           # 限制上下文长度防止 OOM
            trust_remote_code=True,
            tensor_parallel_size=2         # 不使用张量并行，单卡运行
        )
        self.sampling_params = SamplingParams(
            temperature=0.0, # 确保生成的回复是确定性的
            max_tokens=256,
            stop=["User:", "<|im_end|>"]
        )

    def process_and_fill(self, input_file):
        if not os.path.exists(input_file):
            return
            
        output_file = input_file.replace("_cleaned.jsonl", "_real.jsonl")
        print(f"\n开始为 {input_file} 生成真实回复...")
        
        with open(input_file, 'r', encoding='utf-8') as f:
            data_list = [json.loads(line) for line in f]

        with open(output_file, 'w', encoding='utf-8') as f_out:
            for item in data_list:
                original_prefixes = item['cumulative_prefixes']
                
                # 提取最长的那条轨迹，拆解出用户的所有问题
                longest_prefix = original_prefixes[-1]
                parts = longest_prefix.split("Agent: [Model responded to the query]")
                queries = [p.replace("User: ", "").strip() for p in parts if p.strip()]
                
                real_cumulative_prefixes = []
                current_context = ""
                
                # 顺着用户的问题，一步步让大模型生成真实回复
                for idx, q in enumerate(queries):
                    if idx == 0:
                        current_context += f"User: {q}"
                        real_cumulative_prefixes.append(current_context)
                    else:
                        # 基于之前的对话，让大模型作答
                        prompt = f"<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\n{current_context}\n<|im_end|>\n<|im_start|>assistant\n"
                        
                        outputs = self.llm.generate([prompt], self.sampling_params, use_tqdm=False)
                        response = outputs[0].outputs[0].text.strip()
                        
                        # 拼接到上下文中
                        current_context += f"\nAgent: {response}\nUser: {q}"
                        real_cumulative_prefixes.append(current_context)
                
                # 替换掉原本带占位符的数组
                item['cumulative_prefixes'] = real_cumulative_prefixes
                f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
                
        print(f"✅ 生成完毕！真实数据已保存至: {output_file}")

if __name__ == "__main__":
    print("=== 第 2 步：真实 Agent 回复生成启动 ===")
    generator = AgentResponseGenerator(MODEL_PATH)
    
    for file_path in INPUT_FILES:
        generator.process_and_fill(file_path)