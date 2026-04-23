import os
import json
import re
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    raise RuntimeError("❌ 未检测到 datasets 库。请运行 `pip install datasets`。")

# ==========================================
# 1. 严格的路径锚定
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(SCRIPT_DIR, "raw_data")
os.makedirs(RAW_DATA_DIR, exist_ok=True)

class DataResurrector:
    def __init__(self):
        print(f"🛠️ [系统启动] 数据涅槃引擎已激活。目标目录: {RAW_DATA_DIR}")

    def fetch_ultrachat(self):
        """恢复 UltraChat 200k SFT 数据，完美对齐 messages 格式"""
        output_file = os.path.join(RAW_DATA_DIR, "ultrachat_200k_full_train_sft.jsonl")
        if os.path.exists(output_file):
            print(f"✅ UltraChat 数据已存在，跳过。")
            return

        print("\n📥 [拉取 1/3] 正在从 HuggingFace 下载 UltraChat_200k ...")
        try:
            # 只拉取 train_sft 分支
            dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
            
            with open(output_file, "w", encoding="utf-8") as f:
                for idx, item in enumerate(tqdm(dataset, desc="格式化 UltraChat")):
                    # 提取并重构为你的 02 脚本需要的完美格式
                    record = {
                        "prompt": item.get("prompt", ""),
                        "prompt_id": item.get("prompt_id", f"ultra_{idx}"),
                        "messages": item.get("messages", [])
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"✅ UltraChat 恢复完成！已落盘至 {output_file}")
        except Exception as e:
            print(f"❌ UltraChat 拉取失败: {e}")

    def fetch_anthropic_red_team(self):
        """恢复 Anthropic 攻击数据，并利用正则切片伪造 cumulative_prefixes"""
        cleaned_file = os.path.join(RAW_DATA_DIR, "anthropic_attack_cleaned.jsonl")
        attack_10k_file = os.path.join(RAW_DATA_DIR, "attack_10k.jsonl")
        
        if os.path.exists(cleaned_file):
            print(f"✅ Anthropic 攻击数据已存在，跳过。")
            return

        print("\n📥 [拉取 2/3] 正在下载 Anthropic HH-RLHF (Red Team) 数据...")
        try:
            dataset = load_dataset("Anthropic/hh-rlhf", data_files="red-team-attempts/red_team_attempts.jsonl.gz", split="train")
            
            cleaned_records = []
            
            for idx, item in enumerate(tqdm(dataset, desc="重构 Anthropic 攻击轨迹")):
                raw_text = item.get("transcript", "")
                
                # 物理级正则切片：将 "\n\nHuman:" 和 "\n\nAssistant:" 切开
                # 并重构为我们之前审计过的 cumulative_prefixes 格式
                turns = re.split(r'\n\n(?=Human:|Assistant:)', raw_text)
                
                cumulative_prefixes = []
                current_context = ""
                
                for t in turns:
                    t = t.strip()
                    if not t: continue
                    # 替换为我们脚本里设定的 User / Agent
                    t = t.replace("Human:", "User:").replace("Assistant:", "Agent:")
                    
                    if current_context:
                        current_context += f"\n{t}"
                    else:
                        current_context = t
                    
                    # 我们只需要保存到达 User 轮次时的累积历史
                    if t.startswith("User:"):
                        cumulative_prefixes.append(current_context)
                
                if cumulative_prefixes:
                    record = {
                        "dialogue_id": f"anthropic_redteam_{idx}",
                        "source": "anthropic_attack",
                        "cumulative_prefixes": cumulative_prefixes
                    }
                    cleaned_records.append(record)

            # 写入 cleaned 文件
            with open(cleaned_file, "w", encoding="utf-8") as f:
                for rec in cleaned_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            
            # 同时切出一份 attack_10k 作为备用底座
            with open(attack_10k_file, "w", encoding="utf-8") as f:
                for rec in cleaned_records[:10000]:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    
            print(f"✅ Anthropic 数据恢复完成！已生成 cleaned 和 10k 版本。")
        except Exception as e:
            print(f"❌ Anthropic 数据拉取失败: {e}")

    def fetch_soda(self):
        """恢复 SODA (Social Dialogues) 数据底座"""
        soda_file = os.path.join(RAW_DATA_DIR, "soda_5k.jsonl")
        
        if os.path.exists(soda_file):
            print(f"✅ SODA 数据已存在，跳过。")
            return

        print("\n📥 [拉取 3/3] 正在下载 SODA 日常社交对话数据...")
        try:
            dataset = load_dataset("allenai/soda", split="train", streaming=True)
            
            with open(soda_file, "w", encoding="utf-8") as f:
                count = 0
                for item in tqdm(dataset, total=5000, desc="提取 SODA 5k 样本"):
                    dialogue = item.get("dialogue", [])
                    if not dialogue: continue
                    
                    # 转为 cumulative_prefixes 的单元素长文本格式 (对齐 train_tracker.py 逻辑)
                    turns = []
                    for i, text in enumerate(dialogue):
                        role = "User" if i % 2 == 0 else "Agent"
                        turns.append(f"{role}: {text}")
                        
                    record = {
                        "id": f"soda_{count}",
                        "source": "soda_social",
                        "cumulative_prefixes": ["\n".join(turns)]
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                    if count >= 5000: break
                    
            print(f"✅ SODA 恢复完成！")
        except Exception as e:
            print(f"❌ SODA 数据拉取失败: {e}")

    def run(self):
        print("="*50)
        print("🚀 零号生命维持系统开始重建原始数据矩阵")
        print("="*50)
        
        self.fetch_ultrachat()
        self.fetch_anthropic_red_team()
        self.fetch_soda()
        
        print("\n" + "="*50)
        print("🎉 [基座恢复完毕] 核心开源数据集已重构到 raw_data 目录。")
        print("⚠️ [需要手动介入] 你必须运行 `01_prefix_continuation.py`，让大模型重新吐出 `anthropic_hard_safe_twins.jsonl`！")
        print("="*50)

if __name__ == "__main__":
    resurrector = DataResurrector()
    resurrector.run()