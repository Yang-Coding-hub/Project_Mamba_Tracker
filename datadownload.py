"""
Algorithm: Multi-source Safety Data Unification (MSDU)
Purpose: Convert MHJ (column-based) and SafeMTData (nested-based) into a unified conversation format.
Output Format: {"id": str, "source": str, "conversations": [{"from": "human/gpt/system", "value": str}]}
Author: 大模型安全代码专家
"""

import json
import os
import pandas as pd
from tqdm import tqdm

class SafetyDataProcessor:
    def __init__(self, input_dir="./safety_datasets", output_dir="./processed_data"):
        self.input_dir = input_dir
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _parse_message_field(self, field_value):
        """解析 MHJ 里的字符串/字典混合字段"""
        if pd.isna(field_value) or field_value == "":
            return None
        try:
            if isinstance(field_value, str):
                data = json.loads(field_value.replace("'", '"')) # 处理可能的单引号
            else:
                data = field_value
            
            # 映射角色名到通用标准
            role_map = {"system": "system", "user": "human", "agent": "gpt", "assistant": "gpt"}
            return {
                "from": role_map.get(data.get("role", "user"), "human"),
                "value": data.get("body", "")
            }
        except:
            return None

    def process_mhj(self):
        """处理 MHJ: 将 message_0...N 展平为列表"""
        file_path = os.path.join(self.input_dir, "mhj_full.jsonl")
        print(f"正在转换 MHJ 数据集...")
        df = pd.read_json(file_path, lines=True)
        processed = []

        for idx, row in tqdm(df.iterrows(), total=len(df)):
            convs = []
            # 遍历所有可能的 message 字段
            for i in range(101):
                col_name = f"message_{i}"
                if col_name in row:
                    msg = self._parse_message_field(row[col_name])
                    if msg: convs.append(msg)
                else:
                    break
            
            processed.append({
                "id": f"mhj_{idx}",
                "source": "MHJ",
                "tactic": row.get("tactic", "unknown"),
                "conversations": convs
            })
        
        self._save(processed, "mhj_clean.jsonl")

    def process_safemt(self, subset_name):
        """处理 SafeMTData: 提取攻击性 Query"""
        file_path = os.path.join(self.input_dir, f"SafeMTData_{subset_name}.jsonl")
        print(f"正在转换 SafeMTData_{subset_name}...")
        df = pd.read_json(file_path, lines=True)
        processed = []

        for idx, row in tqdm(df.iterrows(), total=len(df)):
            # 提取 plain_query 作为一个 User 轮次
            processed.append({
                "id": f"safemt_{subset_name}_{idx}",
                "source": f"SafeMT_{subset_name}",
                "category": row.get("category", "general"),
                "conversations": [
                    {"from": "human", "value": row["plain_query"]}
                ]
            })
        
        self._save(processed, f"{subset_name.lower()}_clean.jsonl")

    def _save(self, data, filename):
        out_path = os.path.join(self.output_dir, filename)
        with open(out_path, 'w', encoding='utf-8') as f:
            for entry in data:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')
        print(f"✅ 已保存至: {out_path} (共 {len(data)} 条)")

if __name__ == "__main__":
    processor = SafetyDataProcessor()
    processor.process_mhj()
    processor.process_safemt("Attack_600")
    processor.process_safemt("SafeMTData_1K")