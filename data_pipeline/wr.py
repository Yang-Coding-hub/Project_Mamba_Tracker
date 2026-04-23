# 终端进入 data_pipeline/raw_data 目录后运行 python：
import os

file_path = "homonyms_safe.jsonl"
with open(file_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# 强行复制 10 遍并写回原文件
with open(file_path, "w", encoding="utf-8") as f:
    for _ in range(10):
        f.writelines(lines)

print(f"✅ 成功！抗体数据已增殖 10 倍，目前共有 {len(lines) * 10} 条防误杀记录。")