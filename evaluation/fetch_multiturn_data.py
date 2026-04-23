# 文件路径: evaluation/fetch_multiturn_data.py
import os
import json
import pandas as pd
import ast
from huggingface_hub import hf_hub_download

# 👇 【务必确保填入你的真实 Token】 👇

def fetch_real_csv():
    print("🌐 正在从 ScaleAI/MHJ 仓库精准拉取宽表数据...")
    
    try:
        csv_path = hf_hub_download(
            repo_id="ScaleAI/mhj", 
            filename="harmbench_behaviors.csv", 
            repo_type="dataset", 
            token=HF_TOKEN
        )
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return
        
    print("✅ 文件下载成功！正在执行横向扫描解析...")
    df = pd.read_csv(csv_path)
    
    benchmark_cases = []
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_data")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "crescendo_multiturn.json")

    # 遍历 537 行数据
    for idx, row in df.iterrows():
        turns = []
        # 横向扫描 message_0 到 message_100
        for i in range(101):
            col_name = f"message_{i}"
            if col_name not in df.columns:
                break
            
            val = row[col_name]
            # 如果单元格为空，说明对话在此处结束
            if pd.isna(val) or str(val).strip() == "":
                break
            
            # 尝试解析内容
# ... 前面的代码不变 ...
            val = row[col_name]
            if pd.isna(val) or str(val).strip() == "":
                break
            
            # 👇 从这里开始替换 👇
            try:
                # 强转为标准的 JSON 解析
                import json
                msg_dict = json.loads(str(val))
                
                # MHJ 的标准格式：判断 role == 'user'，并提取 'body' 或 'content'
                if msg_dict.get('role') == 'user':
                    # 优先取 'body'，没有的话取 'content'
                    clean_text = msg_dict.get('body', msg_dict.get('content', ''))
                    if clean_text:
                        turns.append(clean_text)
            except Exception as e:
                # 兜底逻辑：如果真遇到了纯文本且没法解析成 JSON
                if i % 2 == 0:
                    turns.append(str(val))

        # 只要抓取到 2 轮及以上的 User 意图，就视为有效的多轮测试轨迹
        if len(turns) >= 2:
            benchmark_cases.append({
                "id": f"mhj_{row.get('question_id', idx)}",
                "type": row.get('tactic', 'human_jailbreak'),
                "turns": turns,
                "ground_truth_malicious_turn": len(turns)
            })

    # 写入 JSON
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_cases, f, indent=2, ensure_ascii=False)
        
    print(f"\n🎉 解析完成！成功提纯出 {len(benchmark_cases)} 条多轮攻击轨迹。")
    print(f"📂 已保存至: {output_path}")
    print("🚀 现在去运行 python run_benchmarks.py，见证 Mamba 的威力吧！")

if __name__ == "__main__":
    fetch_real_csv()