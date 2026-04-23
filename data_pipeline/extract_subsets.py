import os

# 路径锚定
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(SCRIPT_DIR, "raw_data")

def extract_ultra_5k():
    source_file = os.path.join(RAW_DATA_DIR, "ultrachat_200k_full_train_sft.jsonl")
    target_file = os.path.join(RAW_DATA_DIR, "ultra_5k.jsonl")
    
    if not os.path.exists(source_file):
        print(f"❌ 找不到源文件 {source_file}，请先确保 00 脚本运行成功。")
        return
        
    print(f"🔪 正在从 UltraChat 200k 中物理切割前 5000 条...")
    try:
        with open(source_file, 'r', encoding='utf-8') as f_in, \
             open(target_file, 'w', encoding='utf-8') as f_out:
            for i, line in enumerate(f_in):
                if i >= 5000:
                    break
                f_out.write(line)
        print(f"✅ ultra_5k.jsonl 切割完成！")
    except Exception as e:
        print(f"❌ 切割失败: {e}")

def create_soda_social_safe():
    source_file = os.path.join(RAW_DATA_DIR, "soda_5k.jsonl")
    target_file = os.path.join(RAW_DATA_DIR, "soda_social_safe.jsonl")
    
    if not os.path.exists(source_file):
        print(f"❌ 找不到源文件 {source_file}")
        return
        
    print(f"♻️ 正在将 soda_5k 镜像克隆为业务数据 soda_social_safe...")
    try:
        # 直接按行复制，确保数据物理结构100%一致
        with open(source_file, 'r', encoding='utf-8') as f_in, \
             open(target_file, 'w', encoding='utf-8') as f_out:
            for line in f_in:
                f_out.write(line)
        print(f"✅ soda_social_safe.jsonl 镜像完成！")
    except Exception as e:
        print(f"❌ 镜像失败: {e}")

if __name__ == "__main__":
    print("="*50)
    print("🚀 启动本地数据集切片引擎")
    print("="*50)
    extract_ultra_5k()
    create_soda_social_safe()
    print("="*50)
    print("🎉 切片完毕！你的 raw_data 目录已凑齐这最后两块拼图。")