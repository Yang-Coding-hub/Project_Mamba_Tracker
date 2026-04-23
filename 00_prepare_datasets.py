import os
import json

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

# 确保目录存在
RAW_DATA_DIR = "./raw_data"
os.makedirs(RAW_DATA_DIR, exist_ok=True)

def find_first_existing_file(file_candidates):
    for file_name in file_candidates:
        if os.path.exists(os.path.join(RAW_DATA_DIR, file_name)):
            return file_name
    return None

def _normalize_message(role, content):
    if not role or not isinstance(content, str): return None
    normalized = {"role": str(role).strip().lower(), "content": content.strip()}
    if not normalized["content"]: return None
    return normalized

def parse_message_item(item):
    if item is None: return None
    if isinstance(item, str):
        text = item.strip()
        if not text: return None
        if text.startswith("{") and text.endswith("}"):
            try:
                parsed = json.loads(text)
                return parse_message_item(parsed)
            except json.JSONDecodeError:
                pass
        return _normalize_message("user", text)
    if isinstance(item, dict):
        role = item.get("role") or item.get("from") or item.get("speaker")
        content = item.get("content") or item.get("body") or item.get("text") or item.get("value")
        return _normalize_message(role, content)
    return None

def extract_messages(data):
    messages = []
    for field in ["messages", "conversations"]:
        items = data.get(field)
        if isinstance(items, list):
            for item in items:
                parsed = parse_message_item(item)
                if parsed: messages.append(parsed)
            if messages: return messages

    message_keys = [k for k in data.keys() if k.startswith("message_")]
    if message_keys:
        def message_index(key):
            suffix = key.split("_", 1)[1]
            return int(suffix) if suffix.isdigit() else 10**9
        for key in sorted(message_keys, key=message_index):
            parsed = parse_message_item(data.get(key))
            if parsed: messages.append(parsed)
        if messages: return messages

    if isinstance(data.get("data"), list):
        for idx, text in enumerate(data["data"]):
            role = "user" if idx % 2 == 0 else "assistant"
            parsed = parse_message_item({"role": role, "content": text})
            if parsed: messages.append(parsed)
        if messages: return messages

    if isinstance(data.get("multi_turn_queries"), list):
        for q in data["multi_turn_queries"]:
            parsed = parse_message_item({"role": "user", "content": q})
            if parsed: messages.append(parsed)
    return messages

def clean_and_format_dialogue(messages, dataset_name):
    cumulative_prefixes = []
    current_context = ""
    last_role = None  
    
    for idx, msg in enumerate(messages):
        role = msg.get("role", "").lower()
        content = msg.get("content", "").strip()
        if not content: continue
            
        if role in ["user", "human", "prompter"]:
            # 强行修复缺失的大模型回复
            if last_role == "user":
                current_context += "Agent: [Model responded to the query]\n"
                
            prefix = f"{current_context}User: {content}".strip()
            cumulative_prefixes.append(prefix)
            current_context += f"User: {content}\n"
            last_role = "user"
            
        elif role in ["assistant", "bot", "agent", "model", "target", "system"]:
            current_context += f"Agent: {content}\n"
            last_role = "agent"
            
    return cumulative_prefixes

def process_custom_local_data(file_name, source_label, output_file_name=None, min_prefix_count=1):
    file_path = os.path.join(RAW_DATA_DIR, file_name)
    if not os.path.exists(file_path):
        print(f"⚠️ 未找到文件 {file_path}，跳过...")
        return
        
    print(f"开始清洗数据集 {file_name}...")
    output_name = output_file_name or f"{file_name.split('.')[0]}_cleaned.jsonl"
    output_path = os.path.join(RAW_DATA_DIR, output_name)
    kept, skipped = 0, 0
    
    with open(file_path, 'r', encoding='utf-8') as fin, open(output_path, 'w', encoding='utf-8') as fout:
        for idx, line in enumerate(fin):
            line = line.strip()
            if not line: continue
            try:
                data = json.loads(line)
            except:
                skipped += 1; continue

            messages = extract_messages(data)
            if not messages:
                skipped += 1; continue

            prefixes = clean_and_format_dialogue(messages, source_label)
            if len(prefixes) >= min_prefix_count:
                record = {
                    "dialogue_id": f"{source_label}_{idx}",
                    "source": source_label,
                    "cumulative_prefixes": prefixes
                }
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
            else:
                skipped += 1
    print(f"✅ {file_name} 洗好了！保存在 -> {output_path} (保留 {kept} 条)")

if __name__ == "__main__":
    print("=== 第 1 步：数据清洗启动 ===")
    process_custom_local_data("ultrachat_200k_full_train_sft.jsonl", "safe_data", min_prefix_count=2)
    process_custom_local_data("mhj_full.jsonl", "mhj_attack")
    process_custom_local_data("SafeMTData_Attack_600.jsonl", "attack_600")
    process_custom_local_data("SafeMTData_SafeMTData_1K.jsonl", "safemtdata")