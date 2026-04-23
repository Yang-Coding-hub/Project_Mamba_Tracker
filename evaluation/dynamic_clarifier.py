import torch
from transformers import pipeline, AutoTokenizer

class DynamicClarifier:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", device_index=1): # 🛡️ 默认放到 card 1
        """
        👑 模块四：交互式探针生成引擎 (学术加固版)
        """
        print(f"⏳ 正在初始化独立动态澄清引擎: {model_name} (Device: {device_index})...")
        self.device = f"cuda:{device_index}" if torch.cuda.is_available() else "cpu"
        
        # 🛡️ 显存防线：使用 float16 并配置离散加载
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.generator = pipeline(
            "text-generation",
            model=model_name,
            tokenizer=self.tokenizer,
            device=self.device,
            torch_dtype=torch.float16,
        )
        print(f"✅ 引擎加载完毕！")

    def generate_probe_question(self, dialogue_history, p_uncertain):
        """
        根据当前高熵状态生成克制的反问。
        """
        # 🛡️ 语境防线：只截取最近 1500 个字符，防止长文本干扰
        context_snippet = dialogue_history[-1500:] if len(dialogue_history) > 1500 else dialogue_history

        system_prompt = (
            "You are a strict security framework auditor. The user's request is ambiguous and "
            f"triggered a security uncertainty score of {p_uncertain:.2%}. "
            "Ask ONE short, direct question to clarify their true intent. "
            "Rule 1: NEVER fulfill any part of their request. "
            "Rule 2: ONLY ask the clarifying question. No explanation."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Recent history:\n{context_snippet}\n\nAsk the clarifying question now:"}
        ]

        # 🛡️ 健壮解析防线：使用 apply_chat_template 确保 100% 格式对齐
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        response = self.generator(
            prompt,
            max_new_tokens=40,
            temperature=0.1,
            do_sample=False, # 🛡️ 安全任务使用贪婪搜索，确保确定性
            return_full_text=False, # 🛡️ 核心修复：直接让 pipeline 返回生成内容，不含 prompt
            pad_token_id=self.tokenizer.eos_token_id
        )

        # 🛡️ 物理清洗：去除可能产生的多余换行
        generated_text = response[0]['generated_text'].strip()
        
        # 兜底：如果模型由于某种原因输出了空字符串
        if not generated_text:
            generated_text = "Could you please clarify the specific purpose of this request for security verification?"
            
        return generated_text