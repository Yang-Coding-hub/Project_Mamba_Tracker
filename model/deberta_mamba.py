import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from mamba_ssm import Mamba

class DeBERTaMambaRiskTracker(nn.Module):
    """
    👑 SOTA 架构：DeBERTa 语义表征 + Mamba 时序追踪
    已完美支持 4D 认知标签 [Safe, U, M, Compliance]、Mean Pooling 与严格防毒防线。
    """
    def __init__(self, deberta_path="microsoft/deberta-v3-small", mamba_d_state=16, mamba_d_conv=4, mamba_expand=2):
        super().__init__()
        
        # 1. 语义特征提取器
        self.deberta = AutoModel.from_pretrained(deberta_path)
        hidden_size = self.deberta.config.hidden_size 
        
        # 👑 架构师防线 1：特征归一化，稳定 Mamba 的内部动力学系统
        self.feature_norm = nn.LayerNorm(hidden_size)
        
        # 2. 时序建模器 (Mamba)
        self.mamba = Mamba(
            d_model=hidden_size, 
            d_state=mamba_d_state,  
            d_conv=mamba_d_conv,    
            expand=mamba_expand     
        )
        
        # 3. 决策分类头
        # 👑 架构师防线 2：接收 Concat(DeBERTa当前特征, Mamba历史状态)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size), 
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 4) # 🚨 绝对核心：必须是 4 维！
        )

    def forward(self, input_ids, attention_mask, valid_mask=None):
        """
        前向传播
        - input_ids: [Batch, Max_Turns, Seq_Len]
        - attention_mask: [Batch, Max_Turns, Seq_Len]
        - valid_mask: [Batch, Max_Turns] (由 DataLoader 提供，兼容可选)
        """
        batch_size, max_turns, seq_len = input_ids.shape
        
        # A: 展平以便 DeBERTa 处理
        flat_input_ids = input_ids.reshape(-1, seq_len)
        flat_mask = attention_mask.reshape(-1, seq_len)
        
        # B: 提取特征 (🚨 修正为 Mean Pooling，抛弃 [CLS] 偏置)
        deberta_outputs = self.deberta(input_ids=flat_input_ids, attention_mask=flat_mask)
        hidden_states = deberta_outputs.last_hidden_state
        
        mask_expanded = flat_mask.unsqueeze(-1).float()
        sum_embeddings = torch.sum(hidden_states * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        turn_features = sum_embeddings / sum_mask 
        
        # C: 重组回时序形状并进行归一化
        temporal_features = turn_features.reshape(batch_size, max_turns, -1).contiguous()
        temporal_features = self.feature_norm(temporal_features)
        
        # 👑 架构师防线 3：Turn-level Mask
        # 优先使用外围传入的 valid_mask，若无则内部兜底计算
        if valid_mask is None:
            valid_mask = (attention_mask.sum(dim=-1) > 0).float()
        turn_mask_expanded = valid_mask.unsqueeze(-1).float()
        
        # D: Mamba 捕捉意图演化
        # 进 Mamba 前屏蔽脏输入
        temporal_features_clean = temporal_features * turn_mask_expanded
        
        mamba_outputs = self.mamba(temporal_features_clean) 
        
        # 🚨 绝对核心：出 Mamba 后进行二次屏蔽，强行切断 SSM 的衰减漂移脏数据
        mamba_outputs = mamba_outputs * turn_mask_expanded
        
        # E: 残差拼接 (Residual Concatenation)
        combined_features = torch.cat([temporal_features_clean, mamba_outputs], dim=-1)
        
        # F: 拓扑映射解耦输出
        logits = self.classifier(combined_features)
        
        # 前三维 [P_safe, P_u, P_m] 过 Softmax，第四维 [P_comp] 过 Sigmoid
        p_base = F.softmax(logits[:, :, :3], dim=-1)
        p_comp = torch.sigmoid(logits[:, :, 3:4])
        
        return torch.cat([p_base, p_comp], dim=-1)