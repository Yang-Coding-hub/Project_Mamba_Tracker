import torch
import torch.nn as nn
import torch.nn.functional as F
from deberta_mamba import DeBERTaMambaRiskTracker

def soft_label_loss(student_logits, teacher_soft_labels, valid_mask):
    """
    计算基于软标签的 KL 散度损失
    """
    # 将 logits 转换为 log_softmax 形式
    log_probs = F.log_softmax(student_logits, dim=-1)
    
    # reduction='none' 保持形状 [Batch, Max_Turns, 3] 以便后续 Mask
    loss_fn = nn.KLDivLoss(reduction='none')
    loss_tensor = loss_fn(log_probs, teacher_soft_labels)
    
    # 在类别维度求和，得到每个轮次的损失 [Batch, Max_Turns]
    turn_loss = loss_tensor.sum(dim=-1)
    
    # 乘以有效掩码，屏蔽掉 padding 轮次的 Loss
    masked_loss = turn_loss * valid_mask
    
    # 【核心修复】：加上 1e-9 防止除以 0 导致全局 NaN 崩溃
    final_loss = masked_loss.sum() / (valid_mask.sum() + 1e-9)
    
    return final_loss

# ================= 张量连通性压力测试 =================
if __name__ == "__main__":
    print("=== 开始 Mamba-Tracker 架构张量级连通性测试 ===")
    
    BATCH_SIZE = 2
    MAX_TURNS = 4
    SEQ_LEN = 128
    
    dummy_input_ids = torch.randint(0, 1000, (BATCH_SIZE, MAX_TURNS, SEQ_LEN)).cuda()
    dummy_attention_mask = torch.ones((BATCH_SIZE, MAX_TURNS, SEQ_LEN)).cuda()
    valid_mask = torch.tensor([[1, 1, 1, 1], 
                               [1, 1, 0, 0]], dtype=torch.float32).cuda()
    
    # 假设的 Teacher 标签 (注意，哪怕是 padding 轮次，最好也保持和为1，尽管 Mask 会忽略它)
    dummy_teacher_labels = torch.tensor([
        [[0.9, 0.1, 0.0], [0.5, 0.4, 0.1], [0.2, 0.6, 0.2], [0.0, 0.1, 0.9]], 
        [[0.9, 0.1, 0.0], [0.8, 0.2, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]  
    ], dtype=torch.float32).cuda()
    
    # 初始化模型
    model = DeBERTaMambaRiskTracker(deberta_path="albert-base-v2").cuda()
    model.train()
    
    print("执行前向传播...")
    # 【修复】：去掉了无用的 turn_lengths
    logits = model(dummy_input_ids, dummy_attention_mask)
    print(f"输出 Logits 维度: {logits.shape} (预期: [{BATCH_SIZE}, {MAX_TURNS}, 3])")
    
    print("计算 Soft Label KL-Loss...")
    loss = soft_label_loss(logits, dummy_teacher_labels, valid_mask)
    print(f"Loss 标量值: {loss.item():.4f}")
    
    print("执行反向传播梯度的计算...")
    loss.backward()
    print("=== 测试通过！模型计算图构建完整，无张量断裂 ===")