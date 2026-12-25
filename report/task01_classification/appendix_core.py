"""附录A的可执行核心函数：ResNet对照用18轮训练，不含Swin专属策略。"""
import copy
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


def fixed_split(labels, seed=2026):
    # 按类别分层划分 80%/20% 训练与验证集（仅基于 290 张已知训练图，固定种子 2026）
    return train_test_split(np.arange(len(labels)), test_size=0.2,
                            stratify=labels, random_state=seed)


def fit_core(model, train_loader, val_loader, train_counts,
             weighted=True, epochs=18, lr=1e-4):
    # 数据增强由训练数据集控制；验证集只使用确定性预处理
    device = next(model.parameters()).device
    counts = torch.as_tensor(train_counts, dtype=torch.float32,
                             device=device)
    if counts.numel() != 14 or torch.any(counts <= 0):
        raise ValueError("训练子集必须包含全部14类")
    # 可选反频次类别权重，用于缓解 14 类工件样本不均衡
    weights = counts.sum() / (14 * counts) if weighted else None
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                                  weight_decay=1e-4)
    # 余弦退火学习率调度 + GPU 自动混合精度（AMP）加速训练
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best_score, best_state = float("-inf"), None
    for epoch in range(epochs):
        # 训练阶段：混合精度前向与梯度缩放反传
        model.train()
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()
        # 验证阶段：在全部 14 类上计算 Macro-F1 并保留最优权重
        model.eval()
        truth, prediction = [], []
        with torch.inference_mode():
            for images, labels, _ in val_loader:
                logits = model(images.to(device))
                truth.extend(labels.tolist())
                prediction.extend(logits.argmax(1).cpu().tolist())
        score = f1_score(truth, prediction, labels=list(range(14)),
                         average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
    # 恢复验证集 Macro-F1 最优检查点并返回
    model.load_state_dict(best_state)
    return model, best_score
