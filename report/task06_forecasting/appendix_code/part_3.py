# 小时用电量长期递归外推（4,416 小时）：仅追加预测值并标记观测标志为 0
def recursive(model, history, start, total, scaler, cfg, observed=None):
    """起点之后仅向缓冲区追加预测值，严格不读取任何未来真实目标。"""
    buffer = list(map(float, history))
    flags = list(np.ones(len(buffer)) if observed is None else observed)
    out = []
    while len(out) < total:
        # 计算当前外推起点及对应输入/预测时间戳序列
        origin = pd.Timestamp(start) + pd.Timedelta(hours=len(out))
        stamps = pd.date_range(origin - pd.Timedelta(hours=cfg['input_size']), periods=cfg['input_size'] + cfg['horizon'], freq='h')
        p = infer(model, buffer, stamps, scaler, cfg, flags)[:min(cfg['horizon'], total - len(out))]
        out.extend(p.tolist())
        buffer.extend(p.tolist())
        # 外推点标记为非观测值（0），供模型区分历史实测与递归预测
        flags.extend([0] * len(p))
    return np.array(out)
