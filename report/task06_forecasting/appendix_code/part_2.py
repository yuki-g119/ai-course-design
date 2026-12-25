# 固定起点分块递归外推：仅将模型自身预测结果追加至历史缓冲，杜绝未来信息泄漏
def recursive_blocks(history, total, horizon, forecast):
    buffer = list(map(float, history))
    out = []
    while len(out) < total:
        # 基于当前历史缓冲生成下一段 horizon 步预测
        block = np.asarray(forecast(np.asarray(buffer), horizon), float)
        if len(block) != horizon:
            raise ValueError('Forecast horizon mismatch')
        use = block[:min(horizon, total - len(out))]
        out.extend(use.tolist())
        buffer.extend(use.tolist())
    return np.array(out)
