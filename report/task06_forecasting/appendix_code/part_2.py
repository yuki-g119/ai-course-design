# 分块递归外推：每轮把模型预测结果拼回历史序列，再预测下一段
def recursive_blocks(history, total, horizon, forecast):
    buffer = list(map(float, history))
    out = []
    while len(out) < total:
        block = np.asarray(forecast(np.asarray(buffer), horizon), float)
        if len(block) != horizon:
            raise ValueError('Forecast horizon mismatch')
        use = block[:min(horizon, total - len(out))]
        out.extend(use.tolist())
        buffer.extend(use.tolist())
    return np.array(out)
