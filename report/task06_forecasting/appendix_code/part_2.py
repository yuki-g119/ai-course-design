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
