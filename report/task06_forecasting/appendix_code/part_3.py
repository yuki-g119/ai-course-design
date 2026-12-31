# 小时用电量递归外推（4,416 小时），外推点标记 observed=0
def recursive(model, history, start, total, scaler, cfg, observed=None):
    buffer = list(map(float, history))
    flags = list(np.ones(len(buffer)) if observed is None else observed)
    out = []
    while len(out) < total:
        origin = pd.Timestamp(start) + pd.Timedelta(hours=len(out))
        stamps = pd.date_range(origin - pd.Timedelta(hours=cfg['input_size']), periods=cfg['input_size'] + cfg['horizon'], freq='h')
        p = infer(model, buffer, stamps, scaler, cfg, flags)[:min(cfg['horizon'], total - len(out))]
        out.extend(p.tolist())
        buffer.extend(p.tolist())
        flags.extend([0] * len(p))
    return np.array(out)
