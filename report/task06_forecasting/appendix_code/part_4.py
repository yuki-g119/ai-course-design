# 独立盲测前置封印校验：在导入真实盲测数据前逐项核验清单、预测与权重哈希
def require_sealed(manifest_path=None):
    """逐项核对预测清单、选模快照、4,416 小时时间索引与模型检查点 SHA-256。"""
    path = manifest_path or OUT / 'future_manifest.json'
    m = json.loads(path.read_text(encoding='utf8'))
    # 1. 校验清单本身及冻结状态、选模配置哈希未被篡改
    if sha(path) != (path.parent / 'future_manifest.sha256').read_text().strip():
        raise ValueError('Manifest changed')
    if m.get('status') != 'predictions_sealed':
        raise ValueError('Forecasts not sealed')
    if sha(path.parent / 'selection.json') != m['selection_sha256']:
        raise ValueError('Selection changed after freeze')
    # 2. 构造目标外推区间（2010-05-01 至 2010-10-31，共 4,416 小时）
    cfg = m['config']
    expected = pd.date_range(cfg['future_start'], cfg['future_end'], freq='h')
    assert len(expected) == 4416
    # 3. 逐模型校验预测文件哈希、时间戳完整性、有限数值及对应权重哈希
    for r in m['entries']:
        file = ROOT / r['prediction']
        assert sha(file) == r['prediction_sha256']
        f = pd.read_csv(file)
        idx = pd.DatetimeIndex(pd.to_datetime(f.ds))
        assert idx.equals(expected) and idx.tz is None and np.isfinite(f.prediction).all()
        if r.get('checkpoint'):
            assert sha(ROOT / r['checkpoint']) == r['checkpoint_sha256']
    return m
