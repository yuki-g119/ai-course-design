def require_sealed(manifest_path=None):
    """All prerequisites verified before the blind reader is even imported."""
    path = manifest_path or OUT / 'future_manifest.json'
    m = json.loads(path.read_text(encoding='utf8'))
    if sha(path) != (path.parent / 'future_manifest.sha256').read_text().strip():
        raise ValueError('Manifest changed')
    if m.get('status') != 'predictions_sealed':
        raise ValueError('Forecasts not sealed')
    if sha(path.parent / 'selection.json') != m['selection_sha256']:
        raise ValueError('Selection changed after freeze')
    cfg = m['config']
    expected = pd.date_range(cfg['future_start'], cfg['future_end'], freq='h')
    assert len(expected) == 4416
    for r in m['entries']:
        file = ROOT / r['prediction']
        assert sha(file) == r['prediction_sha256']
        f = pd.read_csv(file)
        idx = pd.DatetimeIndex(pd.to_datetime(f.ds))
        assert idx.equals(expected) and idx.tz is None and np.isfinite(f.prediction).all()
        if r.get('checkpoint'):
            assert sha(ROOT / r['checkpoint']) == r['checkpoint_sha256']
    return m
