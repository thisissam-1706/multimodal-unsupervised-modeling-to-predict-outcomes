import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config  # noqa: E402
from preprocess import preprocess_volume, select_frames  # noqa: E402

CFG = load_config()


def test_shape_finite_small_volume():
    vol = np.random.RandomState(0).randint(0, 255, (5, 300, 200)).astype(np.uint8)
    t, idx = preprocess_volume(vol, CFG)
    assert tuple(t.shape) == (5, 3, 224, 224)
    assert np.isfinite(t.numpy()).all()
    assert list(idx) == list(range(5))


def test_large_volume_subsampled_monotonic():
    max_f = CFG["preprocess"]["max_frames"]
    idx = select_frames(320, max_f)
    assert len(idx) == max_f and (np.diff(idx) > 0).all() and idx.min() >= 0 and idx.max() <= 319
    t, kept = preprocess_volume(np.random.RandomState(1).randint(0, 255, (320, 40, 30)).astype(np.uint8), CFG)
    assert t.shape[0] == max_f and np.array_equal(kept, idx)


def test_constant_volume_is_finite():
    t, _ = preprocess_volume(np.zeros((2, 50, 50), np.uint8), CFG)
    assert np.isfinite(t.numpy()).all()
