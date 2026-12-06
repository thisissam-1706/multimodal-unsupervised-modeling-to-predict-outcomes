import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aggregate import run  # noqa: E402


def test_levels_and_counts():
    rows = []
    for dev, val in [("d1", 1.0), ("d2", 3.0)]:
        for lat in "lr":
            for vk in ("a", "b"):
                for f in range(3):
                    rows.append(dict(participant_id="1", device=dev, protocol=f"p{vk}", region="macula",
                                     laterality=lat, volume_key=f"{dev}{lat}{vk}", embedding=np.full(4, val, np.float32)))
    out = run(pd.DataFrame(rows))
    assert len(out["volume"]) == 8 and out["volume"].n_contributing.eq(3).all()
    assert out["eye"].n_contributing.eq(2).all()
    p = out["person"]
    assert set(p.device) == {"d1", "d2", "pooled"}
    assert np.allclose(p[p.device == "pooled"].embedding.iloc[0], 2.0)
    assert p[p.device == "d1"].n_contributing.iloc[0] == 2
