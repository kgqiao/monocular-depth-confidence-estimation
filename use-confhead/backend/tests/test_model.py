import json
import struct

import numpy as np
import pytest

from use_confhead import assets
from use_confhead.engine import encode_frame
from use_confhead.sources import Frame

runs = assets.local_runs()
needs_assets = pytest.mark.skipif(not runs or not assets.da2_path("vitb").is_file(),
                                  reason="no checkpoints in the app data; run `use-confhead setup`")


@needs_assets
@pytest.mark.parametrize("run", runs, ids=lambda r: r.name)
def test_a_frame_gives_depth_and_a_confidence_grid(run):
    from use_confhead.model import Pipeline
    pipeline = Pipeline()
    info = pipeline.load(run)
    image = np.random.default_rng(0).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    result = pipeline.infer(image, 280)
    h, w = result.depth.shape
    assert (w, h) == (504, 280) and result.rgb.shape == (h, w, 3)
    grid = (h // 14 * info.patch_multiple, w // 14 * info.patch_multiple)
    assert result.confidence.shape == grid and result.depth_grid.shape == grid

    message = encode_frame(result, Frame(image, 7, 0.5), {"seq": 1})
    n = struct.unpack("<I", message[:4])[0]
    header = json.loads(message[4:4 + n])
    assert header["frame"]["index"] == 7 and header["grid"] == [grid[1], grid[0]]
    assert 4 + n + sum(size for _, size in header["parts"]) == len(message)


def test_box_stats_give_the_mean_at_any_threshold():
    from use_confhead.model import CONFIDENCE_BINS, box_stats
    disparity = np.arange(48, dtype=np.float32).reshape(6, 8)
    confidence = np.array([[0.1, 0.9], [0.9, 0.9], [0.1, 0.1]], dtype=np.float32)  # each cell covers 2 x 4 pixels
    stats = box_stats(disparity, confidence, np.array([[0, 0, 80, 20]], dtype=np.float32), (80, 60))[0]
    top = disparity[:2]
    assert stats[1].sum() == top.size and np.isclose(stats[0].sum(), top.sum())
    kept = slice(CONFIDENCE_BINS // 2, None)
    assert stats[1, kept].sum() == 8 and np.isclose(stats[0, kept].sum(), top[:, 4:].sum())
