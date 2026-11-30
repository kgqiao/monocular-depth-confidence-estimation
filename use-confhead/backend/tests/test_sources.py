import cv2
import numpy as np
import pytest

from use_confhead import sources


@pytest.fixture
def video(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "VIDEO_DIR", tmp_path)
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (64, 48))
    for i in range(10):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()
    return path


def read_frames(source, n):
    frames = []
    while len(frames) < n:
        frame = source.read()
        if frame is not None:
            frames.append(frame)
    return frames


def test_every_frame_in_order_then_again(video):
    source = sources.open_source({"kind": "video", "name": "clip.mp4"}, pacing="every")
    assert [f.index for f in read_frames(source, 13)] == [*range(10), 0, 1, 2]
    source.close()


def test_realtime_skips_frames_for_a_slow_reader(video):
    import time
    source = sources.open_source({"kind": "video", "name": "clip.mp4"})
    first = read_frames(source, 1)[0]
    time.sleep(0.2)
    assert read_frames(source, 1)[0].index >= first.index + 3
    source.close()


def test_a_name_outside_the_folder_is_refused(video):
    with pytest.raises(sources.SourceError):
        sources.video_path("../clip.mp4")
