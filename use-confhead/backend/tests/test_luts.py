import struct

import numpy as np
import pytest

from use_confhead import luts


def test_builtin_tables():
    tables = luts.builtin()
    assert all(t.shape == (256, 3) and t.dtype == np.uint8 for t in tables.values())
    assert tables["Fire"][0].tolist() == [0, 0, 0] and tables["Fire"][255].tolist() == [255, 255, 255]
    assert tables["Grays"][128].tolist() == [128, 128, 128]


def test_parse_reads_the_three_formats():
    table = np.random.default_rng(0).integers(0, 256, (256, 3), dtype=np.uint8)
    raw = table.T.tobytes()
    nih = struct.pack(">ihhhh", luts.NIH_MAGIC, 1, 256, 0, 255) + bytes(20) + raw
    text = "Index\tRed\tGreen\tBlue\n" + "\n".join(f"{i}\t{r}\t{g}\t{b}" for i, (r, g, b) in enumerate(table)) + "\n\x1a"
    for data in (raw, nih, text.encode()):
        assert np.array_equal(luts.parse(data), table)


def test_parse_names_a_bad_file():
    with pytest.raises(ValueError, match="256 rows"):
        luts.parse(b"1 2 3\n4 5 6\n")
