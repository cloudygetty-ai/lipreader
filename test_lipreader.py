"""Fast checks that need no model downloads: python -m pytest test_lipreader.py"""
import numpy as np
import torch

from engine import align
from lipreader import srt, stamp
from vision import REF, crop


def test_align_finds_each_token_in_order_including_repeats():
    lp = torch.full((12, 4), -9.0)
    lp[:, 0] = -1.0
    for t, tok in ((2, 1), (5, 1), (9, 3)):
        lp[t] = -9.0
        lp[t, tok] = -0.01
    assert align(lp, [1, 1, 3]) == [2, 5, 9]


def test_srt_splits_on_pauses_and_never_overlaps():
    w = lambda t, a, b: {"text": t, "t0": a, "t1": b}
    out = srt([{"words": [w("hello", 0, 0.4), w("there", 0.4, 2.6), w("friend", 3.5, 4)]}, {"words": [w("bye", 3.9, 4.5)]}])
    assert "hello there" in out and "00:00:03,500 --> 00:00:03,900\nfriend" in out
    assert stamp(3661.5) == "01:01:01,500"


def test_crop_centres_the_mouth_and_fills_missed_frames():
    img = np.zeros((256, 256), np.uint8)
    x, y = REF[3].round().astype(int)
    img[y - 2:y + 3, x - 2:x + 3] = 255
    buf = [(img, None if i == 5 else REF.copy(), (0.0, 0.0, 1.0), (129.0, 120.0, 100.0)) for i in range(12)]
    lip, face = crop(buf)
    assert lip.shape == face.shape == (12, 88, 88)
    for f in lip:
        assert np.abs(np.argwhere(f > 100).mean(0) - 44).max() < 1.5
