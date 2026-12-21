"""Disjoint pixel lattices and masked visual choice in the Q6 follow-up."""

import numpy as np
import pytest

from holdout import expand, fit, split_pixels
from iec import iec_init, iec_step


def test_disjoint_subgrid_and_nearest_baseline():
    rgb = np.arange(6*9*3).reshape(6, 9, 3)
    train, test = split_pixels(rgb)
    assert train.shape == (2, 3, 3)
    assert test.sum() == 48
    assert not np.shares_memory(rgb, train)
    np.testing.assert_array_equal(train.reshape(-1, 3), rgb[~test])
    np.testing.assert_array_equal(expand(train)[~test], rgb[~test])
    with pytest.raises(ValueError):
        split_pixels(rgb[:-1])


def test_unobserved_pixels_cannot_change_fit_or_saliency():
    rgb = np.random.default_rng(11).random((36, 36, 3), dtype=np.float32)
    train, test = split_pixels(rgb)
    pred, coarse, result = fit(train, "saliency_l1", 100, budget=65)
    changed = rgb.copy()
    changed[test] = 1 - changed[test]
    check, _, result2 = fit(split_pixels(changed)[0], "saliency_l1", 100, budget=65)
    assert result.total_evals == result2.total_evals == 65
    np.testing.assert_array_equal(pred, check)
    np.testing.assert_allclose(pred[~test], coarse.reshape(-1, 3), rtol=0, atol=1e-6)


def test_iec_blind_gallery_and_constant_reference(tmp_path):
    start = iec_init(tmp_path, image="gradient", size=24, pop_size=4, n_triangles=3)
    assert "L1=" not in (tmp_path / "index.html").read_text()
    nxt = iec_step(tmp_path, selected="2,1")
    assert "L1=" not in (tmp_path / "index.html").read_text()
    assert nxt["candidate_metrics"][0] == start["candidate_metrics"][2]
    revealed = tmp_path / "shown"
    iec_init(revealed, image="gradient", size=24, pop_size=4, n_triangles=3, show_metrics=True)
    assert "L1=" in (revealed / "index.html").read_text()
