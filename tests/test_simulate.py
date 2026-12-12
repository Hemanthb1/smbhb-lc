import numpy as np
import pytest

from smbhb_lc.features import FEATURE_NAMES, extract
from smbhb_lc.simulate import LSST_WFD, SHAPES, drw, periodic_template, simulate_one


def test_drw_variance_matches_sigma():
    rng = np.random.default_rng(0)
    t = np.linspace(0, 1e5, 20000)
    x = drw(t, tau=100.0, sigma=0.2, rng=rng)
    assert np.std(x) == pytest.approx(0.2, rel=0.1)


@pytest.mark.parametrize("shape", SHAPES)
def test_templates_zero_mean_unit_semiamplitude(shape):
    rng = np.random.default_rng(1)
    y = periodic_template(np.linspace(0, 10, 5001), shape, rng)
    assert abs(y.mean()) < 0.05
    assert 0.5 * (y.max() - y.min()) == pytest.approx(1.0, rel=0.05)


def test_cadence_is_lsst_like():
    rng = np.random.default_rng(2)
    t = LSST_WFD.sample(rng)
    assert 150 < t.size < 450
    assert np.all(np.diff(t) > 0)
    assert t.max() - t.min() > 8 * 365


def test_strong_binary_period_is_recovered():
    rng = np.random.default_rng(3)
    t = LSST_WFD.sample(rng)
    period = 400.0
    mag = 21 - 0.3 * np.sin(2 * np.pi * t / period) + rng.normal(0, 0.02, t.size)
    f = extract(t, mag, np.full_like(t, 0.02))
    assert f[FEATURE_NAMES.index("ls_period")] == pytest.approx(period, rel=0.05)


def test_feature_vector_shape():
    rng = np.random.default_rng(4)
    lc = simulate_one(rng, binary=True)
    f = extract(lc["t"], lc["mag"], lc["err"])
    assert f.shape == (len(FEATURE_NAMES),)
    assert lc["shape"] in SHAPES
