from pathlib import Path

import numpy as np
import pytest

from neuro_morph_bench.features import compute_distance_matrix, extract_morph_features
from neuro_morph_bench.io_utils import load_swc

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_swc"


@pytest.mark.parametrize("path", sorted(SAMPLES.glob("*.swc")), ids=lambda p: p.stem)
def test_translation_invariance(path: Path) -> None:
    """Moving the entire neuron preserves lengths and topology."""
    df = load_swc(path)
    original = extract_morph_features(df)
    shifted = df.copy()
    shifted[["x", "y", "z"]] += [101.25, -32.5, 7.75]
    translated = extract_morph_features(shifted)
    for key in ("total_length", "n_branches", "n_tips", "max_euclidean_dist"):
        assert np.isfinite(original[key])
        assert translated[key] == pytest.approx(original[key], rel=1e-12), key


@pytest.mark.parametrize(
    ("metric", "expected"), [("euclidean", 5.0), ("cosine", 1.0), ("cityblock", 7.0)]
)
@pytest.mark.parametrize("standardize", [True, False])
def test_distance_matrix(metric: str, expected: float, standardize: bool) -> None:
    """Check the matrix contract with a zero vector and a constant column."""
    x = np.array([[3, 0, 0], [0, 4, 0], [0, 0, 0], [1, 2, 0]], dtype=np.float32)
    distances = compute_distance_matrix(x, metric=metric, standardize=standardize)
    assert distances.shape == (len(x), len(x))
    assert distances.dtype == np.float64
    assert np.isfinite(distances).all()
    assert (distances >= 0).all()
    np.testing.assert_allclose(distances, distances.T)
    np.testing.assert_array_equal(np.diag(distances), 0.0)
    if not standardize:
        assert distances[0, 1] == pytest.approx(expected)


def test_invalid_metric() -> None:
    """Reject metrics outside the supported set."""
    with pytest.raises(ValueError, match="metric.*chebyshev"):
        compute_distance_matrix(np.eye(2), metric="chebyshev")
