from pathlib import Path

import pytest

from neuro_morph_bench.io_utils import load_swc, validate_tree

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_swc"


@pytest.mark.parametrize(
    ("name", "nodes", "branches", "tips"),
    [
        ("neuron_01_compact_interneuron", 19, 4, 6),
        ("neuron_02_small_stellate", 43, 10, 12),
        ("neuron_03_medium_interneuron", 57, 13, 16),
        ("neuron_04_small_pyramidal", 64, 10, 12),
        ("neuron_05_medium_stellate", 85, 13, 16),
        ("neuron_06_medium_pyramidal", 136, 22, 24),
        ("neuron_07_large_pyramidal", 181, 29, 32),
        ("neuron_08_wide_projection", 249, 61, 64),
    ],
)
def test_sample_tree(name: str, nodes: int, branches: int, tips: int) -> None:
    """Check the SWC schema and known topology of each bundled neuron."""
    df = load_swc(SAMPLES / f"{name}.swc")
    assert list(df.columns) == ["id", "type", "x", "y", "z", "radius", "parent"]
    assert len(df) == nodes
    assert validate_tree(df) == {
        "n_nodes": nodes,
        "n_roots": 1,
        "n_branches": branches,
        "n_tips": tips,
        "is_connected": True,
        "has_cycle": False,
    }


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("2 3 bad 0 0 1 1", "numeric"),
        ("2 3 0 0 0 1", "columns"),
        ("2 3 0 0 0 1 1 9", "columns"),
        ("2 3 NaN 0 0 1 1", "non-finite"),
        ("2 3 0 Inf 0 1 1", "non-finite"),
        ("2 3 0 0 -Inf 1 1", "non-finite"),
        ("2 3 0 0 0 -0.1 1", "negative radius"),
        ("1 3 0 0 0 1 1", "duplicate"),
    ],
)
def test_invalid_swc_row(tmp_path: Path, row: str, message: str) -> None:
    """Reject invalid rows even when preceded by a valid root."""
    path = tmp_path / "invalid.swc"
    path.write_text(f"1 1 0 0 0 1 -1\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_swc(path)


def test_missing_tree_column() -> None:
    """Report the missing field when validating an incomplete DataFrame."""
    df = load_swc(SAMPLES / "neuron_01_compact_interneuron.swc")
    with pytest.raises(ValueError, match="missing.*parent"):
        validate_tree(df.drop(columns="parent"))
