"""SWC file loading, tree structure validation, and dataset alignment utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SWC_COLUMNS: list[str] = ["id", "type", "x", "y", "z", "radius", "parent"]


def _validate_swc_dataframe(df: pd.DataFrame, *, allow_empty: bool = False) -> None:
    """Validate that a DataFrame adheres to the canonical SWC schema."""
    missing = [col for col in SWC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"SWC DataFrame is missing required columns: {missing}")

    if df.empty:
        if allow_empty:
            return
        raise ValueError("SWC DataFrame is empty; expected at least one node.")

    ids = df["id"].to_numpy()
    if np.unique(ids).size != ids.size:
        raise ValueError("SWC DataFrame contains duplicate node IDs.")

    coords_and_radius = df[["x", "y", "z", "radius"]].to_numpy(dtype=np.float64, copy=False)
    if not np.all(np.isfinite(coords_and_radius)):
        raise ValueError("SWC contains non-finite coordinate or radius values (NaN or Inf).")

    if np.any(coords_and_radius[:, 3] < 0.0):
        raise ValueError("SWC contains negative radius values.")


def load_swc(path: str | Path) -> pd.DataFrame:
    """Load a standard 7-column ``.swc`` neuron morphology file.

    Comment lines beginning with ``#`` and blank lines are skipped.

    Parameters
    ----------
    path : str | Path
        Path to the ``.swc`` file.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``["id", "type", "x", "y", "z", "radius", "parent"]``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file contains malformed rows, wrong column count, non-finite
        coordinates, negative radii, duplicate node IDs, or no valid rows.
    """
    swc_path = Path(path)
    if not swc_path.is_file():
        raise FileNotFoundError(f"SWC file not found: {swc_path}")

    rows: list[tuple[int, int, float, float, float, float, int]] = []
    with swc_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) != len(SWC_COLUMNS):
                raise ValueError(
                    f"Malformed SWC row at {swc_path}:{line_num}: "
                    f"expected {len(SWC_COLUMNS)} columns, got {len(parts)}."
                )

            try:
                node_id = int(parts[0])
                node_type = int(parts[1])
                x = float(parts[2])
                y = float(parts[3])
                z = float(parts[4])
                radius = float(parts[5])
                parent = int(parts[6])
            except ValueError as exc:
                raise ValueError(
                    f"Malformed numeric value at {swc_path}:{line_num}: {raw_line.strip()!r}"
                ) from exc

            if node_id == -1:
                raise ValueError(
                    f"Invalid node id -1 at {swc_path}:{line_num}: -1 is reserved for root parent."
                )

            rows.append((node_id, node_type, x, y, z, radius, parent))

    if not rows:
        raise ValueError(f"SWC file contains no data rows: {swc_path}")

    df = pd.DataFrame(rows, columns=SWC_COLUMNS)
    df["id"] = df["id"].astype(np.int64)
    df["type"] = df["type"].astype(np.int64)
    df["x"] = df["x"].astype(np.float64)
    df["y"] = df["y"].astype(np.float64)
    df["z"] = df["z"].astype(np.float64)
    df["radius"] = df["radius"].astype(np.float64)
    df["parent"] = df["parent"].astype(np.int64)

    _validate_swc_dataframe(df, allow_empty=False)
    return df


def validate_tree(df: pd.DataFrame) -> dict[str, int | bool]:
    """Run topological sanity checks on an SWC morphology DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        SWC DataFrame containing columns ``SWC_COLUMNS``.

    Returns
    -------
    dict[str, int | bool]
        Summary dictionary with keys:
        ``"n_nodes"``, ``"n_roots"``, ``"n_branches"``, ``"n_tips"``,
        ``"is_connected"``, and ``"has_cycle"``.

    Raises
    ------
    ValueError
        If required columns are missing or node IDs are duplicated.
    """
    missing = [col for col in SWC_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"SWC DataFrame is missing required columns: {missing}")

    n_nodes = int(len(df))
    if n_nodes == 0:
        return {
            "n_nodes": 0,
            "n_roots": 0,
            "n_branches": 0,
            "n_tips": 0,
            "is_connected": False,
            "has_cycle": False,
        }

    ids = df["id"].to_numpy(dtype=np.int64, copy=False)
    parents = df["parent"].to_numpy(dtype=np.int64, copy=False)

    order = np.argsort(ids)
    sorted_ids = ids[order]
    if n_nodes > 1 and np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("SWC DataFrame contains duplicate node IDs.")

    # Map each node's parent ID to its positional row index (-1 if root or missing parent).
    pos = np.searchsorted(sorted_ids, parents)
    in_bounds = pos < n_nodes
    matched = np.zeros(n_nodes, dtype=bool)
    matched[in_bounds] = sorted_ids[pos[in_bounds]] == parents[in_bounds]

    parent_idx = np.full(n_nodes, -1, dtype=np.int64)
    parent_idx[matched] = order[pos[matched]]

    n_roots = int(np.sum(parents == -1))

    # Count children per node (ignoring self-loops for degree counts; self-loops are cycles).
    node_indices = np.arange(n_nodes, dtype=np.int64)
    self_loops = parent_idx == node_indices
    valid_edges = (parent_idx >= 0) & (~self_loops)

    child_counts = np.bincount(parent_idx[valid_edges], minlength=n_nodes)
    n_branches = int(np.sum(child_counts >= 2))
    n_tips = int(np.sum(child_counts == 0))

    # Cycle detection via 3-state traversal over parent pointers (functional graph).
    # State: 0 = unvisited, 1 = visiting (current path), 2 = finished.
    has_cycle = bool(np.any(self_loops))
    if not has_cycle:
        state = np.zeros(n_nodes, dtype=np.int8)
        for start in range(n_nodes):
            if state[start] != 0:
                continue
            path: list[int] = []
            curr = start
            while curr != -1 and state[curr] == 0:
                state[curr] = 1
                path.append(curr)
                curr = int(parent_idx[curr])
            if curr != -1 and state[curr] == 1:
                has_cycle = True
                break
            for visited_node in path:
                state[visited_node] = 2

    # Undirected connectivity via union-find over all valid edges.
    uf_parent = np.arange(n_nodes, dtype=np.int64)

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = int(uf_parent[x])
        return x

    edge_children = node_indices[valid_edges]
    edge_parents = parent_idx[valid_edges]
    components = n_nodes
    for u, v in zip(edge_children.tolist(), edge_parents.tolist(), strict=True):
        ru = _find(u)
        rv = _find(v)
        if ru != rv:
            uf_parent[ru] = rv
            components -= 1

    is_connected = components == 1

    return {
        "n_nodes": n_nodes,
        "n_roots": n_roots,
        "n_branches": n_branches,
        "n_tips": n_tips,
        "is_connected": bool(is_connected),
        "has_cycle": bool(has_cycle),
    }


def load_dataset(
    swc_dir: str | Path,
    metadata_csv: str | Path | None = None,
) -> tuple[list[tuple[str, pd.DataFrame]], pd.DataFrame | None]:
    """Load an ordered collection of ``.swc`` files and optional aligned metadata.

    Parameters
    ----------
    swc_dir : str | Path
        Directory containing ``.swc`` files. Files are sorted lexicographically
        by filename, and each ``neuron_id`` is taken from the filename stem.
    metadata_csv : str | Path | None, optional
        Optional CSV file containing a ``neuron_id`` column to align with the
        loaded neurons.

    Returns
    -------
    tuple[list[tuple[str, pd.DataFrame]], pd.DataFrame | None]
        ``(neurons, aligned_metadata)`` where ``neurons`` is an ordered list of
        ``(neuron_id, swc_df)`` tuples and ``aligned_metadata`` is either ``None``
        or a DataFrame indexed by ``neuron_id`` in matching order.

    Raises
    ------
    FileNotFoundError
        If ``swc_dir`` or ``metadata_csv`` does not exist.
    ValueError
        If ``swc_dir`` is not a directory, contains no ``.swc`` files, or if
        metadata alignment fails due to missing/duplicate ``neuron_id`` entries.
    """
    dir_path = Path(swc_dir)
    if not dir_path.exists():
        raise FileNotFoundError(f"SWC directory not found: {dir_path}")
    if not dir_path.is_dir():
        raise ValueError(f"Expected a directory for swc_dir, got: {dir_path}")

    swc_files = sorted(dir_path.glob("*.swc"), key=lambda p: p.name)
    if not swc_files:
        raise ValueError(f"No .swc files found in directory: {dir_path}")

    neurons: list[tuple[str, pd.DataFrame]] = [
        (file_path.stem, load_swc(file_path)) for file_path in swc_files
    ]

    if metadata_csv is None:
        return neurons, None

    meta_path = Path(metadata_csv)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_path}")

    meta_df = pd.read_csv(meta_path)
    if "neuron_id" not in meta_df.columns:
        raise ValueError(f"Metadata CSV {meta_path} must contain a 'neuron_id' column.")

    meta_df = meta_df.copy()
    meta_df["neuron_id"] = meta_df["neuron_id"].astype(str)
    if meta_df["neuron_id"].duplicated().any():
        raise ValueError(f"Metadata CSV {meta_path} contains duplicate 'neuron_id' values.")

    meta_df = meta_df.set_index("neuron_id")
    neuron_ids = [neuron_id for neuron_id, _ in neurons]
    missing_ids = [nid for nid in neuron_ids if nid not in meta_df.index]
    if missing_ids:
        raise ValueError(
            f"Metadata CSV {meta_path} is missing entries for neuron_ids: {missing_ids}"
        )

    aligned_meta = meta_df.loc[neuron_ids].copy()
    aligned_meta.index.name = "neuron_id"
    return neurons, aligned_meta
