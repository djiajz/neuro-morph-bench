"""Pure NumPy/SciPy morphology feature extraction and pairwise distance matrices."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from neuro_morph_bench.io_utils import _validate_swc_dataframe

SUPPORTED_METRICS: tuple[str, ...] = ("euclidean", "cosine", "cityblock")


def _build_parent_index(ids: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Map each node's parent ID to its row index (-1 if root or missing)."""
    n_nodes = ids.size
    order = np.argsort(ids)
    sorted_ids = ids[order]

    pos = np.searchsorted(sorted_ids, parents)
    in_bounds = pos < n_nodes
    matched = np.zeros(n_nodes, dtype=bool)
    matched[in_bounds] = sorted_ids[pos[in_bounds]] == parents[in_bounds]

    parent_idx = np.full(n_nodes, -1, dtype=np.int64)
    parent_idx[matched] = order[pos[matched]]
    return parent_idx


def _compute_branch_metrics(
    coords: np.ndarray,
    parent_idx: np.ndarray,
    child_counts: np.ndarray,
    seg_lengths_by_node: np.ndarray,
) -> tuple[float, float]:
    """Compute mean tortuosity and mean path length across topological branches.

    A topological branch is a maximal unbranched path ending at a tip
    (``child_counts == 0``) or branch point (``child_counts >= 2``) and
    starting at its nearest ancestor root or branch point.
    """
    n_nodes = coords.shape[0]
    node_indices = np.arange(n_nodes, dtype=np.int64)
    has_valid_parent = (parent_idx >= 0) & (parent_idx != node_indices)

    endpoints = node_indices[has_valid_parent & (child_counts != 1)]
    if endpoints.size == 0:
        return 1.0, 0.0

    tortuosities: list[float] = []
    branch_lengths: list[float] = []

    for end_node in endpoints.tolist():
        path_length = 0.0
        curr = end_node
        seen: set[int] = set()
        while True:
            seen.add(curr)
            p_idx = int(parent_idx[curr])
            if p_idx < 0 or p_idx == curr or p_idx in seen:
                start_node = curr
                break
            path_length += float(seg_lengths_by_node[curr])
            curr = p_idx
            if child_counts[curr] >= 2 or parent_idx[curr] < 0 or parent_idx[curr] == curr:
                start_node = curr
                break

        branch_lengths.append(path_length)
        straight_dist = float(np.linalg.norm(coords[end_node] - coords[start_node]))
        if straight_dist > 1e-12:
            tortuosities.append(max(1.0, path_length / straight_dist))
        elif path_length <= 1e-12:
            tortuosities.append(1.0)

    mean_tortuosity = float(np.mean(tortuosities)) if tortuosities else 1.0
    mean_branch_length = float(np.mean(branch_lengths)) if branch_lengths else 0.0
    return mean_tortuosity, mean_branch_length


def _compute_max_path_distance(
    parent_idx: np.ndarray,
    seg_lengths_by_node: np.ndarray,
) -> float:
    """Compute maximum geodesic path distance from any node to its root."""
    n_nodes = parent_idx.size
    dist = np.full(n_nodes, -1.0, dtype=np.float64)

    for start in range(n_nodes):
        if dist[start] >= 0.0:
            continue
        chain: list[int] = []
        in_chain: set[int] = set()
        curr = start
        base_dist = 0.0
        while True:
            if dist[curr] >= 0.0:
                base_dist = float(dist[curr])
                break
            p_idx = int(parent_idx[curr])
            if p_idx < 0 or p_idx == curr or p_idx in in_chain:
                dist[curr] = 0.0
                base_dist = 0.0
                break
            chain.append(curr)
            in_chain.add(curr)
            curr = p_idx

        acc = base_dist
        for node in reversed(chain):
            acc += float(seg_lengths_by_node[node])
            dist[node] = acc

    return float(np.max(dist)) if n_nodes > 0 else 0.0


def extract_morph_features(df: pd.DataFrame) -> dict[str, float]:
    """Extract translation-invariant scalar morphology features from an SWC DataFrame.

    Uses pure ``NumPy`` / ``SciPy`` operations without optional external
    morphology dependencies.

    Parameters
    ----------
    df : pd.DataFrame
        Validated SWC DataFrame with required columns ``SWC_COLUMNS``.

    Returns
    -------
    dict[str, float]
        Dictionary of finite scalar morphology features, always including:
        ``total_length``, ``n_branches``, ``n_tips``, ``mean_radius``,
        ``max_euclidean_dist``, ``mean_tortuosity``, ``bbox_volume``,
        plus ``n_nodes``, ``max_path_dist``, ``mean_branch_length``,
        and ``std_radius``.

    Raises
    ------
    ValueError
        If ``df`` is empty, missing required columns, has duplicate IDs,
        non-finite values, or negative radii.
    """
    _validate_swc_dataframe(df, allow_empty=False)

    ids = df["id"].to_numpy(dtype=np.int64, copy=False)
    parents = df["parent"].to_numpy(dtype=np.int64, copy=False)
    coords = df[["x", "y", "z"]].to_numpy(dtype=np.float64, copy=False)
    radii = df["radius"].to_numpy(dtype=np.float64, copy=False)
    n_nodes = ids.size

    parent_idx = _build_parent_index(ids, parents)
    node_indices = np.arange(n_nodes, dtype=np.int64)
    valid_edges = (parent_idx >= 0) & (parent_idx != node_indices)

    seg_lengths_by_node = np.zeros(n_nodes, dtype=np.float64)
    if np.any(valid_edges):
        child_coords = coords[valid_edges]
        parent_coords = coords[parent_idx[valid_edges]]
        seg_lengths_by_node[valid_edges] = np.linalg.norm(child_coords - parent_coords, axis=1)

    total_length = float(np.sum(seg_lengths_by_node))

    child_counts = np.bincount(parent_idx[valid_edges], minlength=n_nodes)
    n_branches = float(np.sum(child_counts >= 2))
    n_tips = float(np.sum(child_counts == 0))

    mean_radius = float(np.mean(radii))
    std_radius = float(np.std(radii))

    root_indices = np.flatnonzero(parents == -1)
    origin_idx = int(root_indices[0]) if root_indices.size > 0 else 0
    euclid_dists = np.linalg.norm(coords - coords[origin_idx], axis=1)
    max_euclidean_dist = float(np.max(euclid_dists))

    mean_tortuosity, mean_branch_length = _compute_branch_metrics(
        coords=coords,
        parent_idx=parent_idx,
        child_counts=child_counts,
        seg_lengths_by_node=seg_lengths_by_node,
    )
    max_path_dist = _compute_max_path_distance(
        parent_idx=parent_idx,
        seg_lengths_by_node=seg_lengths_by_node,
    )

    extents = np.max(coords, axis=0) - np.min(coords, axis=0)
    bbox_volume = float(np.prod(extents))

    features: dict[str, float] = {
        "total_length": total_length,
        "n_branches": n_branches,
        "n_tips": n_tips,
        "mean_radius": mean_radius,
        "max_euclidean_dist": max_euclidean_dist,
        "mean_tortuosity": mean_tortuosity,
        "bbox_volume": bbox_volume,
        "n_nodes": float(n_nodes),
        "max_path_dist": max_path_dist,
        "mean_branch_length": mean_branch_length,
        "std_radius": std_radius,
    }
    return features


def build_feature_matrix(neurons: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    """Build a feature matrix DataFrame from an ordered list of neurons.

    Parameters
    ----------
    neurons : list[tuple[str, pd.DataFrame]]
        Ordered ``(neuron_id, swc_df)`` pairs.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``neuron_id`` with finite ``float64`` feature columns.

    Raises
    ------
    ValueError
        If ``neurons`` is empty, contains duplicate ``neuron_id`` values, or
        produces any non-finite feature values.
    """
    if not neurons:
        raise ValueError("Cannot build feature matrix from an empty neuron list.")

    neuron_ids: list[str] = []
    seen_ids: set[str] = set()
    records: list[dict[str, float]] = []

    for neuron_id, swc_df in neurons:
        nid = str(neuron_id)
        if nid in seen_ids:
            raise ValueError(f"Duplicate neuron_id encountered: {nid!r}")
        seen_ids.add(nid)
        neuron_ids.append(nid)
        records.append(extract_morph_features(swc_df))

    feature_df = pd.DataFrame(
        records,
        index=pd.Index(neuron_ids, name="neuron_id"),
        dtype=np.float64,
    )
    if not np.all(np.isfinite(feature_df.to_numpy(dtype=np.float64, copy=False))):
        raise ValueError("Extracted feature matrix contains non-finite values.")
    return feature_df


def compute_distance_matrix(
    X: np.ndarray,
    metric: str = "euclidean",
    standardize: bool = True,
) -> np.ndarray:
    """Compute a symmetric pairwise distance matrix with zero diagonal.

    Parameters
    ----------
    X : np.ndarray
        2D feature matrix of shape ``(n_samples, n_features)``.
    metric : str, default="euclidean"
        Distance metric; one of ``"euclidean"``, ``"cosine"``, or ``"cityblock"``.
    standardize : bool, default=True
        If ``True``, z-score standardize each feature column before computing
        distances (constant columns are mapped safely to 0.0).

    Returns
    -------
    np.ndarray
        Pairwise distance matrix of shape ``(n_samples, n_samples)``, dtype
        ``float64``, symmetric, non-negative, with exact zero diagonal.

    Raises
    ------
    ValueError
        If ``metric`` is unsupported, ``X`` is not a non-empty 2D array, or
        ``X`` contains non-finite values.
    """
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported distance metric {metric!r}. "
            f"Supported metrics are: {', '.join(SUPPORTED_METRICS)}."
        )

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array for X, got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D array for X, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input feature matrix X contains non-finite values (NaN or Inf).")

    n_samples = arr.shape[0]
    if n_samples == 1:
        return np.zeros((1, 1), dtype=np.float64)

    if standardize:
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0)
        safe_std = np.where(std > 0.0, std, 1.0)
        arr = (arr - mean) / safe_std

    if metric == "cosine":
        norms = np.linalg.norm(arr, axis=1)
        zero_mask = norms <= 0.0
        unit = np.zeros_like(arr, dtype=np.float64)
        nonzero_mask = ~zero_mask
        unit[nonzero_mask] = arr[nonzero_mask] / norms[nonzero_mask, np.newaxis]

        dist = 1.0 - (unit @ unit.T)
        if np.any(zero_mask):
            dist[np.ix_(zero_mask, zero_mask)] = 0.0
        dist = np.clip(dist, 0.0, 2.0)
    else:
        dist = squareform(pdist(arr, metric=metric)).astype(np.float64, copy=False)
        dist = np.maximum(dist, 0.0)

    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float64, copy=False)
