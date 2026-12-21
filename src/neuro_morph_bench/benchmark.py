"""Comparative clustering, classification, statistical testing, and scaling benchmarks."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, f1_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from neuro_morph_bench.features import SUPPORTED_METRICS, compute_distance_matrix


def _validate_feature_array(X: np.ndarray, *, min_samples: int = 2) -> np.ndarray:
    """Validate and coerce feature matrix ``X`` to a finite 2D float64 array."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for X, got shape {arr.shape}.")
    if arr.shape[0] < min_samples or arr.shape[1] == 0:
        raise ValueError(
            f"Expected at least {min_samples} samples and 1 feature, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Feature matrix X contains non-finite values (NaN or Inf).")
    return arr


def _standardize_features(X: np.ndarray) -> np.ndarray:
    """Z-score standardize columns while safely mapping constant columns to 0.0."""
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    safe_std = np.where(std > 0.0, std, 1.0)
    return (X - mean) / safe_std


def _row_l2_normalize(X: np.ndarray) -> np.ndarray:
    """L2-normalize non-zero rows of a 2D array."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return X / safe_norms


def _distance_to_rbf_affinity(dist_matrix: np.ndarray) -> np.ndarray:
    """Convert a symmetric pairwise distance matrix into a connected RBF affinity matrix."""
    upper = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
    positive = upper[upper > 0.0]
    sigma = float(np.median(positive)) if positive.size > 0 else 1.0
    if not np.isfinite(sigma) or sigma <= 0.0:
        sigma = 1.0
    affinity = np.exp(-(dist_matrix**2) / (2.0 * sigma**2))
    affinity = 0.5 * (affinity + affinity.T)
    np.fill_diagonal(affinity, 1.0)
    return affinity


def _safe_silhouette(dist_matrix: np.ndarray, labels: np.ndarray) -> float:
    """Compute precomputed-metric silhouette score, returning 0.0 for degenerate clusterings."""
    n_samples = dist_matrix.shape[0]
    n_unique = int(np.unique(labels).size)
    if n_unique < 2 or n_unique >= n_samples:
        return 0.0
    score = float(silhouette_score(dist_matrix, labels, metric="precomputed"))
    return score if np.isfinite(score) else 0.0


def _fit_clustering_method(
    method: str,
    X_std: np.ndarray,
    dist_matrix: np.ndarray,
    metric: str,
    n_clusters: int,
    rep_seed: int,
) -> np.ndarray:
    """Run a single clustering method and return integer cluster assignments."""
    n_samples, n_features = X_std.shape
    X_km = _row_l2_normalize(X_std) if metric == "cosine" else X_std

    if method == "KMeans":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=rep_seed)
        return np.asarray(model.fit_predict(X_km), dtype=np.int64)

    if method == "PCA+KMeans":
        n_components = max(1, min(4, n_samples - 1, n_features))
        pca = PCA(n_components=n_components, svd_solver="full", random_state=rep_seed)
        X_proj = pca.fit_transform(X_std)
        if metric == "cosine":
            X_proj = _row_l2_normalize(X_proj)
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=rep_seed)
        return np.asarray(model.fit_predict(X_proj), dtype=np.int64)

    if method == "AgglomerativeClustering":
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="precomputed",
            linkage="average",
        )
        return np.asarray(model.fit_predict(dist_matrix), dtype=np.int64)

    if method == "SpectralClustering":
        affinity = _distance_to_rbf_affinity(dist_matrix)
        model = SpectralClustering(
            n_clusters=n_clusters,
            affinity="precomputed",
            assign_labels="kmeans",
            n_init=10,
            random_state=rep_seed,
        )
        return np.asarray(model.fit_predict(affinity), dtype=np.int64)

    raise ValueError(f"Unknown clustering method: {method!r}")


def run_clustering_benchmark(
    X: np.ndarray,
    y: np.ndarray | None = None,
    metrics: list[str] | None = None,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Benchmark multiple clustering methods across distance metrics.

    Compares ``KMeans``, ``PCA+KMeans``, ``AgglomerativeClustering``, and
    ``SpectralClustering`` across repeated runs with deterministic seeds derived
    from ``seed``.

    Parameters
    ----------
    X : np.ndarray
        2D feature matrix of shape ``(n_samples, n_features)`` with ``n_samples >= 3``.
    y : np.ndarray | None, optional
        Optional ground-truth 1D label array for Adjusted Rand Index (ARI) evaluation.
    metrics : list[str] | None, optional
        Distance metrics to evaluate. Defaults to ``["euclidean", "cosine", "cityblock"]``.
    n_repeats : int, default=10
        Number of repeated runs per ``(method, metric)`` pair.
    seed : int, default=42
        Random seed controlling all stochastic clustering initializations.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame with columns ``method``, ``metric``, ``runtime_sec_mean``,
        ``runtime_sec_std``, ``silhouette_mean``, ``silhouette_std``, plus
        ``ari_mean`` and ``ari_std`` when ``y`` is provided.

    Raises
    ------
    ValueError
        If ``X``, ``y``, ``metrics``, or ``n_repeats`` are invalid.
    """
    arr = _validate_feature_array(X, min_samples=3)
    n_samples = arr.shape[0]

    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")

    metric_list = list(SUPPORTED_METRICS) if metrics is None else list(metrics)
    if not metric_list:
        raise ValueError("metrics list must be non-empty.")
    invalid_metrics = [m for m in metric_list if m not in SUPPORTED_METRICS]
    if invalid_metrics:
        raise ValueError(
            f"Unsupported distance metric(s): {invalid_metrics}. "
            f"Supported metrics are: {', '.join(SUPPORTED_METRICS)}."
        )

    y_arr: np.ndarray | None = None
    if y is not None:
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
            raise ValueError(
                f"Expected 1D label array y of length {n_samples}, got shape {y_arr.shape}."
            )
        n_unique = int(np.unique(y_arr).size)
        n_clusters = max(2, min(n_unique, n_samples - 1))
    else:
        n_clusters = min(3, n_samples - 1)

    X_std = _standardize_features(arr)
    methods = ("KMeans", "PCA+KMeans", "AgglomerativeClustering", "SpectralClustering")
    rng = np.random.default_rng(seed)
    rep_seeds = rng.integers(0, 2**31 - 1, size=n_repeats, dtype=np.int64)

    rows: list[dict[str, Any]] = []
    for metric in metric_list:
        dist_matrix = compute_distance_matrix(arr, metric=metric, standardize=True)
        for method in methods:
            runtimes = np.empty(n_repeats, dtype=np.float64)
            silhouettes = np.empty(n_repeats, dtype=np.float64)
            aris = np.empty(n_repeats, dtype=np.float64) if y_arr is not None else None

            for idx, r_seed in enumerate(rep_seeds.tolist()):
                t0 = time.perf_counter()
                labels = _fit_clustering_method(
                    method=method,
                    X_std=X_std,
                    dist_matrix=dist_matrix,
                    metric=metric,
                    n_clusters=n_clusters,
                    rep_seed=int(r_seed),
                )
                runtimes[idx] = time.perf_counter() - t0
                silhouettes[idx] = _safe_silhouette(dist_matrix, labels)
                if aris is not None and y_arr is not None:
                    aris[idx] = float(adjusted_rand_score(y_arr, labels))

            record: dict[str, Any] = {
                "method": method,
                "metric": metric,
                "runtime_sec_mean": float(np.mean(runtimes)),
                "runtime_sec_std": float(np.std(runtimes)),
                "silhouette_mean": float(np.mean(silhouettes)),
                "silhouette_std": float(np.std(silhouettes)),
            }
            if aris is not None:
                record["ari_mean"] = float(np.mean(aris))
                record["ari_std"] = float(np.std(aris))
            rows.append(record)

    return pd.DataFrame(rows)


def _build_classifiers(n_samples: int, n_splits: int, seed: int) -> list[tuple[str, Pipeline]]:
    """Construct standard classification pipelines with leakage-free scaling."""
    min_train_size = max(1, n_samples - int(np.ceil(n_samples / n_splits)))
    knn_k = max(1, min(5, min_train_size))
    return [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
                ]
            ),
        ),
        (
            "RBF_SVM",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(kernel="rbf", random_state=seed)),
                ]
            ),
        ),
        (
            "RandomForest",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", RandomForestClassifier(n_estimators=100, random_state=seed)),
                ]
            ),
        ),
        (
            "KNN",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", KNeighborsClassifier(n_neighbors=knn_k)),
                ]
            ),
        ),
    ]


def evaluate_classification_folds(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Run stratified K-fold CV and return per-fold metric arrays for each classifier.

    Useful for downstream paired statistical testing via :func:`paired_significance_test`.
    """
    arr = _validate_feature_array(X, min_samples=4)
    n_samples = arr.shape[0]
    y_arr = np.asarray(y)
    if y_arr.ndim != 1 or y_arr.shape[0] != n_samples:
        raise ValueError(
            f"Expected 1D label array y of length {n_samples}, got shape {y_arr.shape}."
        )
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}.")

    unique_classes, class_counts = np.unique(y_arr, return_counts=True)
    if unique_classes.size < 2:
        raise ValueError("Classification requires at least 2 distinct classes in y.")
    min_class_count = int(np.min(class_counts))
    if n_splits > min_class_count:
        raise ValueError(
            f"n_splits={n_splits} exceeds the smallest class count ({min_class_count})."
        )

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(arr, y_arr))
    classifiers = _build_classifiers(n_samples=n_samples, n_splits=n_splits, seed=seed)

    results: dict[str, dict[str, np.ndarray]] = {}
    for method_name, pipeline in classifiers:
        bal_accs = np.empty(n_splits, dtype=np.float64)
        macro_f1s = np.empty(n_splits, dtype=np.float64)
        runtimes = np.empty(n_splits, dtype=np.float64)

        for fold_idx, (train_idx, test_idx) in enumerate(splits):
            t0 = time.perf_counter()
            pipeline.fit(arr[train_idx], y_arr[train_idx])
            y_pred = pipeline.predict(arr[test_idx])
            runtimes[fold_idx] = time.perf_counter() - t0

            y_true = y_arr[test_idx]
            bal_accs[fold_idx] = float(balanced_accuracy_score(y_true, y_pred))
            macro_f1s[fold_idx] = float(
                f1_score(y_true, y_pred, average="macro", zero_division=0)
            )

        results[method_name] = {
            "balanced_accuracy": bal_accs,
            "macro_f1": macro_f1s,
            "runtime_sec": runtimes,
        }

    return results


def run_classification_benchmark(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate classifiers using stratified K-fold cross-validation.

    Parameters
    ----------
    X : np.ndarray
        2D feature matrix of shape ``(n_samples, n_features)``.
    y : np.ndarray
        1D class label array of length ``n_samples`` with at least 2 classes.
    n_splits : int, default=5
        Number of stratified cross-validation folds.
    seed : int, default=42
        Random seed controlling fold splitting and stochastic classifiers.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``method``, ``balanced_accuracy_mean``,
        ``balanced_accuracy_std``, ``macro_f1_mean``, ``macro_f1_std``,
        ``runtime_sec_mean``, and ``runtime_sec_std``.

    Raises
    ------
    ValueError
        If ``X``, ``y``, or ``n_splits`` are invalid.
    """
    fold_results = evaluate_classification_folds(X=X, y=y, n_splits=n_splits, seed=seed)
    rows: list[dict[str, Any]] = []
    for method_name, scores in fold_results.items():
        rows.append(
            {
                "method": method_name,
                "balanced_accuracy_mean": float(np.mean(scores["balanced_accuracy"])),
                "balanced_accuracy_std": float(np.std(scores["balanced_accuracy"])),
                "macro_f1_mean": float(np.mean(scores["macro_f1"])),
                "macro_f1_std": float(np.std(scores["macro_f1"])),
                "runtime_sec_mean": float(np.mean(scores["runtime_sec"])),
                "runtime_sec_std": float(np.std(scores["runtime_sec"])),
            }
        )
    return pd.DataFrame(rows)


def paired_significance_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
) -> dict[str, float]:
    """Run a two-sided Wilcoxon signed-rank test on paired score arrays.

    Safely handles zero-variance (identical) paired inputs by returning
    ``{"statistic": 0.0, "p_value": 1.0}``.

    Parameters
    ----------
    scores_a : np.ndarray
        1D array of paired scores from method A.
    scores_b : np.ndarray
        1D array of paired scores from method B (same length as ``scores_a``).

    Returns
    -------
    dict[str, float]
        Dictionary ``{"statistic": float, "p_value": float}`` with finite floats.

    Raises
    ------
    ValueError
        If inputs are not 1D, are empty, differ in length, or contain non-finite values.
    """
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)

    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError(
            f"Expected 1D score arrays, got shapes {arr_a.shape} and {arr_b.shape}."
        )
    if arr_a.size == 0 or arr_a.size != arr_b.size:
        raise ValueError(
            f"Paired score arrays must be non-empty and equal length, "
            f"got {arr_a.size} and {arr_b.size}."
        )
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Score arrays must contain only finite numeric values.")

    diffs = arr_a - arr_b
    if not np.any(np.abs(diffs) > 0.0):
        return {"statistic": 0.0, "p_value": 1.0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        res = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")

    statistic = float(res.statistic)
    p_value = float(res.pvalue)
    if not np.isfinite(statistic) or not np.isfinite(p_value):
        return {"statistic": 0.0, "p_value": 1.0}

    return {"statistic": statistic, "p_value": float(np.clip(p_value, 0.0, 1.0))}


def run_runtime_scaling_benchmark(
    X: np.ndarray,
    sample_sizes: list[int] | None = None,
    metric: str = "euclidean",
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure clustering runtime scaling across increasing sample sizes.

    Parameters
    ----------
    X : np.ndarray
        2D feature matrix of shape ``(n_samples, n_features)``.
    sample_sizes : list[int] | None, optional
        Ordered list of sample counts to benchmark (each ``>= 4`` and ``<= n_samples``).
        Defaults to 4–5 evenly spaced sizes up to ``n_samples``.
    metric : str, default="euclidean"
        Distance metric used during the scaling benchmark.
    n_repeats : int, default=5
        Number of repeats at each sample size.
    seed : int, default=42
        Random seed controlling deterministic subsampling and clustering seeds.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``n_samples``, ``method``, ``metric``,
        ``runtime_sec_mean``, and ``runtime_sec_std``.
    """
    arr = _validate_feature_array(X, min_samples=4)
    total_n = arr.shape[0]

    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported distance metric {metric!r}. "
            f"Supported metrics are: {', '.join(SUPPORTED_METRICS)}."
        )
    if n_repeats < 1:
        raise ValueError(f"n_repeats must be >= 1, got {n_repeats}.")

    if sample_sizes is None:
        if total_n <= 10:
            sizes = sorted({max(4, total_n // 2), max(4, (3 * total_n) // 4), total_n})
        else:
            raw_sizes = np.linspace(max(6, total_n // 5), total_n, num=5)
            sizes = sorted({int(round(s)) for s in raw_sizes})
    else:
        sizes = sorted({int(s) for s in sample_sizes})
        if not sizes or any(s < 3 or s > total_n for s in sizes):
            raise ValueError(
                f"Each sample size must be in [3, {total_n}], got {sample_sizes}."
            )

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for n_sub in sizes:
        idx = rng.choice(total_n, size=n_sub, replace=False)
        X_sub = arr[idx]
        sub_seed = int(rng.integers(0, 2**31 - 1))
        df_sub = run_clustering_benchmark(
            X_sub,
            y=None,
            metrics=[metric],
            n_repeats=n_repeats,
            seed=sub_seed,
        )
        for row in df_sub.itertuples(index=False):
            records.append(
                {
                    "n_samples": n_sub,
                    "method": row.method,
                    "metric": row.metric,
                    "runtime_sec_mean": float(row.runtime_sec_mean),
                    "runtime_sec_std": float(row.runtime_sec_std),
                }
            )

    return pd.DataFrame(records)


def run_benchmark_suite(
    swc_dir: str | Path,
    output_dir: str | Path,
    metadata_csv: str | Path | None = None,
    label_col: str | None = None,
    n_repeats: int = 10,
    n_splits: int = 5,
    seed: int = 42,
    prefix: str = "allen",
    title_prefix: str = "Allen Cell Types",
) -> dict[str, Path]:
    """Run the full morphology benchmark pipeline and export CSV tables and PNG figures."""
    from neuro_morph_bench.features import build_feature_matrix
    from neuro_morph_bench.io_utils import load_dataset, validate_tree
    from neuro_morph_bench.plots import generate_all_plots

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = f"{prefix}_" if prefix else ""

    neurons, meta = load_dataset(swc_dir, metadata_csv=metadata_csv)
    tree_rows = []
    for nid, df in neurons:
        summary = validate_tree(df)
        tree_rows.append({"neuron_id": nid, **summary})
    tree_df = pd.DataFrame(tree_rows).set_index("neuron_id")

    feature_df = build_feature_matrix(neurons)
    X = feature_df.to_numpy(dtype=np.float64)
    dist_euc = compute_distance_matrix(X, metric="euclidean", standardize=True)

    y: np.ndarray | None = None
    if meta is not None and label_col is not None:
        if label_col not in meta.columns:
            raise ValueError(f"Label column {label_col!r} not found in metadata columns.")
        y = meta[label_col].astype(str).to_numpy()

    clustering_df = run_clustering_benchmark(X, y=y, n_repeats=n_repeats, seed=seed)
    scaling_df = run_runtime_scaling_benchmark(X, metric="euclidean", n_repeats=5, seed=seed)

    saved: dict[str, Path] = {}
    tree_path = out_dir / f"{file_prefix}tree_validation.csv"
    tree_df.to_csv(tree_path)
    saved["tree_validation"] = tree_path

    feat_path = out_dir / f"{file_prefix}features.csv"
    feature_df.to_csv(feat_path)
    saved["features"] = feat_path

    clust_path = out_dir / f"{file_prefix}clustering_benchmark.csv"
    clustering_df.to_csv(clust_path, index=False)
    saved["clustering_benchmark"] = clust_path

    scaling_path = out_dir / f"{file_prefix}runtime_scaling.csv"
    scaling_df.to_csv(scaling_path, index=False)
    saved["runtime_scaling"] = scaling_path

    classification_df: pd.DataFrame | None = None
    if y is not None:
        classification_df = run_classification_benchmark(X, y=y, n_splits=n_splits, seed=seed)
        clf_path = out_dir / f"{file_prefix}classification_benchmark.csv"
        classification_df.to_csv(clf_path, index=False)
        saved["classification_benchmark"] = clf_path

        fold_scores = evaluate_classification_folds(X, y=y, n_splits=n_splits, seed=seed)
        method_names = list(fold_scores.keys())
        sig_rows: list[dict[str, Any]] = []
        for i in range(len(method_names)):
            for j in range(i + 1, len(method_names)):
                m_a, m_b = method_names[i], method_names[j]
                for score_key in ("balanced_accuracy", "macro_f1"):
                    res = paired_significance_test(
                        fold_scores[m_a][score_key],
                        fold_scores[m_b][score_key],
                    )
                    sig_rows.append(
                        {
                            "task": "classification",
                            "score_metric": score_key,
                            "method_a": m_a,
                            "method_b": m_b,
                            "statistic": res["statistic"],
                            "p_value": res["p_value"],
                        }
                    )
        sig_df = pd.DataFrame(sig_rows)
        sig_path = out_dir / f"{file_prefix}significance_tests.csv"
        sig_df.to_csv(sig_path, index=False)
        saved["significance_tests"] = sig_path

    plot_paths = generate_all_plots(
        feature_df=feature_df,
        distance_matrix=dist_euc,
        clustering_df=clustering_df,
        scaling_df=scaling_df,
        classification_df=classification_df,
        output_dir=out_dir,
        metric="euclidean",
        prefix=prefix,
        title_prefix=title_prefix,
    )
    saved.update({f"plot_{k}": v for k, v in plot_paths.items()})
    return saved


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the neuro-morph-bench end-to-end benchmark suite."
    )
    parser.add_argument("--swc-dir", type=Path, required=True, help="Directory with .swc files.")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Optional metadata CSV.")
    parser.add_argument("--label-col", type=str, default=None, help="Metadata label column.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Output folder.")
    parser.add_argument("--n-repeats", type=int, default=10, help="Clustering repeats.")
    parser.add_argument("--n-splits", type=int, default=5, help="Stratified CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--prefix", type=str, default="allen", help="Output filename prefix.")
    parser.add_argument("--title-prefix", type=str, default="Allen Cell Types", help="Plot title.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running the benchmark suite."""
    args = _parse_args(argv)
    saved = run_benchmark_suite(
        swc_dir=args.swc_dir,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        label_col=args.label_col,
        n_repeats=args.n_repeats,
        n_splits=args.n_splits,
        seed=args.seed,
        prefix=args.prefix,
        title_prefix=args.title_prefix,
    )
    for key, path in saved.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
