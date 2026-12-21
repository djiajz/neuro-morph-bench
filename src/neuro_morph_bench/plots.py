"""Publication-ready matplotlib visualizations for neuron morphology benchmarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

PALETTE = ("#2563EB", "#EA580C", "#059669", "#7C3AED", "#DC2626", "#0891B2")

_STYLE_PARAMS: dict[str, object] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
}


def plot_feature_and_distance_heatmaps(
    feature_df: pd.DataFrame,
    distance_matrix: np.ndarray,
    output_path: str | Path,
    metric: str = "euclidean",
    title_prefix: str = "",
) -> Path:
    """Plot side-by-side standardized feature matrix and pairwise distance heatmaps.

    Parameters
    ----------
    feature_df : pd.DataFrame
        Neuron morphology feature matrix indexed by ``neuron_id``.
    distance_matrix : np.ndarray
        Symmetric ``(n_samples, n_samples)`` pairwise distance matrix.
    output_path : str | Path
        Destination image file path (e.g. ``results/feature_distance_heatmaps.png``).
    metric : str, default="euclidean"
        Distance metric name shown in the distance heatmap title.
    title_prefix : str, default=""
        Optional dataset label prepended to the figure suptitle.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    X = feature_df.to_numpy(dtype=np.float64)
    dist = np.asarray(distance_matrix, dtype=np.float64)
    n_samples = X.shape[0]

    # Order neurons via hierarchical clustering for clearer visual block structure.
    if n_samples >= 3 and np.any(dist > 0.0):
        condensed = squareform(0.5 * (dist + dist.T), checks=False)
        order = leaves_list(linkage(condensed, method="average"))
    else:
        order = np.arange(n_samples)

    X_ord = X[order]
    dist_ord = dist[np.ix_(order, order)]
    neuron_labels = [str(feature_df.index[i]) for i in order]
    feature_labels = [str(col) for col in feature_df.columns]

    # Standardize features per column for visual comparison on a common z-score scale.
    mean = np.mean(X_ord, axis=0)
    std = np.std(X_ord, axis=0)
    safe_std = np.where(std > 0.0, std, 1.0)
    X_z = np.clip((X_ord - mean) / safe_std, -3.0, 3.0)

    with mpl.rc_context(_STYLE_PARAMS):
        fig = Figure(figsize=(13.5, 5.8))
        FigureCanvasAgg(fig)
        axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1.0]})

        # Left panel: Z-scored feature heatmap.
        im_feat = axes[0].imshow(X_z, aspect="auto", cmap="coolwarm", vmin=-3.0, vmax=3.0)
        axes[0].grid(False)
        axes[0].set_title("Standardized Morphology Features (z-score)")
        axes[0].set_xticks(np.arange(len(feature_labels)))
        axes[0].set_xticklabels(feature_labels, rotation=40, ha="right", fontsize=8.5)
        if n_samples <= 20:
            axes[0].set_yticks(np.arange(n_samples))
            axes[0].set_yticklabels(neuron_labels, fontsize=8)
        else:
            step = max(1, n_samples // 12)
            ticks = np.arange(0, n_samples, step)
            axes[0].set_yticks(ticks)
            axes[0].set_yticklabels([neuron_labels[i] for i in ticks], fontsize=8)
        axes[0].set_ylabel("Neurons (hierarchically ordered)")
        cbar0 = fig.colorbar(im_feat, ax=axes[0], fraction=0.046, pad=0.04)
        cbar0.set_label("z-score (clipped ±3)")

        # Right panel: Pairwise distance heatmap.
        im_dist = axes[1].imshow(dist_ord, aspect="equal", cmap="viridis")
        axes[1].grid(False)
        axes[1].set_title(f"Pairwise Distance Matrix ({metric})")
        if n_samples <= 20:
            axes[1].set_xticks(np.arange(n_samples))
            axes[1].set_xticklabels(neuron_labels, rotation=45, ha="right", fontsize=7.5)
            axes[1].set_yticks(np.arange(n_samples))
            axes[1].set_yticklabels(neuron_labels, fontsize=7.5)
        else:
            step = max(1, n_samples // 10)
            ticks = np.arange(0, n_samples, step)
            axes[1].set_xticks(ticks)
            axes[1].set_xticklabels([str(i) for i in ticks], fontsize=8)
            axes[1].set_yticks(ticks)
            axes[1].set_yticklabels([str(i) for i in ticks], fontsize=8)
            axes[1].set_xlabel("Ordered neuron index")
        cbar1 = fig.colorbar(im_dist, ax=axes[1], fraction=0.046, pad=0.04)
        cbar1.set_label(f"{metric} distance")

        prefix = f"{title_prefix} — " if title_prefix else ""
        fig.suptitle(
            f"{prefix}Neuron Morphology Feature & Distance Overview (n={n_samples})",
            y=0.98,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(out_path, dpi=200)
    return out_path


def plot_method_comparison(
    clustering_df: pd.DataFrame,
    classification_df: pd.DataFrame | None,
    output_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Plot error-bar comparisons for clustering and classification benchmarks.

    Parameters
    ----------
    clustering_df : pd.DataFrame
        Output of :func:`neuro_morph_bench.benchmark.run_clustering_benchmark`.
    classification_df : pd.DataFrame | None
        Optional output of :func:`neuro_morph_bench.benchmark.run_classification_benchmark`.
    output_path : str | Path
        Destination PNG file path.
    title_prefix : str, default=""
        Optional dataset label prepended to the figure suptitle.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    has_ari = "ari_mean" in clustering_df.columns
    has_clf = classification_df is not None and not classification_df.empty
    n_panels = 1 + int(has_ari) + int(has_clf)

    methods = list(dict.fromkeys(clustering_df["method"].tolist()))
    metrics = list(dict.fromkeys(clustering_df["metric"].tolist()))
    x_pos = np.arange(len(methods), dtype=np.float64)
    bar_w = 0.72 / max(1, len(metrics))

    def _draw_grouped_clustering(ax: Axes, mean_col: str, std_col: str, title: str) -> None:
        for m_idx, metric in enumerate(metrics):
            sub = clustering_df[clustering_df["metric"] == metric].set_index("method")
            means = [float(sub.loc[m, mean_col]) for m in methods]
            stds = [float(sub.loc[m, std_col]) for m in methods]
            offsets = x_pos + (m_idx - (len(metrics) - 1) / 2.0) * bar_w
            ax.bar(
                offsets,
                means,
                width=bar_w * 0.92,
                yerr=stds,
                capsize=3.5,
                color=PALETTE[m_idx % len(PALETTE)],
                edgecolor="#1E293B",
                linewidth=0.6,
                label=metric,
                alpha=0.92,
            )
        ax.set_title(title)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(methods, rotation=22, ha="right", fontsize=9)
        ax.axhline(0.0, color="#475569", linewidth=0.8)
        ax.legend(title="Distance metric", fontsize=8.5, title_fontsize=8.5)

    with mpl.rc_context(_STYLE_PARAMS):
        fig = Figure(figsize=(5.4 * n_panels, 4.8))
        FigureCanvasAgg(fig)
        raw_axes = fig.subplots(1, n_panels)
        axes = [raw_axes] if n_panels == 1 else list(raw_axes)

        panel_idx = 0
        _draw_grouped_clustering(
            axes[panel_idx],
            mean_col="silhouette_mean",
            std_col="silhouette_std",
            title="Clustering: Silhouette (mean ± std)",
        )
        axes[panel_idx].set_ylabel("Score")
        panel_idx += 1

        if has_ari:
            _draw_grouped_clustering(
                axes[panel_idx],
                mean_col="ari_mean",
                std_col="ari_std",
                title="Clustering: ARI vs Labels (mean ± std)",
            )
            panel_idx += 1

        if has_clf and classification_df is not None:
            ax_clf = axes[panel_idx]
            clf_methods = classification_df["method"].tolist()
            clf_x = np.arange(len(clf_methods), dtype=np.float64)
            w = 0.34
            ax_clf.bar(
                clf_x - w / 2.0,
                classification_df["balanced_accuracy_mean"].to_numpy(dtype=np.float64),
                width=w,
                yerr=classification_df["balanced_accuracy_std"].to_numpy(dtype=np.float64),
                capsize=3.5,
                color=PALETTE[0],
                edgecolor="#1E293B",
                linewidth=0.6,
                label="Balanced Accuracy",
                alpha=0.92,
            )
            ax_clf.bar(
                clf_x + w / 2.0,
                classification_df["macro_f1_mean"].to_numpy(dtype=np.float64),
                width=w,
                yerr=classification_df["macro_f1_std"].to_numpy(dtype=np.float64),
                capsize=3.5,
                color=PALETTE[1],
                edgecolor="#1E293B",
                linewidth=0.6,
                label="Macro-F1",
                alpha=0.92,
            )
            ax_clf.set_title("Classification CV (mean ± std)")
            ax_clf.set_xticks(clf_x)
            ax_clf.set_xticklabels(clf_methods, rotation=22, ha="right", fontsize=9)
            ax_clf.set_ylim(0.0, 1.08)
            ax_clf.legend(fontsize=8.5)

        prefix = f"{title_prefix} — " if title_prefix else ""
        fig.suptitle(f"{prefix}Method Performance Comparison", y=0.98)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
        fig.savefig(out_path, dpi=200)
    return out_path


def plot_runtime_scaling(
    scaling_df: pd.DataFrame,
    output_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Plot runtime scaling curves (mean ± std) across sample sizes.

    Parameters
    ----------
    scaling_df : pd.DataFrame
        Output of :func:`neuro_morph_bench.benchmark.run_runtime_scaling_benchmark`.
    output_path : str | Path
        Destination PNG file path.
    title_prefix : str, default=""
        Optional dataset label prepended to the title.

    Returns
    -------
    Path
        Path to the saved PNG figure.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    methods = list(dict.fromkeys(scaling_df["method"].tolist()))

    with mpl.rc_context(_STYLE_PARAMS):
        fig = Figure(figsize=(7.6, 4.8))
        FigureCanvasAgg(fig)
        ax = fig.subplots(1, 1)

        for idx, method in enumerate(methods):
            sub = scaling_df[scaling_df["method"] == method].sort_values("n_samples")
            xs = sub["n_samples"].to_numpy(dtype=np.float64)
            ys = sub["runtime_sec_mean"].to_numpy(dtype=np.float64) * 1000.0
            yerr = sub["runtime_sec_std"].to_numpy(dtype=np.float64) * 1000.0
            color = PALETTE[idx % len(PALETTE)]

            ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=5.5, color=color, label=method)
            ax.fill_between(xs, np.maximum(0.0, ys - yerr), ys + yerr, color=color, alpha=0.16)

        prefix = f"{title_prefix} — " if title_prefix else ""
        metric_name = str(scaling_df["metric"].iloc[0]) if "metric" in scaling_df.columns else ""
        metric_note = f" ({metric_name} metric)" if metric_name else ""
        ax.set_title(f"{prefix}Runtime Scaling vs Sample Size{metric_note}")
        ax.set_xlabel("Number of neurons (n_samples)")
        ax.set_ylabel("Runtime per fit (ms, mean ± std)")
        ax.set_ylim(bottom=0.0)
        ax.legend(title="Method", fontsize=9, title_fontsize=9)

        fig.tight_layout()
        fig.savefig(out_path, dpi=200)
    return out_path


def generate_all_plots(
    feature_df: pd.DataFrame,
    distance_matrix: np.ndarray,
    clustering_df: pd.DataFrame,
    scaling_df: pd.DataFrame,
    output_dir: str | Path,
    classification_df: pd.DataFrame | None = None,
    metric: str = "euclidean",
    prefix: str = "",
    title_prefix: str = "",
) -> dict[str, Path]:
    """Generate and save all three benchmark comparison figures into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    file_prefix = f"{prefix}_" if prefix else ""

    paths = {
        "heatmaps": plot_feature_and_distance_heatmaps(
            feature_df=feature_df,
            distance_matrix=distance_matrix,
            output_path=out_dir / f"{file_prefix}feature_distance_heatmaps.png",
            metric=metric,
            title_prefix=title_prefix,
        ),
        "method_comparison": plot_method_comparison(
            clustering_df=clustering_df,
            classification_df=classification_df,
            output_path=out_dir / f"{file_prefix}method_comparison.png",
            title_prefix=title_prefix,
        ),
        "runtime_scaling": plot_runtime_scaling(
            scaling_df=scaling_df,
            output_path=out_dir / f"{file_prefix}runtime_scaling.png",
            title_prefix=title_prefix,
        ),
    }
    return paths
