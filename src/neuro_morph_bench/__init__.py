"""neuro-morph-bench: 3D neuron morphology (.swc) benchmark toolkit."""

from neuro_morph_bench.benchmark import (
    evaluate_classification_folds,
    paired_significance_test,
    run_benchmark_suite,
    run_classification_benchmark,
    run_clustering_benchmark,
    run_runtime_scaling_benchmark,
)
from neuro_morph_bench.features import (
    SUPPORTED_METRICS,
    build_feature_matrix,
    compute_distance_matrix,
    extract_morph_features,
)
from neuro_morph_bench.io_utils import (
    SWC_COLUMNS,
    load_dataset,
    load_swc,
    validate_tree,
)
from neuro_morph_bench.plots import (
    generate_all_plots,
    plot_feature_and_distance_heatmaps,
    plot_method_comparison,
    plot_runtime_scaling,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SWC_COLUMNS",
    "SUPPORTED_METRICS",
    "load_swc",
    "validate_tree",
    "load_dataset",
    "extract_morph_features",
    "build_feature_matrix",
    "compute_distance_matrix",
    "run_clustering_benchmark",
    "run_classification_benchmark",
    "evaluate_classification_folds",
    "paired_significance_test",
    "run_runtime_scaling_benchmark",
    "run_benchmark_suite",
    "plot_feature_and_distance_heatmaps",
    "plot_method_comparison",
    "plot_runtime_scaling",
    "generate_all_plots",
]
