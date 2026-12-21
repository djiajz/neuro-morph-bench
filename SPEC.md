# neuro-morph-bench — Project Specification (SPEC.md)

## 1. Goal
Build a reproducible, tested, open-source Python benchmark evaluating optimization and data-science methods on 3D neuron morphology data (`.swc` format). The project demonstrates rigorous mathematical evaluation, clean numerical implementation (`NumPy`/`SciPy`), unit testing (`pytest`), and clear English documentation.

## 2. Target Environment & Dependencies
- Python >= 3.10
- Core libraries: `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `navis` (or `morphopy`)
- Optional UI: `streamlit`
- Testing & quality: `pytest`, `ruff`
- Data source: Public `.swc` neuron morphology reconstructions (e.g., Allen Cell Types via `allensdk`, or a small bundled synthetic/sample `.swc` set for offline unit tests so CI runs without downloading large datasets).

## 3. Repository Layout
```text
neuro-morph-bench/
├── SPEC.md                 # Single source of truth (this file)
├── AGENTS.md               # Agent rules, boundaries, and verification commands
├── pyproject.toml          # Dependencies, pytest & ruff configuration
├── README.md               # English project overview, setup, results, limitations
├── .github/
│   └── workflows/
│       └── ci.yml          # Automated ruff + pytest workflow
├── data/
│   ├── README.md           # Instructions for downloading public .swc files
│   ├── download_data.py    # Script to fetch sample .swc + metadata CSV
│   └── sample_swc/         # Small sample/synthetic .swc fixtures for tests & demo
├── src/
│   └── neuro_morph_bench/
│       ├── __init__.py
│       ├── io_utils.py     # SWC loading, tree sanity checks, metadata join
│       ├── features.py     # Morphology feature extraction & pairwise distance matrices
│       ├── benchmark.py    # Comparative evaluation (clustering / embedding / CV + stats)
│       └── plots.py        # Publication-ready comparison figures
├── app/
│   └── streamlit_app.py    # Optional interactive SWC inspection & comparison dashboard
├── tests/
│   ├── test_io_utils.py
│   ├── test_features.py
│   └── test_benchmark.py
└── results/
    └── .gitkeep            # Generated CSV tables and PNG figures (gitignored or demo only)
```

## 4. Module Interface Contracts

### 4.1 `io_utils.py`
- `load_swc(path: str | Path) -> pd.DataFrame`
  - Required columns: `["id", "type", "x", "y", "z", "radius", "parent"]`
  - Raises `ValueError` on malformed rows, missing columns, non-finite coordinates, or negative radii.
- `validate_tree(df: pd.DataFrame) -> dict[str, int | bool]`
  - Returns `{"n_nodes": int, "n_roots": int, "n_branches": int, "n_tips": int, "is_connected": bool, "has_cycle": bool}`.
- `load_dataset(swc_dir: str | Path, metadata_csv: str | Path | None = None) -> tuple[list[tuple[str, pd.DataFrame]], pd.DataFrame | None]`
  - Returns ordered `(neuron_id, swc_df)` pairs and optional aligned metadata DataFrame indexed by `neuron_id`.

### 4.2 `features.py`
- `extract_morph_features(df: pd.DataFrame) -> dict[str, float]`
  - Returns finite scalar morphology features (minimum set):
    - `total_length`, `n_branches`, `n_tips`, `mean_radius`, `max_euclidean_dist`, `mean_tortuosity`, `bbox_volume`.
  - Pure `NumPy`/`SciPy` fallback must work even if optional libraries fail to import.
- `build_feature_matrix(neurons: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame`
  - Index: `neuron_id`; Columns: feature names; all values finite floats.
- `compute_distance_matrix(X: np.ndarray, metric: str = "euclidean", standardize: bool = True) -> np.ndarray`
  - Supported metrics: `"euclidean"`, `"cosine"`, `"cityblock"`.
  - Output shape: `(n_samples, n_samples)`, dtype `float64`, symmetric, non-negative, zero diagonal.

### 4.3 `benchmark.py`
- `run_clustering_benchmark(X: np.ndarray, y: np.ndarray | None = None, metrics: list[str] | None = None, n_repeats: int = 10, seed: int = 42) -> pd.DataFrame`
  - Compares at least 3 methods (e.g., `KMeans`, `SpectralClustering` / `AgglomerativeClustering`, `PCA + KMeans`).
  - Reports per-method: `method`, `metric`, `runtime_sec_mean`, `runtime_sec_std`, `silhouette_mean`, `silhouette_std`, and (when `y` is given) `ari_mean`, `ari_std`.
- `run_classification_benchmark(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42) -> pd.DataFrame`
  - Uses stratified K-fold CV; reports `balanced_accuracy_mean`, `balanced_accuracy_std`, `macro_f1_mean`, `macro_f1_std`, `runtime_sec_mean`.
- `paired_significance_test(scores_a: np.ndarray, scores_b: np.ndarray) -> dict[str, float]`
  - Runs Wilcoxon signed-rank test (`scipy.stats.wilcoxon`) when sample size and variance allow; returns `{"statistic": float, "p_value": float}`.

## 5. Mathematical & Testing Acceptance Criteria
1. **Metric axioms**: Every distance matrix from `compute_distance_matrix` must satisfy non-negativity, symmetry (`np.allclose(D, D.T)`), and zero diagonal (`np.allclose(np.diag(D), 0.0)`).
2. **Invariance / stability**: Translation of `(x, y, z)` coordinates must not change `total_length`, `n_branches`, `n_tips`, or `max_euclidean_dist`.
3. **Reproducibility**: Calling `run_clustering_benchmark` or `run_classification_benchmark` twice with the same `seed` yields identical scores (within `1e-10`).
4. **Error handling**: Malformed `.swc` inputs and invalid metric names raise `ValueError` with descriptive messages.
5. **CI green**: `ruff check .` and `pytest -q` pass offline using bundled sample/synthetic fixtures.

## 6. Deliverables & Milestones
- **Milestone 1 (Days 1–3, Antigravity)**: Repo scaffold, `pyproject.toml`, `io_utils.py`, `features.py`, and end-to-end demo on 20–50 SWC neurons.
- **Milestone 2 (Days 4–10, Parallel)**:
  - Antigravity: `benchmark.py`, `plots.py`, real dataset run, optional `app/streamlit_app.py`.
  - Codex (separate branches/PRs): `tests/`, `.github/workflows/ci.yml`, type/docstring cleanup, vectorization optimization.
- **Milestone 3 (Days 11–14, Review & Polish)**: Statistical audit, English `README.md` with reproduced result tables/figures, resume bullets.
