# neuro-morph-bench

A reproducible, unit-tested Python benchmark evaluating clustering, dimensionality reduction, classification, and optimization methods on 3D neuron morphology reconstructions (`.swc` format).

Built with pure `NumPy`/`SciPy` morphology feature extraction, leakage-free stratified cross-validation, paired non-parametric significance testing, and automated GitHub Actions CI.

## Key Features
- **SWC I/O & Tree Validation (`io_utils.py`)**: Strict 7-column `.swc` parsing, non-finite coordinate and negative-radius validation, cycle detection (3-color DFS), and connected-component checks (Union-Find).
- **Morphology Feature Extraction (`features.py`)**: Translation-invariant scalar features (`total_length`, `n_branches`, `n_tips`, `mean_radius`, `max_euclidean_dist`, `mean_tortuosity`, `bbox_volume`, etc.) and metric-axiom-verified pairwise distance matrices (`euclidean`, `cosine`, `cityblock`).
- **Benchmarking Suite (`benchmark.py`)**:
  - Multi-repeat clustering evaluation (`KMeans`, `PCA+KMeans`, `AgglomerativeClustering`, `SpectralClustering`) reporting `runtime`, `Silhouette`, and `ARI` (mean ± std).
  - Leakage-free stratified K-fold classification (`StandardScaler` inside pipeline) comparing `KNN`, `RBF_SVM`, `RandomForest`, and `LogisticRegression` on `Balanced Accuracy` and `Macro-F1`.
  - Paired two-sided Wilcoxon signed-rank significance testing (`scipy.stats.wilcoxon`).
- **Publication-Ready Plots (`plots.py`)**: Automated export of feature/distance heatmaps, method comparison error bars, and sample-size runtime scaling curves (200 DPI).

## Repository Structure
```text
neuro-morph-bench/
├── SPEC.md                 # Interface contracts and acceptance criteria
├── AGENTS.md               # Multi-agent collaboration rules
├── pyproject.toml          # Dependencies, pytest, and ruff config
├── .github/workflows/
│   └── ci.yml              # GitHub Actions CI (Python 3.10 & 3.12)
├── data/
│   ├── download_data.py    # Allen Cell Types SWC downloader (REST / AllenSDK)
│   └── sample_swc/         # 8 bundled synthetic branched SWC fixtures (offline CI)
├── src/neuro_morph_bench/
│   ├── io_utils.py
│   ├── features.py
│   ├── benchmark.py
│   └── plots.py
├── tests/
│   ├── test_io_utils.py
│   └── test_features.py
└── results/                # Benchmark CSV tables and PNG figures
```

## Quick Start

### 1. Install
```bash
git clone https://github.com/djiajz/neuro-morph-bench.git
cd neuro-morph-bench
python -m pip install -e ".[dev]"
```

### 2. Run Tests & Lint
```bash
ruff check .
pytest -q
```

### 3. Download Public Allen Cell Types Data & Run Benchmark
```bash
python data/download_data.py --output-dir data/allen_swc --limit 50 --species "Mus musculus" --overwrite

python -m neuro_morph_bench.benchmark \
  --swc-dir data/allen_swc \
  --metadata-csv data/allen_swc/metadata.csv \
  --label-col structure_layer \
  --output-dir results \
  --n-repeats 10 \
  --n-splits 5 \
  --seed 42 \
  --prefix allen \
  --title-prefix "Allen Cell Types"
```

## Reproducible Results — Allen Cell Types (n = 50 Mouse Cortical Neurons)
Validated SWC reconstructions grouped by `structure_layer` (`L5: 19`, `L4: 19`, `L2/3: 7`, `L6a: 5`).

### Clustering Benchmark (10 repeats, seed = 42)
| Method | Metric | Silhouette (mean ± std) | ARI (mean ± std) | Runtime (ms) |
| :--- | :--- | ---: | ---: | ---: |
| `SpectralClustering` | `cosine` | **0.4535 ± 0.0046** | 0.0901 ± 0.0062 | 17.02 |
| `KMeans` | `cosine` | 0.4506 ± 0.0100 | 0.0740 ± 0.0165 | 14.79 |
| `PCA+KMeans` | `cosine` | 0.4408 ± 0.0093 | 0.0654 ± 0.0022 | 15.04 |
| `AgglomerativeClustering` | `cosine` | 0.4136 ± 0.0000 | **0.1507 ± 0.0000** | **0.43** |
| `AgglomerativeClustering` | `euclidean` | 0.3676 ± 0.0000 | 0.1160 ± 0.0000 | 0.45 |
| `AgglomerativeClustering` | `cityblock` | 0.3298 ± 0.0000 | 0.0594 ± 0.0000 | 0.40 |

### Classification Benchmark (4 Cortical Layers, 5-fold Stratified CV, seed = 42)
Random-chance baseline for 4-class balanced accuracy is `0.2500`.

| Method | Balanced Accuracy (mean ± std) | Macro-F1 (mean ± std) | Runtime (ms) |
| :--- | ---: | ---: | ---: |
| `KNN` | **0.4083 ± 0.0705** | **0.3394 ± 0.0499** | 2.17 |
| `RBF_SVM` | 0.3458 ± 0.0775 | 0.2939 ± 0.0577 | **1.84** |
| `RandomForest` | 0.2917 ± 0.1094 | 0.2567 ± 0.0836 | 98.35 |
| `LogisticRegression` | 0.2917 ± 0.0685 | 0.2541 ± 0.0626 | 7.11 |

### Generated Figures




## Key Observations & Limitations
- **Cosine distance captures morphology ratios better than raw L2/L1 scale**: Across clustering algorithms, `cosine` consistently achieved higher Silhouette scores (`0.4136–0.4535`) and higher best ARI (`0.1507` with `AgglomerativeClustering` at `0.43 ms` runtime).
- **Statistical power of 5-fold Wilcoxon test**: With only 5 paired folds, the theoretical minimum two-sided Wilcoxon signed-rank p-value is $2 / 2^5 = 0.0625$, so `p < 0.05` cannot be attained under a single 5-fold split (observed `p`: `0.125–1.000`). Future iterations will adopt repeated stratified K-fold CV and larger cohorts (`n >= 100`).
- **Scalar features vs. full topological structure**: Current features summarize global geometry and branching counts; incorporating persistence-based topological descriptors or pairwise tree-matching metrics (e.g., NBLAST) is a natural next extension.
- **Data hygiene**: Large raw `.swc` downloads (`data/allen_swc/`) are excluded from Git tracking; only compact synthetic fixtures in `data/sample_swc/` are bundled for offline CI.

## License
MIT
