# PRITAM

**Official implementation of PRITAM: a 3-channel graph-based model for heterophilic node classification.**

---

## Overview

PRITAM is a graph neural network architecture designed to combine complementary structural views of a graph through three channels:

1. **Ego / self channel**
2. **Low-pass channel**
3. **Modularity channel**

The three representations are dynamically recombined using a **node-wise softmax gating mechanism**. PRITAM further incorporates batch normalization, residual connections, Jumping Knowledge (JK) concatenation, and a channel decorrelation objective.

The current implementation is the canonical **3-channel PRITAM** model.

### PRITAM Pipeline

<p align="center">
  <img src="Main/results/figs/pipeline.png" alt="PRITAM Pipeline" width="100%">
</p>

---

## Method

Given node features $X$ and graph structure $G$, PRITAM first projects the input features into a hidden representation.

For each PRITAM layer, three structural channels are constructed.

### 1. Ego Channel

The ego channel applies a learnable transformation directly to the current node representation:

$$Z_{\mathrm{ego}} = W_{\mathrm{ego}}X$$

### 2. Low-Pass Channel

The low-pass channel propagates information through the symmetrically normalized adjacency matrix:

$$Z_{\mathrm{lp}} = W_{\mathrm{lp}}(\hat{A}X)$$

where $\hat{A}$ is the symmetrically normalized adjacency matrix without self-loops.

### 3. Modularity Channel

PRITAM uses an exact modularity-based graph signal:

$$MX = AX - \frac{d(d^T X)}{2m}$$

and applies a learnable transformation:

$$Z_{\mathrm{mod}} = W_{\mathrm{mod}} \left( AX - \frac{d(d^T X)}{2m} \right)$$

The implementation uses the exact modularity formulation rather than the FUSE approximation.

---

## Node-wise Channel Gating

The three channel representations are concatenated:

$$Z = [Z_{\mathrm{ego}} \, \vert{}\vert{} \, Z_{\mathrm{lp}} \, \vert{}\vert{} \, Z_{\mathrm{mod}}]$$

A learnable gating network produces three logits for every node. The logits are converted into channel weights using a softmax:

$$\alpha = \operatorname{softmax}(g(Z))$$

The final representation is obtained by a weighted combination:

$$Z_{\mathrm{fused}} = \alpha_{\mathrm{ego}}Z_{\mathrm{ego}} + \alpha_{\mathrm{lp}}Z_{\mathrm{lp}} + \alpha_{\mathrm{mod}}Z_{\mathrm{mod}}$$

This allows different nodes to adaptively emphasize different structural channels.

---

## Channel Decorrelation

PRITAM includes an auxiliary decorrelation objective to encourage the three structural channels to capture complementary information.

Each channel representation is centered and normalized before pairwise correlations are computed. For the three channels, the decorrelation penalty considers all pairwise channel combinations:

$$\mathcal{L}_{\mathrm{decorr}} = \frac{1}{3} \sum_{i<j} \left( Z_i^T Z_j \right)^2$$

The auxiliary loss is incorporated into the training objective.

---

## Residual Connection and Normalization

After channel fusion, PRITAM applies batch normalization followed by a residual connection:

$$H' = \operatorname{BN}(Z_{\mathrm{fused}}) + \operatorname{Residual}(X)$$

The residual mapping is an identity when the input and output dimensions match and a linear projection otherwise.

---

## Multi-Layer Architecture

The PRITAM model begins with an input projection:

$$H_0 = \operatorname{Dropout} \left( \operatorname{ReLU}(XW_{\mathrm{in}}) \right)$$

The representation is then passed through multiple PRITAM layers. By default, the implementation supports multiple layers and uses **Jumping Knowledge (JK) concatenation**:

$$H = [H_0 \vert{}\vert{} H_1 \vert{}\vert{} \cdots \vert{}\vert{} H_L]$$

when JK is enabled. The resulting representation is passed to a linear classifier to produce the final node-classification logits.

---

## PRITAM Model Evolution

The current PRITAM architecture is the result of progressively removing channels that were found unnecessary.

```text
PRITAMv1
5 channels:
ego + low-pass + high-pass + modularity + two-hop

        ↓ remove high-pass

PRITAMv2
4 channels:
ego + low-pass + modularity + two-hop

        ↓ remove two-hop

PRITAM
3 channels:
ego + low-pass + modularity
```

The current 3-channel implementation therefore avoids explicitly computing the high-pass and two-hop signals. This reduces the computational components of the architecture while retaining the core three-channel representation.

---

## Repository Structure

```plaintext
PRITAM/
│
├── README.md
├── .gitignore
│
├── Main/
│   ├── pritam.py
│   ├── benchmark.py
│   ├── benchmark_PRITAM.ipynb
│   │
│   └── results/
│       ├── accuracy.csv
│       ├── macro_f1.csv
│       ├── overall_summary.csv
│       ├── primary_metric.csv
│       ├── runtime_seconds.csv
│       ├── make_figures.py
│       │
│       └── figs/
│           ├── pipeline.png
│           ├── fig_perf_profile.pdf
│           ├── fig_regret_heatmap.pdf
│           ├── fig_regret_pareto.pdf
│           └── fig_runtime.pdf
│
└── ablations/
    │
    ├── channel_exclusion/
    │   ├── pritamv3_heterophilic_ablation.py
    │   ├── pritamv3_heterophilic_ablation_kaggle.ipynb
    │   └── results_pritamv3_heterophilic_channel_ablation/
    │
    ├── deeper_layers/
    │   ├── pritam_4layer_ablation.py
    │   └── results_pritam_4layer/
    │
    ├── homophilic/
    │   ├── pritamv3_homophilic_ablation.py
    │   └── results_pritamv3_homophilic_channel_ablation/
    │
    ├── modularity_vs_hp/
    │   ├── ablation4_modularity_vs_highpass.py
    │   └── results_abl4_mod_vs_hp/
    │
    └── single_channels/
        ├── pritamv3_single_channel_heterophilic_ablation.py
        └── results_pritamv3_single_ch/
```

---

## Main Implementation

The standalone PRITAM implementation is located at:

```plaintext
Main/pritam.py
```

The implementation provides:

- 3-channel PRITAM layers
  - Ego channel
  - Low-pass channel
  - Exact modularity channel
- Node-wise softmax gating
- Batch normalization
- Residual connections
- Jumping Knowledge concatenation
- Channel decorrelation objective

---

## Benchmark

The main benchmark is implemented in:

```plaintext
Main/benchmark.py
```

The benchmark evaluates PRITAM against faithful implementations of:

- PRITAM
- GraphSAGE (SAGE)
- GloGNN++
- LINKX
- ACM-GCN
- H2GCN
- GPR-GNN

The benchmark uses the corresponding implementations contained in `benchmark.py`.

---

## Datasets

The benchmark evaluates models on 10 heterophilic node-classification datasets.

**WebKB**
- Texas
- Wisconsin
- Cornell

**Actor**
- Actor

**WikipediaNetwork**
- Chameleon
- Squirrel

(using the geometric GCN preprocessing)

**HeterophilousGraphDataset**
- Roman-Empire
- Amazon-Ratings
- Minesweeper
- Questions

(Tolokers is excluded from the canonical benchmark)

---

## Evaluation Metrics

The primary metric depends on the dataset.

For:
- Minesweeper
- Questions

the primary metric is **ROC-AUC**.

For the remaining datasets, the primary metric is **Accuracy**.

The benchmark additionally reports:
- Accuracy
- Macro-F1
- Runtime

For each model and dataset, the benchmark aggregates results across seeds and dataset splits.

---

## Reproducibility

The benchmark is designed to provide reproducible comparisons across models and datasets. Random seeds are explicitly controlled for NumPy and PyTorch.

The default benchmark uses:
- 5 random seeds
- up to 10 dataset splits
- GPU when CUDA is available
- dataset-specific training configurations

---

## Installation

The implementation requires a Python environment with the following major dependencies:

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- pandas
- scikit-learn

Create and activate an appropriate environment, then install the required packages.

A finalized `requirements.txt` will be provided in a future update.

---

## Running the Benchmark

Navigate to the `Main` directory:

```bash
cd Main
```

**Full benchmark** — Run all datasets and all models using the default settings:

```bash
python benchmark.py
```

**Quick smoke test** — For a reduced test run:

```bash
python benchmark.py --quick
```

The quick configuration uses fewer splits and fewer training epochs and is intended for checking that the benchmark pipeline runs correctly.

**Selected datasets and models:**

```bash
python benchmark.py --datasets roman-empire squirrel --models pritam sage
```

**Specify the number of seeds:**

```bash
python benchmark.py --num_seeds 3
```

**Run on CUDA:**

```bash
python benchmark.py --num_seeds 3 --device cuda
```

**GloGNN++ FP32 mode** — For faster GloGNN++ execution on GPU:

```bash
python benchmark.py --glognn_fp32
```

**Custom dataset root** — By default, datasets are stored under `./data`. A different dataset root can be specified with:

```bash
python benchmark.py --root /path/to/data
```

---

## Benchmark Configuration

The benchmark uses dataset-dependent configurations.

**For the smaller WebKB datasets:**

```plaintext
hidden = 64
dropout = 0.5
layers = 2
learning rate = 0.01
weight decay = 5e-4
epochs = 300
patience = 100
```

**For Actor, Chameleon, and Squirrel:**

```plaintext
hidden = 128
dropout = 0.5
layers = 2
learning rate = 0.01
weight decay = 5e-4
epochs = 300
patience = 100
```

**For the larger heterophilous datasets:**

```plaintext
hidden = 256
dropout = 0.2
layers = 2
learning rate = 0.005
weight decay = 0.0
epochs = 500
patience = 100
```

Jumping Knowledge is enabled in the benchmark configuration. PRITAM additionally uses an auxiliary decorrelation loss weight of `1e-3`.

---

## Benchmark Outputs

Benchmark results are automatically written to:

```plaintext
Main/results/
```

when the benchmark is executed from the `Main` directory. The generated files include:

```plaintext
primary_metric.csv
accuracy.csv
macro_f1.csv
runtime_seconds.csv
overall_summary.csv
```

**`primary_metric.csv`** — Contains the primary evaluation metric (ROC-AUC for Minesweeper and Questions; Accuracy for the other datasets). Results are reported as mean ± standard deviation across the evaluated runs.

**`accuracy.csv`** — Contains classification accuracy.

**`macro_f1.csv`** — Contains Macro-F1 scores.

**`runtime_seconds.csv`** — Contains wall-clock runtime for each dataset/model benchmark.

**`overall_summary.csv`** — Contains aggregate statistics including average primary metric and mean rank.

---

## Results Visualization

The repository includes benchmark visualizations in:

```plaintext
Main/results/figs/
```

Current figures include:

```plaintext
fig_perf_profile.pdf
fig_regret_heatmap.pdf
fig_regret_pareto.pdf
fig_runtime.pdf
```

The script used to generate the figures is:

```plaintext
Main/results/make_figures.py
```

The PRITAM pipeline figure is also provided in:

```plaintext
Main/results/figs/pipeline.png
```

---

## Ablation Studies

The `ablations/` directory contains experiments used to analyze the design choices of PRITAM.

### 1. Channel Exclusion

**Location:** `ablations/channel_exclusion/`

Implementation: `pritamv3_heterophilic_ablation.py`

A Kaggle notebook version is also provided: `pritamv3_heterophilic_ablation_kaggle.ipynb`

Results are stored in: `results_pritamv3_heterophilic_channel_ablation/`

The directory contains metrics including Accuracy, Macro-F1, Primary metric, Runtime, Parameter count, Channel importance, and Delta relative to the full model.

### 2. Deeper Layers

**Location:** `ablations/deeper_layers/`

Implementation: `pritam_4layer_ablation.py`

Results: `results_pritam_4layer/`

This experiment investigates the effect of increasing the number of PRITAM layers.

### 3. Homophilic Setting

**Location:** `ablations/homophilic/`

Implementation: `pritamv3_homophilic_ablation.py`

Results: `results_pritamv3_homophilic_channel_ablation/`

This experiment evaluates the PRITAM architecture under a homophilic graph setting.

### 4. Modularity vs. High-Pass

**Location:** `ablations/modularity_vs_hp/`

Implementation: `ablation4_modularity_vs_highpass.py`

Results: `results_abl4_mod_vs_hp/`

This experiment studies the relationship between the modularity-based component and the high-pass component.

### 5. Single-Channel Experiments

**Location:** `ablations/single_channels/`

Implementation: `pritamv3_single_channel_heterophilic_ablation.py`

Results: `results_pritamv3_single_ch/`

These experiments evaluate the individual structural channels separately.

---

## Data

The datasets used by the benchmark are loaded through PyTorch Geometric dataset interfaces. The benchmark maps the dataset names to the following PyTorch Geometric dataset classes:

```plaintext
WebKB
Actor
WikipediaNetwork
HeterophilousGraphDataset
```

The default dataset root is `./data`. Dataset files are not included in this repository. They are downloaded/processed by the corresponding PyTorch Geometric dataset interfaces when required.

---

## Memory and GPU Considerations

Some of the heterophilic datasets are substantially larger than the WebKB datasets. The benchmark therefore includes an OOM fallback mechanism.

If a CUDA out-of-memory error occurs during a model run, the benchmark attempts to retry the experiment on CPU. The H2GCN implementation also uses an exact two-hop computation for graphs up to the configured node threshold and an approximation for larger graphs.

---

## Citation

If you use PRITAM in your research, please cite the corresponding paper:

```bibtex
@article{TODO,
  title={TODO},
  author={TODO},
  journal={TODO},
  year={TODO}
}
```

The final citation will be added once the paper publication details are finalized.

---

## License

License information will be added before the public release.

---

## Contact

For questions, issues, or discussions regarding the implementation, please open an issue in this repository.
