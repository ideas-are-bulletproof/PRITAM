\# PRITAM



\*\*Official implementation of PRITAM: a 3-channel graph-based model for heterophilic node classification.\*\*



\---



\## Overview



PRITAM is a graph neural network architecture designed to combine complementary structural views of a graph through three channels:



1\. \*\*Ego / self channel\*\*

2\. \*\*Low-pass channel\*\*

3\. \*\*Modularity channel\*\*



The three representations are dynamically recombined using a \*\*node-wise softmax gating mechanism\*\*. PRITAM further incorporates batch normalization, residual connections, Jumping Knowledge (JK) concatenation, and a channel decorrelation objective.



The current implementation is the canonical \*\*3-channel PRITAM\*\* model.



\### PRITAM Pipeline



<p align="center">

&#x20; <img src="Main/results/figs/pipeline.png" alt="PRITAM Pipeline" width="100%">

</p>



\---



\# Method



Given node features \\(X\\) and graph structure \\(G\\), PRITAM first projects the input features into a hidden representation.



For each PRITAM layer, three structural channels are constructed.



\### 1. Ego Channel



The ego channel applies a learnable transformation directly to the current node representation:



\\\[

Z\_{\\mathrm{ego}} = W\_{\\mathrm{ego}}X

\\]



\### 2. Low-Pass Channel



The low-pass channel propagates information through the symmetrically normalized adjacency matrix:



\\\[

Z\_{\\mathrm{lp}} = W\_{\\mathrm{lp}}(\\hat{A}X)

\\]



where \\(\\hat{A}\\) is the symmetrically normalized adjacency matrix without self-loops.



\### 3. Modularity Channel



PRITAM uses an exact modularity-based graph signal:



\\\[

MX = AX - \\frac{d(d^T X)}{2m}

\\]



and applies a learnable transformation:



\\\[

Z\_{\\mathrm{mod}} = W\_{\\mathrm{mod}}

\\left(

AX - \\frac{d(d^T X)}{2m}

\\right)

\\]



The implementation uses the exact modularity formulation rather than the FUSE approximation.



\---



\## Node-wise Channel Gating



The three channel representations are concatenated:



\\\[

Z = \[Z\_{\\mathrm{ego}} \\, || \\, Z\_{\\mathrm{lp}} \\, || \\, Z\_{\\mathrm{mod}}]

\\]



A learnable gating network produces three logits for every node.



The logits are converted into channel weights using a softmax:



\\\[

\\alpha = \\operatorname{softmax}(g(Z))

\\]



The final representation is obtained by a weighted combination:



\\\[

Z\_{\\mathrm{fused}}

=

\\alpha\_{\\mathrm{ego}}Z\_{\\mathrm{ego}}

\+

\\alpha\_{\\mathrm{lp}}Z\_{\\mathrm{lp}}

\+

\\alpha\_{\\mathrm{mod}}Z\_{\\mathrm{mod}}

\\]



This allows different nodes to adaptively emphasize different structural channels.



\---



\# Channel Decorrelation



PRITAM includes an auxiliary decorrelation objective to encourage the three structural channels to capture complementary information.



Each channel representation is centered and normalized before pairwise correlations are computed.



For the three channels, the decorrelation penalty considers all pairwise channel combinations:



\\\[

\\mathcal{L}\_{\\mathrm{decorr}}

=

\\frac{1}{3}

\\sum\_{i<j}

\\left(

Z\_i^T Z\_j

\\right)^2

\\]



The auxiliary loss is incorporated into the training objective.



\---



\# Residual Connection and Normalization



After channel fusion, PRITAM applies batch normalization followed by a residual connection:



\\\[

H' =

\\operatorname{BN}(Z\_{\\mathrm{fused}})

\+

\\operatorname{Residual}(X)

\\]



The residual mapping is an identity when the input and output dimensions match and a linear projection otherwise.



\---



\# Multi-Layer Architecture



The PRITAM model begins with an input projection:



\\\[

H\_0 = \\operatorname{Dropout}

\\left(

\\operatorname{ReLU}(XW\_{\\mathrm{in}})

\\right)

\\]



The representation is then passed through multiple PRITAM layers.



By default, the implementation supports multiple layers and uses \*\*Jumping Knowledge (JK) concatenation\*\*:



\\\[

H =

\[H\_0 || H\_1 || \\cdots || H\_L]

\\]



when JK is enabled.



The resulting representation is passed to a linear classifier to produce the final node-classification logits.



\---



\# PRITAM Model Evolution



The current PRITAM architecture is the result of progressively removing channels that were found unnecessary.



```text

PRITAMv1

5 channels:

ego + low-pass + high-pass + modularity + two-hop



&#x20;       ↓ remove high-pass



PRITAMv2

4 channels:

ego + low-pass + modularity + two-hop



&#x20;       ↓ remove two-hop



PRITAM

3 channels:

ego + low-pass + modularity

```



The current 3-channel implementation therefore avoids explicitly computing the high-pass and two-hop signals.



This reduces the computational components of the architecture while retaining the core three-channel representation.



\---



\# Repository Structure



```text

PRITAM/

│

├── README.md

├── .gitignore

│

├── Main/

│   ├── pritam.py

│   ├── benchmark.py

│   ├── benchmark\_PRITAM.ipynb

│   │

│   └── results/

│       ├── accuracy.csv

│       ├── macro\_f1.csv

│       ├── overall\_summary.csv

│       ├── primary\_metric.csv

│       ├── runtime\_seconds.csv

│       ├── make\_figures.py

│       │

│       └── figs/

│           ├── pipeline.png

│           ├── fig\_perf\_profile.pdf

│           ├── fig\_regret\_heatmap.pdf

│           ├── fig\_regret\_pareto.pdf

│           └── fig\_runtime.pdf

│

└── ablations/

&#x20;   │

&#x20;   ├── channel\_exclusion/

&#x20;   │   ├── pritamv3\_heterophilic\_ablation.py

&#x20;   │   ├── pritamv3\_heterophilic\_ablation\_kaggle.ipynb

&#x20;   │   └── results\_pritamv3\_heterophilic\_channel\_ablation/

&#x20;   │

&#x20;   ├── deeper\_layers/

&#x20;   │   ├── pritam\_4layer\_ablation.py

&#x20;   │   └── results\_pritam\_4layer/

&#x20;   │

&#x20;   ├── homophilic/

&#x20;   │   ├── pritamv3\_homophilic\_ablation.py

&#x20;   │   └── results\_pritamv3\_homophilic\_channel\_ablation/

&#x20;   │

&#x20;   ├── modularity\_vs\_hp/

&#x20;   │   ├── ablation4\_modularity\_vs\_highpass.py

&#x20;   │   └── results\_abl4\_mod\_vs\_hp/

&#x20;   │

&#x20;   └── single\_channels/

&#x20;       ├── pritamv3\_single\_channel\_heterophilic\_ablation.py

&#x20;       └── results\_pritamv3\_single\_ch/

```



\---



\# Main Implementation



The standalone PRITAM implementation is located at:



```text

Main/pritam.py

```



The implementation provides:



\- 3-channel PRITAM layers

\- Ego channel

\- Low-pass channel

\- Exact modularity channel

\- Node-wise softmax gating

\- Batch normalization

\- Residual connections

\- Jumping Knowledge concatenation

\- Channel decorrelation objective



\---



\# Benchmark



The main benchmark is implemented in:



```text

Main/benchmark.py

```



The benchmark evaluates PRITAM against faithful implementations of:



\- \*\*PRITAM\*\*

\- \*\*GraphSAGE (SAGE)\*\*

\- \*\*GloGNN++\*\*

\- \*\*LINKX\*\*

\- \*\*ACM-GCN\*\*

\- \*\*H2GCN\*\*

\- \*\*GPR-GNN\*\*



The benchmark uses the corresponding implementations contained in `benchmark.py`.



\---



\# Datasets



The benchmark evaluates models on 10 heterophilic node-classification datasets.



\### WebKB



\- Texas

\- Wisconsin

\- Cornell



\### Actor



\- Actor



\### WikipediaNetwork



\- Chameleon

\- Squirrel



using the geometric GCN preprocessing.



\### HeterophilousGraphDataset



\- Roman-Empire

\- Amazon-Ratings

\- Minesweeper

\- Questions



Tolokers is excluded from the canonical benchmark.



\---



\# Evaluation Metrics



The primary metric depends on the dataset.



For:



\- Minesweeper

\- Questions



the primary metric is \*\*ROC-AUC\*\*.



For the remaining datasets, the primary metric is \*\*Accuracy\*\*.



The benchmark additionally reports:



\- Accuracy

\- Macro-F1

\- Runtime



For each model and dataset, the benchmark aggregates results across seeds and dataset splits.



\---



\# Reproducibility



The benchmark is designed to provide reproducible comparisons across models and datasets.



Random seeds are explicitly controlled for NumPy and PyTorch.



The default benchmark uses:



\- 5 random seeds

\- up to 10 dataset splits

\- GPU when CUDA is available

\- dataset-specific training configurations



\---



\# Installation



The implementation requires a Python environment with the following major dependencies:



\- Python

\- PyTorch

\- PyTorch Geometric

\- NumPy

\- pandas

\- scikit-learn



Create and activate an appropriate environment, then install the required packages.



> A finalized `requirements.txt` will be provided in a future update.



\---



\# Running the Benchmark



Navigate to the `Main` directory:



```bash

cd Main

```



\## Full benchmark



Run all datasets and all models using the default settings:



```bash

python benchmark.py

```



\## Quick smoke test



For a reduced test run:



```bash

python benchmark.py --quick

```



The quick configuration uses fewer splits and fewer training epochs and is intended for checking that the benchmark pipeline runs correctly.



\## Selected datasets and models



For example:



```bash

python benchmark.py --datasets roman-empire squirrel --models pritam sage

```



\## Specify the number of seeds



```bash

python benchmark.py --num\_seeds 3

```



\## Run on CUDA



```bash

python benchmark.py --num\_seeds 3 --device cuda

```



\## GloGNN++ FP32 mode



For faster GloGNN++ execution on GPU:



```bash

python benchmark.py --glognn\_fp32

```



\## Custom dataset root



By default, datasets are stored under:



```text

./data

```



A different dataset root can be specified with:



```bash

python benchmark.py --root /path/to/data

```



\---



\# Benchmark Configuration



The benchmark uses dataset-dependent configurations.



For the smaller WebKB datasets:



```text

hidden = 64

dropout = 0.5

layers = 2

learning rate = 0.01

weight decay = 5e-4

epochs = 300

patience = 100

```



For Actor, Chameleon, and Squirrel:



```text

hidden = 128

dropout = 0.5

layers = 2

learning rate = 0.01

weight decay = 5e-4

epochs = 300

patience = 100

```



For the larger heterophilous datasets:



```text

hidden = 256

dropout = 0.2

layers = 2

learning rate = 0.005

weight decay = 0.0

epochs = 500

patience = 100

```



Jumping Knowledge is enabled in the benchmark configuration.



PRITAM additionally uses an auxiliary decorrelation loss weight of:



```text

1e-3

```



\---



\# Benchmark Outputs



Benchmark results are automatically written to:



```text

Main/results/

```



when the benchmark is executed from the `Main` directory.



The generated files include:



```text

primary\_metric.csv

accuracy.csv

macro\_f1.csv

runtime\_seconds.csv

overall\_summary.csv

```



\### primary\_metric.csv



Contains the primary evaluation metric:



\- ROC-AUC for Minesweeper and Questions

\- Accuracy for the other datasets



Results are reported as mean ± standard deviation across the evaluated runs.



\### accuracy.csv



Contains classification accuracy.



\### macro\_f1.csv



Contains Macro-F1 scores.



\### runtime\_seconds.csv



Contains wall-clock runtime for each dataset/model benchmark.



\### overall\_summary.csv



Contains aggregate statistics including:



\- Average primary metric

\- Mean rank



\---



\# Results Visualization



The repository includes benchmark visualizations in:



```text

Main/results/figs/

```



Current figures include:



```text

fig\_perf\_profile.pdf

fig\_regret\_heatmap.pdf

fig\_regret\_pareto.pdf

fig\_runtime.pdf

```



The script used to generate the figures is:



```text

Main/results/make\_figures.py

```



The PRITAM pipeline figure is also provided in:



```text

Main/results/figs/pipeline.png

```



\---



\# Ablation Studies



The `ablations/` directory contains experiments used to analyze the design choices of PRITAM.



\---



\## 1. Channel Exclusion



Location:



```text

ablations/channel\_exclusion/

```



Implementation:



```text

pritamv3\_heterophilic\_ablation.py

```



A Kaggle notebook version is also provided:



```text

pritamv3\_heterophilic\_ablation\_kaggle.ipynb

```



Results are stored in:



```text

results\_pritamv3\_heterophilic\_channel\_ablation/

```



The directory contains metrics including:



\- Accuracy

\- Macro-F1

\- Primary metric

\- Runtime

\- Parameter count

\- Channel importance

\- Delta relative to the full model



\---



\## 2. Deeper Layers



Location:



```text

ablations/deeper\_layers/

```



Implementation:



```text

pritam\_4layer\_ablation.py

```



Results:



```text

results\_pritam\_4layer/

```



This experiment investigates the effect of increasing the number of PRITAM layers.



\---



\## 3. Homophilic Setting



Location:



```text

ablations/homophilic/

```



Implementation:



```text

pritamv3\_homophilic\_ablation.py

```



Results:



```text

results\_pritamv3\_homophilic\_channel\_ablation/

```



This experiment evaluates the PRITAM architecture under a homophilic graph setting.



\---



\## 4. Modularity vs. High-Pass



Location:



```text

ablations/modularity\_vs\_hp/

```



Implementation:



```text

ablation4\_modularity\_vs\_highpass.py

```



Results:



```text

results\_abl4\_mod\_vs\_hp/

```



This experiment studies the relationship between the modularity-based component and the high-pass component.



\---



\## 5. Single-Channel Experiments



Location:



```text

ablations/single\_channels/

```



Implementation:



```text

pritamv3\_single\_channel\_heterophilic\_ablation.py

```



Results:



```text

results\_pritamv3\_single\_ch/

```



These experiments evaluate the individual structural channels separately.



\---



\# Data



The datasets used by the benchmark are loaded through PyTorch Geometric dataset interfaces.



The benchmark maps the dataset names to the following PyTorch Geometric dataset classes:



```text

WebKB

Actor

WikipediaNetwork

HeterophilousGraphDataset

```



The default dataset root is:



```text

./data

```



Dataset files are not included in this repository.



They are downloaded/processed by the corresponding PyTorch Geometric dataset interfaces when required.



\---



\# Memory and GPU Considerations



Some of the heterophilic datasets are substantially larger than the WebKB datasets.



The benchmark therefore includes an OOM fallback mechanism.



If a CUDA out-of-memory error occurs during a model run, the benchmark attempts to retry the experiment on CPU.



The H2GCN implementation also uses an exact two-hop computation for graphs up to the configured node threshold and an approximation for larger graphs.



\---



\# Citation



If you use PRITAM in your research, please cite the corresponding paper:



```bibtex

@article{TODO,

&#x20; title={TODO},

&#x20; author={TODO},

&#x20; journal={TODO},

&#x20; year={TODO}

}

```



> The final citation will be added once the paper publication details are finalized.



\---



\# License



> License information will be added before the public release.



\---



\# Contact



For questions, issues, or discussions regarding the implementation, please open an issue in this repository.

