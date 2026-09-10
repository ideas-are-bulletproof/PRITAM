"""
==============================================================================
 pritam_4layer_ablation.py
==============================================================================
Depth ablation for PRITAM: runs the 3-channel PRITAM model with 4 PRITAMLayers
instead of the standard 2, on 6 heterophilic datasets.

PRITAM channels (unchanged from canonical model)
-------------------------------------------------
    ego        : W_ego  x
    lowpass    : W_lp   (hatA x)
    modularity : W_mod  (Ax - d(dTx)/2m)   exact, NOT FUSE approx

Architecture change: num_layers 2 → 4
--------------------------------------
    Standard PRITAM (2 layers):
        inp → PRITAMLayer → PRITAMLayer → JK([h0,h1,h2]) → cls
        JK input dim  : hidden × 3
        Receptive field: 2-hop

    This ablation (4 layers):
        inp → PRITAMLayer × 4 → JK([h0,h1,h2,h3,h4]) → cls
        JK input dim  : hidden × 5
        Receptive field: 4-hop

Everything else unchanged: gate, BN, residual connection per layer,
JK concatenation, auxiliary decorrelation loss (aux_weight=1e-3),
training settings, splits, metrics.

Datasets (6 heterophilic)
--------------------------
    Texas, Wisconsin, Cornell   (WebKB)
    Actor                       (Actor)
    Chameleon                   (WikipediaNetwork, geom-gcn preproc)
    Minesweeper                 (HeterophilousGraphDataset)
    Metric: ROC-AUC for Minesweeper; Accuracy elsewhere.

CLI flags
---------
    --datasets      subset of the 6 datasets (default: all 6)
    --device        cuda / cuda:N / cpu  (default: auto-detect)
    --num_seeds     seeds to average over  (default: 5)
    --seed_start    first seed value  (default: 0)
    --quick         smoke test: 2 splits, 40 epochs
    --aux_weight    decorrelation loss weight  (default: 1e-3)
    --out_dir       output directory  (default: results_pritam_4layer)
    --root          dataset root  (default: ./data)

Usage examples
--------------
    python pritam_4layer_ablation.py --device cuda
    python pritam_4layer_ablation.py --quick
    python pritam_4layer_ablation.py --datasets texas chameleon --quick
    python pritam_4layer_ablation.py --num_seeds 3 --device cuda
    python pritam_4layer_ablation.py --aux_weight 0.0

Results -> ./results_pritam_4layer/
    primary_metric.csv    (AUC or Acc per dataset)
    accuracy.csv
    macro_f1.csv
    runtime_seconds.csv
    param_count.csv
"""

import argparse
import os
import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# NumPy allow_pickle patch — required for HeterophilousGraphDataset .npz files
# ---------------------------------------------------------------------------
_real_np_load = np.load

def _patched_np_load(file, *args, **kwargs):
    kwargs.setdefault("allow_pickle", True)
    return _real_np_load(file, *args, **kwargs)

np.load = _patched_np_load


# ===========================================================================
#  Reproducibility
# ===========================================================================
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ===========================================================================
#  Device helper
# ===========================================================================
def resolve_device(device_str):
    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            print("WARNING: CUDA not available, falling back to CPU.")
            return torch.device("cpu")
        return torch.device(device_str)
    return torch.device(device_str)


# ===========================================================================
#  Graph container — identical to benchmark.py
# ===========================================================================
class Graph:
    def __init__(self, edge_index, num_nodes, device):
        from torch_geometric.utils import to_undirected, remove_self_loops

        edge_index, _ = remove_self_loops(edge_index)
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)

        self.N = num_nodes
        self.device = device
        self.edge_index = edge_index.to(device)

        vals = torch.ones(edge_index.size(1), device=device)
        A = torch.sparse_coo_tensor(
            self.edge_index, vals, (num_nodes, num_nodes)
        ).coalesce()
        self.A = A
        self.deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1.0)
        self.two_m = self.deg.sum().clamp(min=1e-12)

        self.A_norm    = self._sym_norm(A, self_loops=False)
        self.A_norm_sl = self._sym_norm(A, self_loops=True)
        self.A_rw_sl   = self._row_norm_sl(A)

    def _with_self_loops(self, A):
        idx, val = A.indices(), A.values()
        loop = torch.arange(self.N, device=self.device)
        idx = torch.cat([idx, torch.stack([loop, loop])], dim=1)
        val = torch.cat([val, torch.ones(self.N, device=self.device)])
        return idx, val

    def _sym_norm(self, A, self_loops):
        if self_loops:
            idx, val = self._with_self_loops(A)
        else:
            idx, val = A.indices(), A.values()
        deg  = torch.zeros(self.N, device=self.device).scatter_add_(0, idx[0], val)
        dinv = deg.clamp(min=1e-12).pow(-0.5)
        val  = val * dinv[idx[0]] * dinv[idx[1]]
        return torch.sparse_coo_tensor(idx, val, (self.N, self.N)).coalesce()

    def _row_norm_sl(self, A):
        idx, val = self._with_self_loops(A)
        deg  = torch.zeros(self.N, device=self.device).scatter_add_(0, idx[0], val)
        dinv = deg.clamp(min=1e-12).reciprocal()
        val  = val * dinv[idx[0]]
        return torch.sparse_coo_tensor(idx, val, (self.N, self.N)).coalesce()


def spmm(A, X):
    return torch.sparse.mm(A, X)


# ===========================================================================
#  PRITAMLayer — 3-channel layer, identical to benchmark.py.
#  Used here with num_layers=4 instead of the standard 2.
# ===========================================================================
class PRITAMLayer(nn.Module):
    """
    Three structural channels recombined by a node-wise softmax gate.

        ego        : W_ego  x
        lowpass    : W_lp   (hatA x)
        modularity : W_mod  (Ax - d(d^T x)/2m)   exact, NOT FUSE approx
    """

    N_CH = 3

    def __init__(self, d_in, d_out, dropout):
        super().__init__()
        self.dropout = dropout
        self.W_ego = nn.Linear(d_in, d_out, bias=False)
        self.W_lp  = nn.Linear(d_in, d_out, bias=False)
        self.W_mod = nn.Linear(d_in, d_out, bias=False)
        self.gate  = nn.Sequential(
            nn.Linear(self.N_CH * d_out, d_out),
            nn.ReLU(),
            nn.Linear(d_out, self.N_CH),
        )
        self.bn  = nn.BatchNorm1d(d_out)
        self.res = (nn.Identity() if d_in == d_out
                    else nn.Linear(d_in, d_out, bias=False))

    def forward(self, x, g):
        Ax_n   = spmm(g.A_norm, x)
        Ax_raw = spmm(g.A, x)
        dTx    = (g.deg.unsqueeze(1) * x).sum(0, keepdim=True)
        mod    = Ax_raw - g.deg.unsqueeze(1) * dTx / g.two_m

        z = [
            self.W_ego(x),
            self.W_lp(Ax_n),
            self.W_mod(mod),
        ]
        cat   = torch.cat(z, dim=-1)
        alpha = F.softmax(self.gate(cat), dim=-1)
        fused = sum(alpha[:, i:i+1] * z[i] for i in range(self.N_CH))
        fused = self.bn(fused) + self.res(x)
        return fused, alpha, self._decorr(z)

    @staticmethod
    def _decorr(z):
        zs = []
        for Z in z:
            Zc = Z - Z.mean(0, keepdim=True)
            zs.append(Zc / (Zc.norm(dim=0, keepdim=True) + 1e-8))
        pen, k = 0.0, len(zs)
        for i in range(k):
            for j in range(i + 1, k):
                pen = pen + (zs[i] * zs[j]).sum().pow(2)
        return pen / (k * (k - 1) / 2)


# ===========================================================================
#  PRITAM — 4-layer wrapper
#
#  Only change vs benchmark.py PRITAM: num_layers fixed to 4.
#  JK concatenation now joins [h0, h1, h2, h3, h4] → 5 × hidden.
#  Classifier input dim scales accordingly.
#  Everything else (forward pass, aux loss, last_alpha) unchanged.
# ===========================================================================
class PRITAM4Layer(nn.Module):
    """
    PRITAM with 4 PRITAMLayers (depth ablation).

    JK concatenation: [h0, h1, h2, h3, h4]  →  5 × hidden  →  cls
    Auxiliary decorrelation loss averaged over all 4 layers (same
    formula as 2-layer model, just summed over more layers).
    """

    NUM_LAYERS = 4

    def __init__(self, in_dim, hidden, num_classes, dropout=0.5, jk=True):
        super().__init__()
        self.dropout = dropout
        self.jk      = jk
        self.inp     = nn.Linear(in_dim, hidden)
        self.layers  = nn.ModuleList(
            [PRITAMLayer(hidden, hidden, dropout)
             for _ in range(self.NUM_LAYERS)]
        )
        # JK input: hidden × (NUM_LAYERS + 1)  — h0 through h4
        cls_in   = hidden * (self.NUM_LAYERS + 1) if jk else hidden
        self.cls = nn.Linear(cls_in, num_classes)
        self.last_aux   = torch.tensor(0.0)
        self.last_alpha = None

    def forward(self, x, g, return_attention=False):
        x = F.dropout(F.relu(self.inp(x)), self.dropout, self.training)
        hs, aux, alphas = [x], 0.0, []
        for layer in self.layers:
            x, alpha, a = layer(x, g)
            x = F.dropout(F.relu(x), self.dropout, self.training)
            hs.append(x)
            aux    = aux + a
            alphas.append(alpha)
        self.last_aux   = aux / max(1, len(self.layers))
        self.last_alpha = alphas
        h      = torch.cat(hs, dim=-1) if self.jk else x
        logits = self.cls(h)
        return (logits, alphas) if return_attention else logits


def build_model(in_dim, num_classes, cfg):
    return PRITAM4Layer(
        in_dim, cfg["hidden"], num_classes,
        dropout=cfg["dropout"],
        jk=cfg.get("jk", True),
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===========================================================================
#  Datasets — 6 selected heterophilic datasets
# ===========================================================================
BINARY_AUC = {"minesweeper"}

DATASET_ALIASES = {
    "texas":      ("WebKB",      "Texas"),
    "wisconsin":  ("WebKB",      "Wisconsin"),
    "cornell":    ("WebKB",      "Cornell"),
    "actor":      ("Actor",      None),
    "chameleon":  ("Wikipedia",  "chameleon"),
    "minesweeper":("Hetero",     "Minesweeper"),
}
ALL_DATASETS = ["texas", "wisconsin", "cornell", "actor", "chameleon", "minesweeper"]


def load_dataset(name, root="data"):
    import torch_geometric.transforms as T
    from torch_geometric.datasets import (
        WebKB, Actor, WikipediaNetwork, HeterophilousGraphDataset)

    norm      = T.NormalizeFeatures()
    kind, sub = DATASET_ALIASES[name]

    if kind == "WebKB":
        ds = WebKB(f"{root}/WebKB", sub, transform=norm)
    elif kind == "Actor":
        ds = Actor(f"{root}/Actor", transform=norm)
    elif kind == "Wikipedia":
        ds = WikipediaNetwork(f"{root}/Wiki", sub,
                              geom_gcn_preprocess=True, transform=norm)
    elif kind == "Hetero":
        ds = HeterophilousGraphDataset(f"{root}/Hetero", sub)
    else:
        raise ValueError(f"Unknown kind: {kind}")

    data = ds[0]
    return data, data.num_features, int(data.y.max().item()) + 1, (name in BINARY_AUC)


def get_split(data, i):
    def col(m):
        return m[:, i] if m.dim() == 2 else m
    return col(data.train_mask), col(data.val_mask), col(data.test_mask)


def num_splits(data):
    m = data.train_mask
    return m.size(1) if m.dim() == 2 else 1


# ===========================================================================
#  Configs — identical to benchmark.py for the same datasets.
# ===========================================================================
def get_config(name, quick=False):
    small = name in {"texas", "wisconsin", "cornell"}
    mid   = name in {"actor", "chameleon"}
    # minesweeper falls into the large tier
    if small:
        cfg = dict(hidden=64,  dropout=0.5, layers=4,
                   lr=0.01,  wd=5e-4, epochs=300, patience=100)
    elif mid:
        cfg = dict(hidden=128, dropout=0.5, layers=4,
                   lr=0.01,  wd=5e-4, epochs=300, patience=100)
    else:
        cfg = dict(hidden=256, dropout=0.2, layers=4,
                   lr=0.005, wd=0.0,  epochs=500, patience=100)
    cfg["jk"] = True
    if quick:
        cfg["epochs"], cfg["patience"] = 40, 20
    return cfg


# ===========================================================================
#  Metrics — identical to benchmark.py
# ===========================================================================
def evaluate(logits, y, mask, is_auc):
    logits = logits[mask]
    yt     = y[mask].cpu().numpy()
    if is_auc:
        prob = torch.softmax(logits, -1)[:, 1].detach().cpu().numpy()
        pred = (prob >= 0.5).astype(int)
        try:
            auc = roc_auc_score(yt, prob)
        except ValueError:
            auc = float("nan")
        return dict(primary=auc,
                    acc=accuracy_score(yt, pred),
                    f1=f1_score(yt, pred, average="macro", zero_division=0),
                    auc=auc)



    pred = logits.argmax(-1).detach().cpu().numpy()
    return dict(primary=accuracy_score(yt, pred),
                acc=accuracy_score(yt, pred),
                f1=f1_score(yt, pred, average="macro", zero_division=0),
                auc=float("nan"))


# ===========================================================================
#  Training loop — identical to benchmark.py (aux_weight applied to all runs)
# ===========================================================================
def train_one(data, g, in_dim, num_classes, is_auc, cfg, device, seed, aux_weight):
    set_seed(seed)
    model = build_model(in_dim, num_classes, cfg).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    x, y       = data.x.to(device), data.y.to(device)
    tr, va, te = (m.to(device) for m in (data._tr, data._va, data._te))

    if is_auc:
        pos     = y[tr].float().mean().clamp(1e-4, 1 - 1e-4)
        loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor([pos, 1 - pos], device=device))
    else:
        loss_fn = nn.CrossEntropyLoss()

    best_val, best_test, bad = -1.0, None, 0

    for _ in range(cfg["epochs"]):
        model.train()
        opt.zero_grad()
        out  = model(x, g)
        loss = loss_fn(out[tr], y[tr])
        if aux_weight > 0:
            loss = loss + aux_weight * model.last_aux
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(x, g)
            vm  = evaluate(out, y, va, is_auc)
            if vm["primary"] > best_val:
                best_val  = vm["primary"]
                best_test = evaluate(out, y, te, is_auc)
                bad       = 0
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break

    return best_test, count_params(model)


# ===========================================================================
#  Runner
# ===========================================================================
@contextmanager
def timer():
    t = time.time()
    yield lambda: time.time() - t


def run(datasets, device, quick, num_seeds, seed_start, aux_weight, out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    seeds = [seed_start + i for i in range(num_seeds)]

    prim_rows, acc_rows, f1_rows, rt_rows, par_rows = [], [], [], [], []
    grand_t0 = time.time()

    print("\n" + "="*72)
    print("  PRITAM 4-Layer Depth Ablation  —  Heterophilic Datasets")
    print("  Channels: ego + lowpass + modularity  (3-channel, unchanged)")
    print("  Depth:    4 PRITAMLayers  (vs standard 2)")
    print(f"  JK dim:   hidden × 5  (h0 through h4)")
    print(f"  aux_weight={aux_weight}  seeds={num_seeds}  quick={quick}")
    print("="*72)

    for dname in datasets:
        print(f"\n{'='*72}\nDATASET: {dname}\n{'='*72}")
        try:
            data, in_dim, num_classes, is_auc = load_dataset(dname, root)
        except Exception as e:
            print(f"  !! could not load {dname}: {e}")
            continue

        g      = Graph(data.edge_index, data.num_nodes, device)
        cfg    = get_config(dname, quick)
        n_sp   = min(num_splits(data), 2 if quick else 10)
        metric = "AUC" if is_auc else "Acc"

        print(f"  nodes={data.num_nodes}  feats={in_dim}  classes={num_classes}"
              f"  splits={n_sp}  seeds={num_seeds}  metric={metric}")

        sc = {"primary": [], "acc": [], "f1": []}
        n_params_seen = None

        with timer() as el:
            for seed in seeds:
                for s in range(n_sp):
                    data._tr, data._va, data._te = get_split(data, s)
                    try:
                        res, n_par = train_one(
                            data, g, in_dim, num_classes,
                            is_auc, cfg, device,
                            seed * 100 + s, aux_weight)
                    except RuntimeError as e:
                        print(f"  !! runtime error ({str(e)[:60]}) -> skip dataset")
                        sc = None
                        break
                    n_params_seen = n_par
                    for k in sc:
                        sc[k].append(res[k])
                if sc is None or not sc["primary"]:
                    break
        secs = el()

        if not sc or not sc["primary"]:
            print(f"  !! no results for {dname}")
            prim_rows.append({"dataset": dname, "pritam_4l": "err"})
            acc_rows.append( {"dataset": dname, "pritam_4l": "err"})
            f1_rows.append(  {"dataset": dname, "pritam_4l": "err"})
            rt_rows.append(  {"dataset": dname, "pritam_4l": f"{secs:.1f}"})
            par_rows.append( {"dataset": dname, "pritam_4l": "err"})
            continue

        pm  = np.mean(sc["primary"]) * 100
        ps  = np.std(sc["primary"])  * 100
        am  = np.mean(sc["acc"])     * 100
        fm  = np.mean(sc["f1"])      * 100

        print(f"  pritam_4l  {metric} {pm:5.2f}±{ps:4.2f}"
              f"  Acc {am:5.2f}  F1 {fm:5.2f}"
              f"  ({secs:6.1f}s)  params={n_params_seen:,}")

        prim_rows.append({"dataset": dname, "pritam_4l": f"{pm:.2f}±{ps:.2f}"})
        acc_rows.append( {"dataset": dname, "pritam_4l": f"{am:.2f}"})
        f1_rows.append(  {"dataset": dname, "pritam_4l": f"{fm:.2f}"})
        rt_rows.append(  {"dataset": dname, "pritam_4l": f"{secs:.1f}"})
        par_rows.append( {"dataset": dname, "pritam_4l": f"{n_params_seen:,}"
                          if n_params_seen else "?"})

    _report(prim_rows, acc_rows, f1_rows, rt_rows, par_rows,
            time.time() - grand_t0, out_dir)


# ===========================================================================
#  Reporting
# ===========================================================================
def _mean_pm(cell):
    try:
        return float(str(cell).split("±")[0])
    except (ValueError, AttributeError):
        return np.nan


def _report(prim_rows, acc_rows, f1_rows, rt_rows, par_rows, total, out_dir):

    def save(rows, fname, title, add_avg=False):
        if not rows:
            return None
        df = pd.DataFrame(rows).set_index("dataset")
        if add_avg:
            means = {c: np.nanmean([_mean_pm(v) for v in df[c]])
                     for c in df.columns}
            df.loc["AVERAGE"] = {c: f"{means[c]:.2f}" for c in df.columns}
        df.to_csv(f"{out_dir}/{fname}")
        print(f"\n{title}\n{df.to_string()}")
        return df

    print(f"\n\n{'#'*72}")
    print(f"  PRITAM 4-LAYER ABLATION RESULTS  "
          f"(total wall-clock {total/60:.1f} min)")
    print(f"{'#'*72}")

    save(prim_rows, "primary_metric.csv",
         "PRIMARY  (AUC: minesweeper; else Accuracy)  [mean±std %]",
         add_avg=True)
    save(acc_rows, "accuracy.csv",        "ACCURACY [%]")
    save(f1_rows,  "macro_f1.csv",        "MACRO-F1 [%]")
    save(rt_rows,  "runtime_seconds.csv", "RUNTIME [s]")
    save(par_rows, "param_count.csv",     "PARAMETER COUNT")

    print(f"\nAll CSVs → ./{out_dir}/")
    print("  Compare primary_metric.csv against the standard 2-layer PRITAM")
    print("  results from benchmark.py to quantify the depth effect.")


# ===========================================================================
#  Entry point
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="PRITAM 4-layer depth ablation on heterophilic datasets",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "--datasets", nargs="+", default=ALL_DATASETS,
        choices=ALL_DATASETS, metavar="DATASET",
        help=f"Datasets to run (default: all 6).\nChoices: {ALL_DATASETS}",
    )
    ap.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda / cuda:N / cpu  (default: auto-detect)",
    )
    ap.add_argument(
        "--num_seeds", type=int, default=5,
        help="Seeds to average over (default: 5)",
    )
    ap.add_argument(
        "--seed_start", type=int, default=0,
        help="First seed value (default: 0)",
    )
    ap.add_argument(
        "--quick", action="store_true",
        help="Smoke test: 2 splits, 40 epochs",
    )
    ap.add_argument(
        "--aux_weight", type=float, default=1e-3,
        help="Decorrelation loss weight (default: 1e-3). Set 0.0 to disable.",
    )
    ap.add_argument(
        "--out_dir", default="results_pritam_4layer",
        help="Output directory (default: results_pritam_4layer)",
    )
    ap.add_argument(
        "--root", default="data",
        help="Dataset root directory (default: ./data)",
    )

    args = ap.parse_args()

    datasets = [d.lower() for d in args.datasets]
    bad = [d for d in datasets if d not in ALL_DATASETS]
    if bad:
        raise SystemExit(f"Unknown datasets: {bad}\nChoices: {ALL_DATASETS}")

    device = resolve_device(args.device)

    print(f"device      = {device}")
    print(f"datasets    = {datasets}")
    print(f"num_layers  = {PRITAM4Layer.NUM_LAYERS}  (depth ablation)")
    print(f"seeds       = {args.num_seeds}  (start={args.seed_start})")
    print(f"aux_weight  = {args.aux_weight}")
    print(f"quick       = {args.quick}")
    print(f"out_dir     = {args.out_dir}")
    print(f"data_root   = {args.root}")
    if str(device).startswith("cuda"):
        print(f"GPU         = {torch.cuda.get_device_name(device)}")

    run(
        datasets   = datasets,
        device     = device,
        quick      = args.quick,
        num_seeds  = args.num_seeds,
        seed_start = args.seed_start,
        aux_weight = args.aux_weight,
        out_dir    = args.out_dir,
        root       = args.root,
    )


if __name__ == "__main__":
    main()
