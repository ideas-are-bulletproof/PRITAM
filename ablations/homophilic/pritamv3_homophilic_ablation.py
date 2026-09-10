"""
==============================================================================
 pritamv3_homophilic_ablation.py
==============================================================================
Single-channel ablations of PRITAMv3 on homophilic datasets.

Channel lineage
---------------
  PRITAMv1  (5 ch): ego, lowpass, highpass, modularity, twohop
  PRITAMv2  (4 ch): ego, lowpass, modularity, twohop      [dropped: highpass]
  PRITAMv3  (3 ch): ego, lowpass, modularity              [dropped: twohop]

PRITAMv3 channels
-----------------
    ego        : W_ego  x
    lowpass    : W_lp   (hatA x)
    modularity : W_mod  (Ax - d(dTx)/2m)   exact, NOT FUSE approx

Consequences of dropping two-hop vs PRITAMv2
---------------------------------------------
    N_CH        : 4 → 3
    gate input  : 4*d_out → 3*d_out
    gate output : 4 logits → 3 logits
    theta / lam : removed (only used by two-hop signal)
    decorr pairs: C(4,2)=6 → C(3,2)=3
    Everything else (BN, residual, JK, aux loss, training) unchanged.

Ablation variants
-----------------
    pritamv3        full 3-channel model (reference)
    no_ego          drop ego        (W_ego  x)
    no_lowpass      drop lowpass    (W_lp   hatA x)
    no_modularity   drop modularity (W_mod  Ax - d(dTx)/2m)

Datasets (4 homophilic; WikiCS excluded per experimental plan)
--------
    Cora          Planetoid, 1 public split      (2,708  nodes, 7  classes)
    CiteSeer      Planetoid, 1 public split      (3,327  nodes, 6  classes)
    PubMed        Planetoid, 1 public split      (19,717 nodes, 3  classes)
    Amazon-Photo  10 stratified 60/20/20 splits  (7,650  nodes, 8  classes)

Metric: accuracy only (all datasets are multi-class; no AUC).

Split strategies (identical to benchmark_homophilic.py)
--------
    Cora / CiteSeer / PubMed : 1 standard Planetoid public split → (N, 1)
    Amazon-Photo             : 10 stratified 60/20/20 splits (random_state=0)

CLI flags
---------
    --ablations     variants to run  (default: all 4)
    --datasets      datasets to run  (default: all 4)
    --device        cuda / cuda:N / cpu  (default: auto-detect)
    --num_seeds     seeds to average over  (default: 5)
    --seed_start    first seed value  (default: 0)
    --quick         smoke test: 1 split, 40 epochs
    --aux_weight    decorrelation loss weight  (default: 1e-3)
    --out_dir       output directory  (default: results_pritamv3_homophilic_ablation)
    --root          dataset root  (default: ./data)

Usage examples
--------------
    # Full run
    python pritamv3_homophilic_ablation.py --device cuda

    # Quick smoke test
    python pritamv3_homophilic_ablation.py --quick

    # Single ablation on two datasets
    python pritamv3_homophilic_ablation.py \\
        --ablations pritamv3 no_ego \\
        --datasets cora amazon-photo

    # 3 seeds, custom output
    python pritamv3_homophilic_ablation.py --num_seeds 3 --out_dir my_v3_homo

    # Disable decorrelation loss to isolate its effect
    python pritamv3_homophilic_ablation.py --aux_weight 0.0

Results -> ./results_pritamv3_homophilic_ablation/
    primary_metric.csv            Accuracy per dataset x variant
    macro_f1.csv
    runtime_seconds.csv
    param_count.csv
    delta_vs_full.csv             Δ = pritamv3 − ablated (pp)
    channel_importance_heatmap.csv  same delta, ready for seaborn.heatmap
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
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# NumPy allow_pickle patch (harmless for Planetoid/Amazon; kept for
# consistency with the rest of the codebase)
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
#  Graph container — identical to benchmark_homophilic.py
# ===========================================================================
class Graph:
    def __init__(self, edge_index, num_nodes, device):
        from torch_geometric.utils import to_undirected, remove_self_loops

        edge_index, _ = remove_self_loops(edge_index)
        edge_index     = to_undirected(edge_index, num_nodes=num_nodes)

        self.N          = num_nodes
        self.device     = device
        self.edge_index = edge_index.to(device)

        vals = torch.ones(edge_index.size(1), device=device)
        A    = torch.sparse_coo_tensor(
            self.edge_index, vals, (num_nodes, num_nodes)).coalesce()

        self.A     = A
        self.deg   = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1.0)
        self.two_m = self.deg.sum().clamp(min=1e-12)

        self.A_norm    = self._sym_norm(A, self_loops=False)
        self.A_norm_sl = self._sym_norm(A, self_loops=True)
        self.A_rw_sl   = self._row_norm_sl(A)

    def _with_self_loops(self, A):
        idx, val = A.indices(), A.values()
        loop = torch.arange(self.N, device=self.device)
        idx  = torch.cat([idx, torch.stack([loop, loop])], dim=1)
        val  = torch.cat([val, torch.ones(self.N, device=self.device)])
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
#  PRITAMv3 ablation layer
#
#  PRITAMv3 has 3 channels (two-hop and highpass permanently absent):
#      ego        : W_ego  x
#      lowpass    : W_lp   (hatA x)
#      modularity : W_mod  (Ax - d(dTx)/2m)
#
#  The `drop` argument removes one further channel for ablation:
#      drop=None         → full PRITAMv3 (3 channels)
#      drop='ego'        → 2 channels: lowpass, modularity
#      drop='lowpass'    → 2 channels: ego, modularity
#      drop='modularity' → 2 channels: ego, lowpass
#
#  Key differences from PRITAMv2AblationLayer:
#      - V3_CHANNELS has no 'twohop'
#      - theta / lam removed entirely (only used by two-hop signal)
#      - gate input: 3*d_out (full) or 2*d_out (ablated)
#      - decorr pairs: C(3,2)=3 (full) or C(2,2)=1 (ablated)
#      - forward: no A2x computation, no lam() call
#      - BN, residual, _decorr logic unchanged
# ===========================================================================

V3_CHANNELS = ["ego", "lowpass", "modularity"]

CHANNEL_LABELS = {
    "ego":        "ego        (x)",
    "lowpass":    "lowpass    (hatA x)",
    "modularity": "modularity (Ax - d(dTx)/2m)",
}

ABLATION_DROP = {
    "pritamv3":      None,
    "no_ego":        "ego",
    "no_lowpass":    "lowpass",
    "no_modularity": "modularity",
}
ALL_ABLATIONS = list(ABLATION_DROP.keys())


class PRITAMv3AblationLayer(nn.Module):
    """
    PRITAMv3 layer with one optional channel dropped.

    drop=None         → full PRITAMv3 (3 channels)
    drop='ego'        → 2 channels: lowpass, modularity
    drop='lowpass'    → 2 channels: ego, modularity
    drop='modularity' → 2 channels: ego, lowpass

    Note: theta and lam() are absent — they existed solely for the two-hop
    signal (hatA^2 x - lam hatA x), which is permanently removed in v3.
    Gate, BN, residual, and _decorr are otherwise identical to PRITAMv2.
    """

    def __init__(self, d_in, d_out, dropout, drop=None):
        super().__init__()
        assert drop is None or drop in V3_CHANNELS, \
            f"drop must be None or one of {V3_CHANNELS}, got '{drop}'"

        self.dropout = dropout
        self.drop    = drop
        self.active  = [c for c in V3_CHANNELS if c != drop]
        self.N_CH    = len(self.active)          # 3 (full) or 2 (ablated)

        # One Linear per active channel only
        if "ego"        in self.active: self.W_ego = nn.Linear(d_in, d_out, bias=False)
        if "lowpass"    in self.active: self.W_lp  = nn.Linear(d_in, d_out, bias=False)
        if "modularity" in self.active: self.W_mod = nn.Linear(d_in, d_out, bias=False)

        # Gate scales with N_CH: input N_CH*d_out → d_out → N_CH
        self.gate = nn.Sequential(
            nn.Linear(self.N_CH * d_out, d_out),
            nn.ReLU(),
            nn.Linear(d_out, self.N_CH),
        )

        self.bn  = nn.BatchNorm1d(d_out)
        self.res = (nn.Identity() if d_in == d_out
                    else nn.Linear(d_in, d_out, bias=False))

    def forward(self, x, g):
        # Pre-compute only what active channels need
        need_Ax_n = "lowpass"    in self.active
        need_mod  = "modularity" in self.active

        Ax_n = spmm(g.A_norm, x) if need_Ax_n else None
        if need_mod:
            Ax_raw = spmm(g.A, x)
            dTx    = (g.deg.unsqueeze(1) * x).sum(0, keepdim=True)
            mod    = Ax_raw - g.deg.unsqueeze(1) * dTx / g.two_m

        # Build z in canonical order (active channels only)
        z = []
        if "ego"        in self.active: z.append(self.W_ego(x))
        if "lowpass"    in self.active: z.append(self.W_lp(Ax_n))
        if "modularity" in self.active: z.append(self.W_mod(mod))

        cat   = torch.cat(z, dim=-1)
        alpha = F.softmax(self.gate(cat), dim=-1)
        fused = sum(alpha[:, i:i+1] * z[i] for i in range(self.N_CH))
        fused = self.bn(fused) + self.res(x)
        return fused, alpha, self._decorr(z)

    @staticmethod
    def _decorr(z):
        """
        Channel decorrelation auxiliary penalty.
        Computed over C(N_CH, 2) pairs; normalised by number of pairs.
        Identical logic to PRITAMv2Layer._decorr.
        """
        zs = []
        for Z in z:
            Zc = Z - Z.mean(0, keepdim=True)
            zs.append(Zc / (Zc.norm(dim=0, keepdim=True) + 1e-8))
        pen, k = 0.0, len(zs)
        for i in range(k):
            for j in range(i + 1, k):
                pen = pen + (zs[i] * zs[j]).sum().pow(2)
        return pen / (k * (k - 1) / 2)


class PRITAMv3Ablation(nn.Module):
    """
    PRITAMv3 wrapper — identical structure to PRITAMv2Ablation except uses
    PRITAMv3AblationLayer (3-channel, two-hop and highpass absent).
    JK concatenation and classifier are unchanged.
    """

    def __init__(self, in_dim, hidden, num_classes,
                 num_layers=2, dropout=0.5, jk=True, drop=None):
        super().__init__()
        self.dropout = dropout
        self.jk      = jk
        self.inp     = nn.Linear(in_dim, hidden)
        self.layers  = nn.ModuleList([
            PRITAMv3AblationLayer(hidden, hidden, dropout, drop=drop)
            for _ in range(num_layers)
        ])
        cls_in       = hidden * (num_layers + 1) if jk else hidden
        self.cls     = nn.Linear(cls_in, num_classes)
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


def build_model(ablation_name, in_dim, num_classes, cfg):
    return PRITAMv3Ablation(
        in_dim, cfg["hidden"], num_classes,
        num_layers=cfg["layers"],
        dropout=cfg["dropout"],
        jk=cfg.get("jk", True),
        drop=ABLATION_DROP[ablation_name],
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===========================================================================
#  Datasets — 4 homophilic datasets; WikiCS excluded per experimental plan.
#  Split strategies identical to benchmark_homophilic.py.
# ===========================================================================
ALL_DATASETS = ["cora", "citeseer", "pubmed", "amazon-photo"]


def load_dataset(name, root="data"):
    """
    Returns (data, in_dim, num_classes).
    Attaches 2-D (N, S) train/val/test mask tensors for uniform multi-split
    handling.

    Cora / CiteSeer / PubMed : 1 standard Planetoid public split → (N, 1)
    Amazon-Photo             : 10 stratified 60/20/20 splits (random_state=0)
    """
    import torch_geometric.transforms as T
    from torch_geometric.datasets import Planetoid, Amazon

    norm = T.NormalizeFeatures()

    if name in ("cora", "citeseer", "pubmed"):
        sub  = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name]
        ds   = Planetoid(f"{root}/Planetoid", sub, split="public", transform=norm)
        data = ds[0]
        # Wrap 1-D masks into (N, 1) for uniform get_split / num_splits
        data.train_mask = data.train_mask.unsqueeze(1)
        data.val_mask   = data.val_mask.unsqueeze(1)
        data.test_mask  = data.test_mask.unsqueeze(1)

    elif name == "amazon-photo":
        from sklearn.model_selection import StratifiedShuffleSplit
        ds   = Amazon(f"{root}/Amazon", "Photo", transform=norm)
        data = ds[0]
        n, y = data.num_nodes, data.y.numpy()
        tr_masks, va_masks, te_masks = [], [], []
        for tr_idx, tmp_idx in StratifiedShuffleSplit(
                n_splits=10, test_size=0.4, random_state=0).split(range(n), y):
            for va_idx, te_idx in StratifiedShuffleSplit(
                    n_splits=1, test_size=0.5, random_state=0).split(
                        tmp_idx, y[tmp_idx]):
                va_idx = tmp_idx[va_idx]
                te_idx = tmp_idx[te_idx]
            tr_m = torch.zeros(n, dtype=torch.bool); tr_m[tr_idx] = True
            va_m = torch.zeros(n, dtype=torch.bool); va_m[va_idx] = True
            te_m = torch.zeros(n, dtype=torch.bool); te_m[te_idx] = True
            tr_masks.append(tr_m); va_masks.append(va_m); te_masks.append(te_m)
        data.train_mask = torch.stack(tr_masks, dim=1)   # (N, 10)
        data.val_mask   = torch.stack(va_masks, dim=1)
        data.test_mask  = torch.stack(te_masks, dim=1)

    else:
        raise ValueError(f"Unknown dataset: '{name}'. Choices: {ALL_DATASETS}")

    return data, data.num_features, int(data.y.max().item()) + 1


def get_split(data, i):
    def col(m):
        return m[:, i] if m.dim() == 2 else m
    return col(data.train_mask), col(data.val_mask), col(data.test_mask)


def num_splits(data):
    m = data.train_mask
    return m.size(1) if m.dim() == 2 else 1


# ===========================================================================
#  Configs — identical to benchmark_homophilic.py for the 4 retained datasets
# ===========================================================================
def get_config(dataset, quick=False):
    if dataset in ("cora", "citeseer"):
        cfg = dict(hidden=64,  dropout=0.5, layers=2,
                   lr=0.01,  wd=5e-4,  epochs=400, patience=100)
    elif dataset in ("pubmed", "amazon-photo"):
        cfg = dict(hidden=128, dropout=0.5, layers=2,
                   lr=0.01,  wd=5e-4,  epochs=400, patience=100)
    else:
        raise ValueError(f"No config for dataset: '{dataset}'")
    cfg["jk"] = True
    if quick:
        cfg["epochs"], cfg["patience"] = 40, 20
    return cfg


# ===========================================================================
#  Evaluation — accuracy + macro-F1 only (all datasets multi-class; no AUC)
# ===========================================================================
def evaluate(logits, y, mask):
    logits = logits[mask]
    yt     = y[mask].cpu().numpy()
    pred   = logits.argmax(-1).detach().cpu().numpy()
    return dict(
        acc=accuracy_score(yt, pred),
        f1=f1_score(yt, pred, average="macro", zero_division=0),
    )


# ===========================================================================
#  Training loop — identical to benchmark_homophilic.py
#  Early stopping on accuracy (primary metric for all homophilic datasets).
# ===========================================================================
def train_one(ablation_name, data, g, in_dim, num_classes,
              cfg, device, seed, aux_weight):
    set_seed(seed)
    model   = build_model(ablation_name, in_dim, num_classes, cfg).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.CrossEntropyLoss()

    x, y       = data.x.to(device), data.y.to(device)
    tr, va, te = (m.to(device) for m in (data._tr, data._va, data._te))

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
            vm  = evaluate(out, y, va)
            if vm["acc"] > best_val:
                best_val  = vm["acc"]
                best_test = evaluate(out, y, te)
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


def run(datasets, ablations, device, quick, num_seeds,
        seed_start, aux_weight, out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    seeds = [seed_start + i for i in range(num_seeds)]

    prim_rows, f1_rows, rt_rows, par_rows = [], [], [], []
    grand_t0 = time.time()

    print("\n" + "="*72)
    print("  PRITAMv3 Channel Ablation  —  Homophilic Datasets")
    print("  Two-hop channel permanently absent (dropped from PRITAMv2).")
    print("  Highpass channel permanently absent (dropped from PRITAMv1).")
    print("  WikiCS excluded per experimental plan.")
    print("="*72)
    print("  Variants:")
    for abl in ablations:
        drop = ABLATION_DROP[abl]
        tag  = "FULL PRITAMv3 (3 channels)" if drop is None \
               else f"drop {CHANNEL_LABELS[drop]}"
        print(f"    {abl:20s}  ({tag})")
    print(f"\n  aux_weight={aux_weight}  seeds={num_seeds}  quick={quick}")
    print("="*72)

    for dname in datasets:
        print(f"\n{'='*72}\nDATASET: {dname}\n{'='*72}")
        try:
            data, in_dim, num_classes = load_dataset(dname, root)
        except Exception as e:
            print(f"  !! could not load {dname}: {e}")
            continue

        g    = Graph(data.edge_index, data.num_nodes, device)
        cfg  = get_config(dname, quick)
        n_sp = min(num_splits(data), 1 if quick else num_splits(data))

        print(f"  nodes={data.num_nodes}  feats={in_dim}  classes={num_classes}"
              f"  splits={n_sp}  seeds={num_seeds}  metric=Acc")

        rp   = {"dataset": dname}
        rf   = {"dataset": dname}
        rr   = {"dataset": dname}
        rpar = {"dataset": dname}

        for abl in ablations:
            sc = {"acc": [], "f1": []}
            n_params_seen = None

            with timer() as el:
                for seed in seeds:
                    for s in range(n_sp):
                        data._tr, data._va, data._te = get_split(data, s)
                        try:
                            res, n_par = train_one(
                                abl, data, g, in_dim, num_classes,
                                cfg, device, seed * 100 + s, aux_weight)
                        except RuntimeError as e:
                            print(f"    {abl}: runtime error ({str(e)[:60]}) -> skip")
                            res = None
                            break
                        n_params_seen = n_par
                        sc["acc"].append(res["acc"])
                        sc["f1"].append(res["f1"])
                    if not sc["acc"]:
                        break
            secs = el()

            if not sc["acc"]:
                rp[abl] = rf[abl] = "err"
                rr[abl]   = f"{secs:.1f}"
                rpar[abl] = "err"
                continue

            am  = np.mean(sc["acc"]) * 100
            asd = np.std(sc["acc"])  * 100
            fm  = np.mean(sc["f1"])  * 100

            rp[abl]   = f"{am:.2f}±{asd:.2f}"
            rf[abl]   = f"{fm:.2f}"
            rr[abl]   = f"{secs:.1f}"
            rpar[abl] = f"{n_params_seen:,}" if n_params_seen else "?"

            drop = ABLATION_DROP[abl]
            tag  = "  ← FULL v3" if drop is None else f"  ← drop {drop}"
            print(f"    {abl:20s}  Acc {am:5.2f}±{asd:4.2f}"
                  f"  F1 {fm:5.2f}"
                  f"  ({secs:6.1f}s)  params={n_params_seen:,}{tag}")

        prim_rows.append(rp)
        f1_rows.append(rf)
        rt_rows.append(rr)
        par_rows.append(rpar)

    _report(prim_rows, f1_rows, rt_rows, par_rows,
            ablations, time.time() - grand_t0, out_dir)


# ===========================================================================
#  Reporting + delta heatmap
# ===========================================================================
def _mean_pm(cell):
    try:
        return float(str(cell).split("±")[0])
    except (ValueError, AttributeError):
        return np.nan


def _report(prim_rows, f1_rows, rt_rows, par_rows,
            ablations, total, out_dir):

    def save(rows, fname, title, add_avg=False):
        if not rows:
            return None
        df = pd.DataFrame(rows).set_index("dataset")
        df = df[[c for c in ablations if c in df.columns]]
        if add_avg:
            means = {c: np.nanmean([_mean_pm(v) for v in df[c]])
                     for c in df.columns}
            df.loc["AVERAGE"] = {c: f"{means[c]:.2f}" for c in df.columns}
        df.to_csv(f"{out_dir}/{fname}")
        print(f"\n{title}\n{df.to_string()}")
        return df

    print(f"\n\n{'#'*72}")
    print(f"  PRITAMv3 HOMOPHILIC ABLATION RESULTS  "
          f"(total wall-clock {total/60:.1f} min)")
    print(f"{'#'*72}")

    dfp = save(prim_rows, "primary_metric.csv",
               "ACCURACY [mean ± std %]  (primary metric)", add_avg=True)
    save(f1_rows,  "macro_f1.csv",        "MACRO-F1 [%]")
    save(rt_rows,  "runtime_seconds.csv", "RUNTIME [s]")
    save(par_rows, "param_count.csv",     "PARAMETER COUNT")

    # ------------------------------------------------------------------
    #  Delta table: Δ = full PRITAMv3 − ablated  (channel importance)
    # ------------------------------------------------------------------
    if dfp is not None and "pritamv3" in dfp.columns:
        core = dfp.drop(index="AVERAGE", errors="ignore").map(_mean_pm)
        full = core["pritamv3"]

        delta_cols = {}
        for abl in ablations:
            if abl == "pritamv3" or abl not in core.columns:
                continue
            drop = ABLATION_DROP[abl]
            delta_cols[f"Δ {drop}"] = full - core[abl]

        if delta_cols:
            delta_df = pd.DataFrame(delta_cols)
            delta_df.loc["MEAN"] = delta_df.mean()
            delta_df.to_csv(f"{out_dir}/delta_vs_full.csv")

            print("\n── CHANNEL IMPORTANCE  Δ = pritamv3 − ablated  (accuracy, pp) ──")
            print("   Positive = channel helps  |  Negative = channel hurts\n")
            print(delta_df.round(2).to_string())

            # Heatmap-ready CSV
            heatmap_df = delta_df.drop(index="MEAN", errors="ignore").copy()
            heatmap_df.columns = [c.replace("Δ ", "") for c in heatmap_df.columns]
            heatmap_df.to_csv(f"{out_dir}/channel_importance_heatmap.csv")
            print(f"\n  Heatmap CSV → {out_dir}/channel_importance_heatmap.csv")
            print("  Rows = datasets  |  Cols = dropped channel  |  Values = Δ pp")
            print("  Plot: seaborn.heatmap(pd.read_csv(..., index_col=0), annot=True, fmt='.1f')")

            # Most important channel overall
            mean_row = delta_df.loc["MEAN"]
            most_imp = mean_row.idxmax().replace("Δ ", "")
            print(f"\n  Most important channel (largest mean Δ): "
                  f"{most_imp}  ({mean_row.max():+.2f} pp)")
            print("  (Expected on homophilic graphs: ego or lowpass)")

        # Overall average per variant
        means = core.mean()
        print("\n── OVERALL AVERAGE ACCURACY ──")
        for abl, val in means.sort_values(ascending=False).items():
            drop = ABLATION_DROP.get(abl)
            tag  = "FULL v3" if drop is None else f"drop {drop}"
            print(f"  {abl:20s}: {val:.2f}%  ({tag})")

    print(f"\nAll CSVs → ./{out_dir}/")


# ===========================================================================
#  Entry point
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="PRITAMv3 single-channel ablations on homophilic datasets "
                    "(WikiCS excluded)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    ap.add_argument(
        "--ablations", nargs="+", default=ALL_ABLATIONS,
        choices=ALL_ABLATIONS,
        metavar="ABLATION",
        help=(
            "Variants to run (default: all 4).\nChoices:\n"
            + "\n".join(
                f"  {k:20s} {'full PRITAMv3' if v is None else 'drop ' + CHANNEL_LABELS[v]}"
                for k, v in ABLATION_DROP.items())
        ),
    )
    ap.add_argument(
        "--datasets", nargs="+", default=ALL_DATASETS,
        choices=ALL_DATASETS,
        metavar="DATASET",
        help=f"Datasets to run (default: all 4, WikiCS excluded).\n"
             f"Choices: {ALL_DATASETS}",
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
        help="Smoke test: 1 split, 40 epochs",
    )
    ap.add_argument(
        "--aux_weight", type=float, default=1e-3,
        help="Decorrelation loss weight (default: 1e-3). Set 0.0 to disable.",
    )
    ap.add_argument(
        "--out_dir", default="results_pritamv3_homophilic_ablation",
        help="Output directory (default: results_pritamv3_homophilic_ablation)",
    )
    ap.add_argument(
        "--root", default="data",
        help="Dataset root directory (default: ./data)",
    )

    args = ap.parse_args()

    datasets  = [d.lower() for d in args.datasets]
    ablations = [a.lower() for a in args.ablations]

    bad_d = [d for d in datasets  if d not in ALL_DATASETS]
    bad_a = [a for a in ablations if a not in ABLATION_DROP]
    if bad_d:
        raise SystemExit(f"Unknown datasets: {bad_d}\nChoices: {ALL_DATASETS}")
    if bad_a:
        raise SystemExit(f"Unknown ablations: {bad_a}\nChoices: {ALL_ABLATIONS}")

    # Ensure full model runs first for clean delta computation
    if "pritamv3" in ablations and ablations[0] != "pritamv3":
        ablations.remove("pritamv3")
        ablations.insert(0, "pritamv3")

    device = resolve_device(args.device)

    print(f"device      = {device}")
    print(f"ablations   = {ablations}")
    print(f"datasets    = {datasets}")
    print(f"seeds       = {args.num_seeds}  (start={args.seed_start})")
    print(f"aux_weight  = {args.aux_weight}")
    print(f"out_dir     = {args.out_dir}")
    print(f"data_root   = {args.root}")
    if str(device).startswith("cuda"):
        print(f"GPU         = {torch.cuda.get_device_name(device)}")

    run(datasets, ablations, device, args.quick,
        args.num_seeds, args.seed_start,
        args.aux_weight, args.out_dir, args.root)


if __name__ == "__main__":
    main()
