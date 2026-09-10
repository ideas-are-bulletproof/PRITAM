"""
==============================================================================
 ablation4_modularity_vs_highpass.py
==============================================================================
Ablation 4 — Modularity channel vs High-pass channel.

Scientific question
-------------------
PRITAM's channel set {ego, lowpass, modularity} differs from the ACM-GCN
filterbank {ego, lowpass, highpass} in exactly one slot: modularity vs
highpass. This script replaces modularity with highpass to isolate whether
the modularity channel is the specific mechanism responsible for PRITAM's
robustness, or whether any third frequency-domain signal would do.

If swapping modularity for highpass worsens mean/max regret, the conclusion
is unambiguous: the modularity channel is the load-bearing component of
PRITAM's advantage over ACM-GCN-style approaches.

Models
------
    pritam          Canonical PRITAM: ego + lowpass + modularity (gate)
                    Identical to benchmark.py — reference point.

    pritam_hp       Swapped PRITAM:   ego + lowpass + highpass   (gate)
                    Modularity W_mod  replaced by W_hp.
                    Highpass signal: (x - hatA x)  = (I - hatA) x
                    Everything else unchanged: same gate, BN, residual,
                    decorrelation loss, JK, configs, splits, seeds.

Highpass operator
-----------------
    hp(x) = x - hatA x    where hatA = D^{-1/2} A D^{-1/2}  (no self-loops)

    This is the standard graph high-pass filter — it keeps the component of
    x orthogonal to the smoothed signal.  ACM-GCN uses the same operator.
    It is NOT the same as the two-hop signal from PRITAMv1/v2.

Regret reporting
----------------
    Regret R_{m,d} = best_d − score_{m,d}, exactly as in make_figures.py.
    Mean regret (MR) and max regret (MaxR) are reported for both models.
    A regret increase when switching to hp confirms the modularity channel's
    unique contribution.

Datasets (10 heterophilic — full benchmark suite)
-------------------------------------------------
    Texas, Wisconsin, Cornell        (WebKB)
    Actor                            (Actor)
    Chameleon, Squirrel              (WikipediaNetwork, geom-gcn preproc)
    Roman-Empire, Amazon-Ratings,
    Minesweeper, Questions           (HeterophilousGraphDataset)
    Metric: ROC-AUC for Minesweeper/Questions; Accuracy elsewhere.

CLI flags
---------
    --models        subset of {pritam, pritam_hp}  (default: both)
    --datasets      subset of the 10 datasets      (default: all 10)
    --device        cuda / cuda:N / cpu             (default: auto-detect)
    --num_seeds     seeds to average over           (default: 5)
    --seed_start    first seed value                (default: 0)
    --quick         smoke test: 2 splits, 40 epochs
    --aux_weight    decorrelation loss weight       (default: 1e-3)
    --out_dir       output directory                (default: results_abl4_mod_vs_hp)
    --root          dataset root                    (default: ./data)

Usage examples
--------------
    python ablation4_modularity_vs_highpass.py --device cuda
    python ablation4_modularity_vs_highpass.py --quick
    python ablation4_modularity_vs_highpass.py --datasets texas chameleon roman-empire
    python ablation4_modularity_vs_highpass.py --num_seeds 3

Results -> ./results_abl4_mod_vs_hp/
    primary_metric.csv      AUC or Acc per dataset × model
    accuracy.csv
    macro_f1.csv
    runtime_seconds.csv
    param_count.csv
    regret_summary.csv      MR and MaxR for both models (key table)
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

        self.A_norm    = self._sym_norm(A, self_loops=False)   # hatA (no I)
        self.A_norm_sl = self._sym_norm(A, self_loops=True)    # GCN op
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
#  PRITAMLayer — canonical 3-channel model (ego + lowpass + modularity)
#  Identical to benchmark.py — zero changes.
# ===========================================================================
class PRITAMLayer(nn.Module):
    """
    Canonical PRITAM layer.
    Channels: ego (x), lowpass (hatA x), modularity (Ax - d dTx / 2m)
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

        z     = [self.W_ego(x), self.W_lp(Ax_n), self.W_mod(mod)]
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
#  PRITAMHighpassLayer — swapped model (ego + lowpass + highpass)
#
#  Exactly one change from PRITAMLayer: W_mod is replaced by W_hp, and the
#  modularity signal is replaced by the high-pass signal x - hatA x.
#
#  High-pass signal: hp(x) = x - hatA x  = (I - hatA) x
#      hatA = D^{-1/2} A D^{-1/2}  (g.A_norm, no self-loops)
#
#  Note: Ax_n = hatA x is already computed for the lowpass channel, so
#  hp(x) = x - Ax_n costs one subtraction — no extra spmm needed.
#
#  Gate, BN, residual, _decorr, JK, classifier: unchanged.
#  This gives the ACM-GCN filterbank {ego, lowpass, highpass} routed
#  through PRITAM's gate, making it the fairest possible comparison.
# ===========================================================================
class PRITAMHighpassLayer(nn.Module):
    """
    PRITAM layer with modularity replaced by highpass.
    Channels: ego (x), lowpass (hatA x), highpass (x - hatA x)
    Everything except the third channel signal is identical to PRITAMLayer.
    """
    N_CH = 3

    def __init__(self, d_in, d_out, dropout):
        super().__init__()
        self.dropout = dropout
        self.W_ego = nn.Linear(d_in, d_out, bias=False)
        self.W_lp  = nn.Linear(d_in, d_out, bias=False)
        self.W_hp  = nn.Linear(d_in, d_out, bias=False)   # replaces W_mod
        self.gate  = nn.Sequential(
            nn.Linear(self.N_CH * d_out, d_out),
            nn.ReLU(),
            nn.Linear(d_out, self.N_CH),
        )
        self.bn  = nn.BatchNorm1d(d_out)
        self.res = (nn.Identity() if d_in == d_out
                    else nn.Linear(d_in, d_out, bias=False))

    def forward(self, x, g):
        Ax_n = spmm(g.A_norm, x)   # hatA x  — shared by lowpass and highpass
        hp   = x - Ax_n            # (I - hatA) x — high-pass signal

        z     = [self.W_ego(x), self.W_lp(Ax_n), self.W_hp(hp)]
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
#  Model wrappers — identical JK/classifier structure for both variants
# ===========================================================================
class PRITAM(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, num_layers=2,
                 dropout=0.5, jk=True):
        super().__init__()
        self.dropout = dropout
        self.jk      = jk
        self.inp     = nn.Linear(in_dim, hidden)
        self.layers  = nn.ModuleList(
            [PRITAMLayer(hidden, hidden, dropout) for _ in range(num_layers)])
        cls_in       = hidden * (num_layers + 1) if jk else hidden
        self.cls     = nn.Linear(cls_in, num_classes)
        self.last_aux   = torch.tensor(0.0)
        self.last_alpha = None

    def forward(self, x, g):
        x = F.dropout(F.relu(self.inp(x)), self.dropout, self.training)
        hs, aux, alphas = [x], 0.0, []
        for layer in self.layers:
            x, alpha, a = layer(x, g)
            x = F.dropout(F.relu(x), self.dropout, self.training)
            hs.append(x); aux += a; alphas.append(alpha)
        self.last_aux   = aux / max(1, len(self.layers))
        self.last_alpha = alphas
        h = torch.cat(hs, dim=-1) if self.jk else x
        return self.cls(h)


class PRITAMHighpass(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, num_layers=2,
                 dropout=0.5, jk=True):
        super().__init__()
        self.dropout = dropout
        self.jk      = jk
        self.inp     = nn.Linear(in_dim, hidden)
        self.layers  = nn.ModuleList(
            [PRITAMHighpassLayer(hidden, hidden, dropout)
             for _ in range(num_layers)])
        cls_in       = hidden * (num_layers + 1) if jk else hidden
        self.cls     = nn.Linear(cls_in, num_classes)
        self.last_aux   = torch.tensor(0.0)
        self.last_alpha = None

    def forward(self, x, g):
        x = F.dropout(F.relu(self.inp(x)), self.dropout, self.training)
        hs, aux, alphas = [x], 0.0, []
        for layer in self.layers:
            x, alpha, a = layer(x, g)
            x = F.dropout(F.relu(x), self.dropout, self.training)
            hs.append(x); aux += a; alphas.append(alpha)
        self.last_aux   = aux / max(1, len(self.layers))
        self.last_alpha = alphas
        h = torch.cat(hs, dim=-1) if self.jk else x
        return self.cls(h)


def build_model(model_name, in_dim, num_classes, cfg):
    kwargs = dict(in_dim=in_dim, hidden=cfg["hidden"],
                  num_classes=num_classes, num_layers=cfg["layers"],
                  dropout=cfg["dropout"], jk=cfg.get("jk", True))
    if model_name == "pritam":
        return PRITAM(**kwargs)
    elif model_name == "pritam_hp":
        return PRITAMHighpass(**kwargs)
    raise ValueError(f"Unknown model: {model_name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ===========================================================================
#  Datasets — full 10-dataset heterophilic suite (identical to benchmark.py)
# ===========================================================================
BINARY_AUC = {"minesweeper", "questions"}
DATASET_ALIASES = {
    "texas":          ("WebKB",      "Texas"),
    "wisconsin":      ("WebKB",      "Wisconsin"),
    "cornell":        ("WebKB",      "Cornell"),
    "actor":          ("Actor",      None),
    "chameleon":      ("Wikipedia",  "chameleon"),
    "squirrel":       ("Wikipedia",  "squirrel"),
    "roman-empire":   ("Hetero",     "Roman-empire"),
    "amazon-ratings": ("Hetero",     "Amazon-ratings"),
    "minesweeper":    ("Hetero",     "Minesweeper"),
    "questions":      ("Hetero",     "Questions"),
}
ALL_DATASETS = list(DATASET_ALIASES.keys())
ALL_MODELS   = ["pritam", "pritam_hp"]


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
    else:
        ds = HeterophilousGraphDataset(f"{root}/Hetero", sub)
    data = ds[0]
    return data, data.num_features, int(data.y.max().item()) + 1, (name in BINARY_AUC)


def get_split(data, i):
    col = lambda m: m[:, i] if m.dim() == 2 else m
    return col(data.train_mask), col(data.val_mask), col(data.test_mask)


def num_splits(data):
    m = data.train_mask
    return m.size(1) if m.dim() == 2 else 1


# ===========================================================================
#  Configs — identical to benchmark.py
# ===========================================================================
def get_config(name, quick=False):
    small = name in {"texas", "wisconsin", "cornell"}
    mid   = name in {"actor", "chameleon", "squirrel"}
    if small:
        cfg = dict(hidden=64,  dropout=0.5, layers=2,
                   lr=0.01,  wd=5e-4, epochs=300, patience=100)
    elif mid:
        cfg = dict(hidden=128, dropout=0.5, layers=2,
                   lr=0.01,  wd=5e-4, epochs=300, patience=100)
    else:
        cfg = dict(hidden=256, dropout=0.2, layers=2,
                   lr=0.005, wd=0.0,  epochs=500, patience=100)
    cfg["jk"] = True
    if quick:
        cfg["epochs"], cfg["patience"] = 40, 20
    return cfg


# ===========================================================================
#  Evaluation — identical to benchmark.py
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
                    f1=f1_score(yt, pred, average="macro", zero_division=0))
    pred = logits.argmax(-1).detach().cpu().numpy()
    return dict(primary=accuracy_score(yt, pred),
                acc=accuracy_score(yt, pred),
                f1=f1_score(yt, pred, average="macro", zero_division=0))


# ===========================================================================
#  Training loop — identical to benchmark.py
# ===========================================================================
def train_one(model_name, data, g, in_dim, num_classes,
              is_auc, cfg, device, seed, aux_weight):
    set_seed(seed)
    model   = build_model(model_name, in_dim, num_classes, cfg).to(device)
    opt     = torch.optim.Adam(model.parameters(),
                               lr=cfg["lr"], weight_decay=cfg["wd"])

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


def _mean_pm(cell):
    try:
        return float(str(cell).split("±")[0])
    except (ValueError, AttributeError):
        return float("nan")


def run(datasets, models, device, quick, num_seeds,
        seed_start, aux_weight, out_dir, root):
    os.makedirs(out_dir, exist_ok=True)
    seeds = [seed_start + i for i in range(num_seeds)]

    prim_rows, acc_rows, f1_rows, rt_rows, par_rows = [], [], [], [], []
    grand_t0 = time.time()

    print("\n" + "="*72)
    print("  Ablation 4 — Modularity vs Highpass Channel")
    print("  pritam   : ego + lowpass + modularity  (canonical PRITAM)")
    print("  pritam_hp: ego + lowpass + highpass    (ACM-GCN filterbank + gate)")
    print("  Highpass signal: x - hatA x  =  (I - hatA) x")
    print(f"  aux_weight={aux_weight}  seeds={num_seeds}  quick={quick}")
    print("="*72)

    for dname in datasets:
        print(f"\n{'='*72}\nDATASET: {dname}\n{'='*72}")
        try:
            data, in_dim, num_classes, is_auc = load_dataset(dname, root)
        except Exception as e:
            print(f"  !! could not load {dname}: {e}"); continue

        g      = Graph(data.edge_index, data.num_nodes, device)
        cfg    = get_config(dname, quick)
        n_sp   = min(num_splits(data), 2 if quick else 10)
        metric = "AUC" if is_auc else "Acc"
        print(f"  nodes={data.num_nodes}  feats={in_dim}  classes={num_classes}"
              f"  splits={n_sp}  seeds={num_seeds}  metric={metric}")

        rp = {"dataset": dname}; ra = {"dataset": dname}
        rf = {"dataset": dname}; rr = {"dataset": dname}
        rpar = {"dataset": dname}

        for mname in models:
            sc = {"primary": [], "acc": [], "f1": []}
            n_params_seen = None

            with timer() as el:
                for seed in seeds:
                    for s in range(n_sp):
                        data._tr, data._va, data._te = get_split(data, s)
                        try:
                            res, n_par = train_one(
                                mname, data, g, in_dim, num_classes,
                                is_auc, cfg, device, seed * 100 + s, aux_weight)
                        except RuntimeError as e:
                            print(f"    {mname}: error ({str(e)[:60]}) -> skip")
                            res = None; break
                        n_params_seen = n_par
                        for k in sc: sc[k].append(res[k])
                    if not sc["primary"]: break
            secs = el()

            if not sc["primary"]:
                rp[mname] = ra[mname] = rf[mname] = "err"
                rr[mname] = f"{secs:.1f}"; rpar[mname] = "err"; continue

            pm  = np.mean(sc["primary"]) * 100
            ps  = np.std(sc["primary"])  * 100
            am  = np.mean(sc["acc"])     * 100
            fm  = np.mean(sc["f1"])      * 100
            rp[mname]   = f"{pm:.2f}±{ps:.2f}"
            ra[mname]   = f"{am:.2f}"
            rf[mname]   = f"{fm:.2f}"
            rr[mname]   = f"{secs:.1f}"
            rpar[mname] = f"{n_params_seen:,}" if n_params_seen else "?"

            tag = "  <- PRITAM (modularity)" if mname == "pritam" \
                  else "  <- highpass swap"
            print(f"    {mname:12s}  {metric} {pm:5.2f}±{ps:4.2f}"
                  f"  Acc {am:5.2f}  F1 {fm:5.2f}  ({secs:5.1f}s){tag}")

        prim_rows.append(rp); acc_rows.append(ra)
        f1_rows.append(rf);   rt_rows.append(rr); par_rows.append(rpar)

    _report(prim_rows, acc_rows, f1_rows, rt_rows, par_rows,
            models, time.time() - grand_t0, out_dir)


# ===========================================================================
#  Reporting + regret summary
# ===========================================================================
def _report(prim_rows, acc_rows, f1_rows, rt_rows, par_rows,
            models, total, out_dir):

    def save(rows, fname, title, add_avg=False):
        if not rows: return None
        df = pd.DataFrame(rows).set_index("dataset")
        df = df[[c for c in models if c in df.columns]]
        if add_avg:
            means = {c: np.nanmean([_mean_pm(v) for v in df[c]])
                     for c in df.columns}
            df.loc["AVERAGE"] = {c: f"{means[c]:.2f}" for c in df.columns}
        df.to_csv(f"{out_dir}/{fname}")
        print(f"\n{title}\n{df.to_string()}")
        return df

    print(f"\n\n{'#'*72}")
    print(f"  ABLATION 4: MOD vs HIGHPASS  (total wall-clock {total/60:.1f} min)")
    print(f"{'#'*72}")

    dfp = save(prim_rows, "primary_metric.csv",
               "PRIMARY  (AUC: minesweeper/questions; else Accuracy)  [mean±std %]",
               add_avg=True)
    save(acc_rows, "accuracy.csv",        "ACCURACY [%]")
    save(f1_rows,  "macro_f1.csv",        "MACRO-F1 [%]")
    save(rt_rows,  "runtime_seconds.csv", "RUNTIME [s]")
    save(par_rows, "param_count.csv",     "PARAMETER COUNT")

    # ------------------------------------------------------------------
    #  Regret analysis — same formula as make_figures.py
    # ------------------------------------------------------------------
    if dfp is not None and all(m in dfp.columns for m in models):
        core = dfp.drop(index="AVERAGE", errors="ignore").applymap(_mean_pm)
        best = core.max(axis=1, skipna=True)
        R    = (-core).add(best, axis=0)          # regret per dataset × model
        MR   = R.mean(axis=0, skipna=True)
        MaxR = R.max(axis=0, skipna=True)

        reg = pd.DataFrame({"MeanRegret": MR, "MaxRegret": MaxR})
        reg.to_csv(f"{out_dir}/regret_summary.csv")

        print("\n── REGRET SUMMARY  (lower is better) ──────────────────────────────")
        print("  Model        MeanRegret  MaxRegret  Interpretation")
        for m in models:
            tag = "(modularity)" if m == "pritam" else "(highpass)"
            print(f"  {m:12s}  {MR[m]:7.2f}     {MaxR[m]:7.2f}    {tag}")
        delta_mr   = MR["pritam_hp"]   - MR["pritam"]
        delta_maxr = MaxR["pritam_hp"] - MaxR["pritam"]
        print(f"\n  Δ MeanRegret  (hp − mod): {delta_mr:+.2f} pp")
        print(f"  Δ MaxRegret   (hp − mod): {delta_maxr:+.2f} pp")
        print()
        if delta_mr > 0:
            print("  >> Modularity channel CONFIRMED as load-bearing:")
            print(f"     Swapping it for highpass costs {delta_mr:+.2f} pp mean regret.")
            print("     This distinguishes PRITAM from an ACM-GCN-style filterbank.")
        elif abs(delta_mr) < 0.5:
            print("  >> Regret barely moved. The modularity channel is NOT")
            print("     the primary source of advantage. Consider softening claims.")
        else:
            print("  >> Highpass OUTPERFORMS modularity. Re-examine channel design.")

        print(f"\n  Per-dataset regret:\n{R.round(2).to_string()}")
        print(f"\nAll CSVs → ./{out_dir}/")


# ===========================================================================
#  Entry point
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Ablation 4: modularity vs highpass channel swap",
        formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--models",     nargs="+", default=ALL_MODELS,
                    choices=ALL_MODELS)
    ap.add_argument("--datasets",   nargs="+", default=ALL_DATASETS,
                    choices=ALL_DATASETS, metavar="DS")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num_seeds",  type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--quick",      action="store_true")
    ap.add_argument("--aux_weight", type=float, default=1e-3)
    ap.add_argument("--out_dir",    default="results_abl4_mod_vs_hp")
    ap.add_argument("--root",       default="data")
    args = ap.parse_args()

    device = resolve_device(args.device)
    print(f"device     = {device}")
    print(f"models     = {args.models}")
    print(f"datasets   = {args.datasets}")
    print(f"seeds      = {args.num_seeds}  (start={args.seed_start})")
    print(f"aux_weight = {args.aux_weight}")
    print(f"quick      = {args.quick}")
    if str(device).startswith("cuda"):
        print(f"GPU        = {torch.cuda.get_device_name(device)}")

    run(args.datasets, args.models, device, args.quick,
        args.num_seeds, args.seed_start, args.aux_weight,
        args.out_dir, args.root)


if __name__ == "__main__":
    main()
