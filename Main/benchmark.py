"""
==============================================================================
 benchmark.py
==============================================================================
Benchmarks PRITAM against faithful baseline reimplementations on heterophilic
node-classification datasets.

PRITAM here is the 3-channel model (ego + lowpass + modularity), previously
called PRITAMv3. Based on ablation findings, dropping highpass and two-hop
channels does not hurt performance while reducing computation. This is now
the canonical PRITAM.

  Models
  ------
  PRITAM    3-channel: ego (x), lowpass (hatA x), modularity (Ax - d(dTx)/2m)
            Gate mechanism, BN, residual, JK concatenation, decorrelation loss.
            Exact modularity channel (d^T x) — NOT the FUSE approximation.
  SAGE      Mean-aggregation GraphSAGE (Hamilton et al., 2017)
  GloGNN++  GloGNN++ (Li et al., 2022) with authors' exact per-dataset HPs
  LINKX     LINKX (Lim et al., 2021)
  ACM-GCN   ACM-GCN base variant (Luan et al., 2022)
  H2GCN     H2GCN (Zhu et al., 2020); exact 2-hop ≤ 8000 nodes, approx above
  GPR-GNN   GPRGNN (Chien et al., 2021)

  Datasets (10 heterophilic; Tolokers excluded)
  -------
  Texas, Wisconsin, Cornell        (WebKB)
  Actor                            (Actor)
  Chameleon, Squirrel              (WikipediaNetwork, geom-gcn preproc)
  Roman-Empire, Amazon-Ratings,
  Minesweeper, Questions           (HeterophilousGraphDataset)
  Metric: ROC-AUC for Minesweeper / Questions; Accuracy elsewhere.

Usage
-----
    python benchmark.py                              # full run, all defaults
    python benchmark.py --quick                      # smoke test
    python benchmark.py --datasets roman-empire squirrel --models pritam sage
    python benchmark.py --num_seeds 3 --device cuda
    python benchmark.py --glognn_fp32               # faster GloGNN++ on GPU

Results -> ./results/
    primary_metric.csv   accuracy.csv   macro_f1.csv
    runtime_seconds.csv  overall_summary.csv
"""

import argparse
import gc
import os
import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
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
#  Graph container — precomputes every operator the models need, once.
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

        self.A_norm    = self._sym_norm(A, self_loops=False)   # hatA  (no I)
        self.A_norm_sl = self._sym_norm(A, self_loops=True)    # GCN op (with I)
        self.A_rw_sl   = self._row_norm_sl(A)                  # D^-1(A+I)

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
        """D_tilde^-1 (A + I) — ACM-GNN / GloGNN row normalisation."""
        idx, val = self._with_self_loops(A)
        deg  = torch.zeros(self.N, device=self.device).scatter_add_(0, idx[0], val)
        dinv = deg.clamp(min=1e-12).reciprocal()
        val  = val * dinv[idx[0]]
        return torch.sparse_coo_tensor(idx, val, (self.N, self.N)).coalesce()


def spmm(A, X):
    return torch.sparse.mm(A, X)


# ===========================================================================
#  PRITAM — 3-channel model (ego + lowpass + modularity)
#
#  Channel lineage:
#    PRITAMv1 (5-ch): ego, lowpass, highpass, modularity, twohop
#    PRITAMv2 (4-ch): ego, lowpass, modularity, twohop      [dropped: highpass]
#    PRITAM   (3-ch): ego, lowpass, modularity              [dropped: twohop]
#
#  Changes vs the 5-channel version:
#    - W_hp, W_2h removed
#    - highpass signal (x - hatA x) not computed
#    - twohop signal (hatA^2 x - lam hatA x) not computed
#    - theta / lam() removed (only used for twohop)
#    - gate input: 3*d_out  (vs 5*d_out)
#    - gate output: 3 logits (vs 5)
#    - decorr pairs: C(3,2)=3 (vs C(5,2)=10)
#    - BN, residual, _decorr logic, JK, aux loss: unchanged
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
        Ax_n   = spmm(g.A_norm, x)                              # hatA x
        Ax_raw = spmm(g.A, x)                                   # A x (raw)
        dTx    = (g.deg.unsqueeze(1) * x).sum(0, keepdim=True)  # d^T x
        mod    = Ax_raw - g.deg.unsqueeze(1) * dTx / g.two_m   # modularity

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


class PRITAM(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, num_layers=2, dropout=0.5, jk=True):
        super().__init__()
        self.dropout = dropout
        self.jk      = jk
        self.inp     = nn.Linear(in_dim, hidden)
        self.layers  = nn.ModuleList(
            [PRITAMLayer(hidden, hidden, dropout) for _ in range(num_layers)]
        )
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


# ===========================================================================
#  Baselines — identical to original benchmark; zero changes.
# ===========================================================================
class MLP(nn.Module):
    def __init__(self, d_in, d_h, d_out, layers=2, dropout=0.5, bn=True):
        super().__init__()
        self.dropout = dropout
        self.bn      = bn
        dims         = [d_in] + [d_h] * (layers - 1) + [d_out]
        self.lins    = nn.ModuleList(
            [nn.Linear(dims[i], dims[i + 1]) for i in range(layers)])
        self.bns     = nn.ModuleList(
            [nn.BatchNorm1d(dims[i + 1]) for i in range(layers - 1)] if bn else [])

    def forward(self, x):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i < len(self.lins) - 1:
                if self.bn:
                    x = self.bns[i](x)
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


class SAGE(nn.Module):
    """Mean-aggregation GraphSAGE: h' = W_self h + W_nbr (D^-1 A h)."""

    def __init__(self, in_dim, hidden, num_classes, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.self_w, self.nbr_w, self.bns = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        dims = [in_dim] + [hidden] * (num_layers - 1) + [num_classes]
        for i in range(num_layers):
            self.self_w.append(nn.Linear(dims[i], dims[i + 1]))
            self.nbr_w.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                self.bns.append(nn.BatchNorm1d(dims[i + 1]))

    def forward(self, x, g):
        dinv = (1.0 / g.deg).unsqueeze(1)
        for i in range(len(self.self_w)):
            nbr = dinv * spmm(g.A, x)
            x   = self.self_w[i](x) + self.nbr_w[i](nbr)
            if i < len(self.self_w) - 1:
                x = F.dropout(F.relu(self.bns[i](x)), self.dropout, self.training)
        return x


class LINKX(nn.Module):
    """Lim et al. 2021."""

    def __init__(self, in_dim, hidden, num_classes, N, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.WA      = Parameter(torch.empty(N, hidden))
        nn.init.kaiming_uniform_(self.WA, a=5 ** 0.5)
        self.bA      = Parameter(torch.zeros(hidden))
        self.mlpX    = MLP(in_dim, hidden, hidden, layers=1, dropout=dropout, bn=False)
        self.combine = nn.Linear(2 * hidden, hidden)
        self.pred    = MLP(hidden, hidden, num_classes, layers=2, dropout=dropout)

    def forward(self, x, g):
        hA = spmm(g.A, self.WA) + self.bA
        hX = self.mlpX(x)
        h  = self.combine(torch.cat([hA, hX], dim=-1))
        h  = F.dropout(F.relu(h + hA + hX), self.dropout, self.training)
        return self.pred(h)


class GPRGNN(nn.Module):
    """Chien et al. 2021: MLP → sum_k gamma_k hatA_sl^k, gamma learnable (PPR init)."""

    def __init__(self, in_dim, hidden, num_classes, K=10, alpha=0.1, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.K       = K
        self.mlp     = MLP(in_dim, hidden, num_classes, layers=2, dropout=dropout, bn=False)
        gamma        = alpha * (1 - alpha) ** np.arange(K + 1)
        gamma[-1]    = (1 - alpha) ** K
        self.gamma   = Parameter(torch.tensor(gamma, dtype=torch.float))

    def forward(self, x, g):
        h   = F.dropout(self.mlp(x), self.dropout, self.training)
        out = self.gamma[0] * h
        for k in range(1, self.K + 1):
            h   = spmm(g.A_norm_sl, h)
            out = out + self.gamma[k] * h
        return out


class H2GCN(nn.Module):
    """Zhu et al. 2020. Exact 2-hop for small N; hatA^2 approximation above."""

    def __init__(self, in_dim, hidden, num_classes, rounds=2, dropout=0.5,
                 exact_2hop_max_nodes=8000):
        super().__init__()
        self.dropout   = dropout
        self.rounds    = rounds
        self.embed     = nn.Linear(in_dim, hidden)
        self.cls       = nn.Linear(hidden * (2 ** (rounds + 1) - 1), num_classes)
        self.exact_max = exact_2hop_max_nodes
        self._A2       = None
        self.approx_2hop = None

    def _two_hop(self, g):
        if self.approx_2hop is not None:
            return self._A2
        if g.N <= self.exact_max:
            Ad  = g.A.to_dense()
            A2  = Ad @ Ad
            A2.fill_diagonal_(0)
            A2  = (A2 > 0).float()
            d   = A2.sum(1).clamp(min=1e-12).pow(-0.5)
            self._A2 = (d.unsqueeze(1) * A2 * d.unsqueeze(0)).to_sparse().coalesce()
            self.approx_2hop = False
        else:
            self.approx_2hop = True
        return self._A2

    def forward(self, x, g):
        A2  = self._two_hop(g)
        cur = F.relu(self.embed(x))
        reps = [cur]
        for _ in range(self.rounds):
            h1  = spmm(g.A_norm, cur)
            h2  = spmm(A2, cur) if A2 is not None else spmm(g.A_norm, spmm(g.A_norm, cur))
            cur = torch.cat([h1, h2], dim=-1)
            reps.append(cur)
        h = F.dropout(torch.cat(reps, dim=-1), self.dropout, self.training)
        return self.cls(h)


class ACMGCN(nn.Module):
    """Faithful ACM-GCN (SitaoLuan/ACM-GNN). Two layers; model_type in
    {acmgcn, acmgcnp, acmgcnpp}."""

    class _Layer(nn.Module):
        def __init__(self, d_in, d_out, model_type):
            super().__init__()
            self.model_type = model_type
            self.W_low   = Parameter(torch.empty(d_in, d_out))
            self.W_high  = Parameter(torch.empty(d_in, d_out))
            self.W_mlp   = Parameter(torch.empty(d_in, d_out))
            self.a_low   = Parameter(torch.empty(d_out, 1))
            self.a_high  = Parameter(torch.empty(d_out, 1))
            self.a_mlp   = Parameter(torch.empty(d_out, 1))
            self.att_vec = Parameter(torch.empty(3, 3))
            self.ln_low, self.ln_high, self.ln_mlp = (
                nn.LayerNorm(d_out), nn.LayerNorm(d_out), nn.LayerNorm(d_out))
            self.reset_parameters(d_out)

        def reset_parameters(self, d_out):
            stdv = 1.0 / (d_out ** 0.5)
            sv   = 1.0 / (3 ** 0.5)
            for w in (self.W_low, self.W_high, self.W_mlp):
                w.data.uniform_(-stdv, stdv)
            for a in (self.a_low, self.a_high, self.a_mlp):
                a.data.uniform_(-1.0, 1.0)
            self.att_vec.data.uniform_(-sv, sv)

        def _attention(self, low, high, mlp):
            if self.model_type in ("acmgcnp", "acmgcnpp"):
                low, high, mlp = self.ln_low(low), self.ln_high(high), self.ln_mlp(mlp)
            logits = torch.mm(
                torch.sigmoid(torch.cat(
                    [torch.mm(low, self.a_low),
                     torch.mm(high, self.a_high),
                     torch.mm(mlp, self.a_mlp)], dim=1)),
                self.att_vec) / 3.0
            att = torch.softmax(logits, dim=1)
            return att[:, 0:1], att[:, 1:2], att[:, 2:3]

        def forward(self, x, g):
            low  = F.relu(spmm(g.A_rw_sl, x @ self.W_low))
            hp   = x @ self.W_high
            high = F.relu(hp - spmm(g.A_rw_sl, hp))
            mlp  = F.relu(x @ self.W_mlp)
            al, ah, am = self._attention(low, high, mlp)
            return 3 * (al * low + ah * high + am * mlp)

    def __init__(self, in_dim, hidden, num_classes, dropout=0.5,
                 model_type="acmgcn", init_layers_X=1):
        super().__init__()
        self.dropout    = dropout
        self.model_type = model_type
        self.gc1 = self._Layer(in_dim, hidden, model_type)
        self.gc2 = self._Layer(hidden, num_classes, model_type)
        if model_type == "acmgcnpp":
            self.mlpX = MLP(in_dim, hidden, hidden,
                            layers=init_layers_X, dropout=0, bn=False)

    def forward(self, x, g):
        x   = F.dropout(x, self.dropout, self.training)
        xX  = None
        if self.model_type == "acmgcnpp":
            xX = F.dropout(F.relu(self.mlpX(x)), self.dropout, self.training)
        fea1 = self.gc1(x, g)
        fea1 = F.dropout(F.relu(fea1), self.dropout, self.training)
        if self.model_type == "acmgcnpp":
            fea1 = fea1 + xX
        return self.gc2(fea1, g)


class GloGNNpp(nn.Module):
    """Faithful GloGNN++ (RecklessRonan/GloGNN, MLPNORM, mlp_norm) with
    norm_func_id=2 and orders_func_id=2."""

    def __init__(self, in_dim, hidden, num_classes, N, dropout,
                 alpha, beta, gamma, delta, norm_layers, orders, use_double=True):
        super().__init__()
        self.dropout     = dropout
        self.alpha, self.beta = float(alpha), float(beta)
        self.gamma, self.delta = float(gamma), float(delta)
        self.norm_layers, self.orders = int(norm_layers), int(orders)
        self.fc1         = nn.Linear(in_dim, hidden)
        self.fc3         = nn.Linear(hidden, hidden)
        self.fc2         = nn.Linear(hidden, num_classes)
        self.W4          = Parameter(torch.empty(N, hidden))
        nn.init.kaiming_uniform_(self.W4, a=5 ** 0.5)
        self.b4            = Parameter(torch.zeros(hidden))
        self.diag_weight   = Parameter(torch.ones(num_classes, 1) / num_classes)
        self.orders_weight = Parameter(torch.ones(self.orders, 1) / self.orders)
        self.register_buffer("eye_c", torch.eye(num_classes))
        self.use_double = use_double
        if use_double:
            self.double()

    def _order_func2(self, res, adj):
        tmp = spmm(adj, res)
        s   = tmp * self.orders_weight[0]
        for i in range(1, self.orders):
            tmp = spmm(adj, tmp)
            s   = s + tmp * self.orders_weight[i]
        return s

    def _norm(self, x, h0, adj):
        coe  = 1.0 / (self.alpha + self.beta)
        coe1 = 1.0 - self.gamma
        coe2 = 1.0 / coe1
        res  = x.t() @ x
        inv  = torch.inverse(coe2 * coe2 * self.eye_c + coe * res)
        res  = inv @ res
        res  = (coe1 * coe * x - coe1 * coe * coe * (x @ res)) * self.diag_weight.t()
        tmp        = self.diag_weight * (x.t() @ res)
        sum_orders = self._order_func2(res, adj)
        return (coe1 * (x @ tmp) + self.beta * sum_orders
                - self.gamma * coe1 * (h0 @ tmp) + self.gamma * h0)

    def forward(self, x, g):
        if self.use_double:
            x   = x.double()
            adj = g.A_rw_sl.double()
        else:
            adj = g.A_rw_sl
        xX  = self.fc1(x)
        xA  = spmm(adj, self.W4) + self.b4
        h   = F.relu(self.delta * xX + (1 - self.delta) * xA)
        h   = F.dropout(h, self.dropout, self.training)
        h   = F.relu(self.fc3(h))
        h   = F.dropout(h, self.dropout, self.training)
        h   = self.fc2(h)
        h0  = h
        for _ in range(self.norm_layers):
            h = self._norm(h, h0, adj)
        return h.float()


# GloGNN++ exact per-dataset hyperparameters (authors' reproduce script).
GLOGNN_HP = {
    "texas":     dict(alpha=10.0, beta=0.1,     gamma=0.2, delta=1.0,
                      norm_layers=1, orders=4, dropout=0.0, wd=1e-4, hidden=64,  lr=0.01),
    "wisconsin": dict(alpha=1.2,  beta=0.05,    gamma=0.3, delta=1.0,
                      norm_layers=2, orders=3, dropout=0.0, wd=5.0,  hidden=64,  lr=0.01),
    "cornell":   dict(alpha=1.0,  beta=0.1,     gamma=0.7, delta=1.0,
                      norm_layers=2, orders=2, dropout=0.0, wd=1e-4, hidden=64,  lr=0.01),
    "actor":     dict(alpha=0.0,  beta=15000.0, gamma=0.2, delta=1.0,
                      norm_layers=2, orders=4, dropout=0.0, wd=1e-3, hidden=64,  lr=0.01),
    "chameleon": dict(alpha=1.0,  beta=1.0,     gamma=0.4, delta=0.0,
                      norm_layers=3, orders=2, dropout=0.4, wd=1e-4, hidden=64,  lr=0.01),
    "squirrel":  dict(alpha=0.0,  beta=1.0,     gamma=0.0, delta=0.0,
                      norm_layers=3, orders=2, dropout=0.8, wd=0.0,  hidden=64,  lr=0.01),
}
GLOGNN_HP_DEFAULT = dict(alpha=1.0, beta=1.0, gamma=0.6, delta=0.5,
                          norm_layers=2, orders=2, dropout=0.2,
                          wd=0.0, hidden=256, lr=0.005)


# ===========================================================================
#  Model factory
# ===========================================================================
def build_model(name, in_dim, num_classes, N, cfg):
    h, do, nl = cfg["hidden"], cfg["dropout"], cfg["layers"]
    name = name.lower()
    if name == "pritam":
        return PRITAM(in_dim, h, num_classes, nl, do, jk=cfg.get("jk", True))
    if name == "sage":
        return SAGE(in_dim, h, num_classes, nl, do)
    if name == "linkx":
        return LINKX(in_dim, h, num_classes, N, do)
    if name == "gprgnn":
        return GPRGNN(in_dim, h, num_classes, dropout=do)
    if name == "acmgcn":
        return ACMGCN(in_dim, h, num_classes, do,
                      model_type=cfg.get("acm_type", "acmgcn"))
    if name == "h2gcn":
        return H2GCN(in_dim, h, num_classes, rounds=nl, dropout=do)
    if name == "glognn++":
        gp = cfg["glognn"]
        return GloGNNpp(in_dim, gp["hidden"], num_classes, N, gp["dropout"],
                        gp["alpha"], gp["beta"], gp["gamma"], gp["delta"],
                        gp["norm_layers"], gp["orders"],
                        use_double=gp.get("use_double", True))
    raise ValueError(f"Unknown model: {name}")


ALL_MODELS = ["pritam", "sage", "glognn++", "linkx", "acmgcn", "h2gcn", "gprgnn"]


# ===========================================================================
#  Datasets — Tolokers excluded; BINARY_AUC updated accordingly.
# ===========================================================================
BINARY_AUC = {"minesweeper", "questions"}   # Tolokers removed

DATASET_ALIASES = {
    "texas":          ("WebKB",            "Texas"),
    "wisconsin":      ("WebKB",            "Wisconsin"),
    "cornell":        ("WebKB",            "Cornell"),
    "actor":          ("Actor",            None),
    "chameleon":      ("WikipediaNetwork", "chameleon"),
    "squirrel":       ("WikipediaNetwork", "squirrel"),
    "roman-empire":   ("Hetero",           "Roman-empire"),
    "amazon-ratings": ("Hetero",           "Amazon-ratings"),
    "minesweeper":    ("Hetero",           "Minesweeper"),
    "questions":      ("Hetero",           "Questions"),
}

# Ordered large-first so the most expensive datasets run early
ALL_DATASETS = [
    "questions", "amazon-ratings", "roman-empire",
    "minesweeper", "actor", "squirrel", "chameleon",
    "wisconsin", "cornell", "texas",
]
BIG_DATASETS = {"questions", "amazon-ratings", "roman-empire", "minesweeper"}


def load_dataset(name, root="data"):
    import torch_geometric.transforms as T
    from torch_geometric.datasets import (
        WebKB, Actor, WikipediaNetwork, HeterophilousGraphDataset)

    kind, sub = DATASET_ALIASES[name]
    if kind == "WebKB":
        ds = WebKB(f"{root}/WebKB", sub, transform=T.NormalizeFeatures())
    elif kind == "Actor":
        ds = Actor(f"{root}/Actor", transform=T.NormalizeFeatures())
    elif kind == "WikipediaNetwork":
        ds = WikipediaNetwork(f"{root}/Wiki", sub, geom_gcn_preprocess=True,
                              transform=T.NormalizeFeatures())
    else:
        ds = HeterophilousGraphDataset(f"{root}/Hetero", sub)
    data = ds[0]
    return data, ds.num_features, int(data.y.max()) + 1, name in BINARY_AUC


def get_split(data, i):
    def col(m):
        return m[:, i] if m.dim() == 2 else m
    return col(data.train_mask), col(data.val_mask), col(data.test_mask)


def num_splits(data):
    m = data.train_mask
    return m.size(1) if m.dim() == 2 else 1


# ===========================================================================
#  Config — identical to original benchmark for all datasets.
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
    cfg["jk"]       = True
    cfg["acm_type"] = "acmgcn"
    if quick:
        cfg["epochs"], cfg["patience"] = 40, 20
    return cfg


def resolve_cfg(model, dataset, base, quick):
    """Baselines use their own faithful HPs; PRITAM stays fixed."""
    cfg = dict(base)
    if model == "glognn++":
        gp = dict(GLOGNN_HP.get(dataset, GLOGNN_HP_DEFAULT))
        cfg["glognn"]  = gp
        cfg["lr"], cfg["wd"] = gp["lr"], gp["wd"]
    return cfg


# ===========================================================================
#  Metrics — identical to original benchmark.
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
#  Train one (model × split × seed) — identical to original benchmark.
# ===========================================================================
def train_one(model_name, data, g, in_dim, num_classes, is_auc, cfg, device, seed):
    set_seed(seed)
    model = build_model(model_name, in_dim, num_classes, g.N, cfg).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])

    x, y       = data.x.to(device), data.y.to(device)
    tr, va, te = (m.to(device) for m in (data._tr, data._va, data._te))

    if is_auc:
        pos     = y[tr].float().mean().clamp(1e-4, 1 - 1e-4)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor([pos, 1 - pos], device=device))
    else:
        loss_fn = nn.CrossEntropyLoss()

    best_val, best_test, bad = -1, None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        opt.zero_grad()
        out  = model(x, g)
        loss = loss_fn(out[tr], y[tr])
        if model_name == "pritam" and cfg.get("aux_weight", 1e-3) > 0:
            loss = loss + cfg["aux_weight"] * model.last_aux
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

    return best_test, bool(getattr(model, "approx_2hop", False))


# ===========================================================================
#  Runner — identical to original benchmark (OOM fallback retained).
# ===========================================================================
def _mean_pm(cell):
    try:
        return float(str(cell).split("±")[0])
    except (ValueError, AttributeError):
        return np.nan


def _report(prim, acc, f1r, rt, models, total):
    os.makedirs("results", exist_ok=True)

    def save(rows, fname, title, add_avg=False):
        if not rows:
            return None
        df = pd.DataFrame(rows).set_index("dataset")
        df = df[[c for c in models if c in df.columns]]
        if add_avg:
            means = {c: np.nanmean([_mean_pm(v) for v in df[c]])
                     for c in df.columns}
            df.loc["AVERAGE"] = {c: f"{means[c]:.2f}" for c in df.columns}
        df.to_csv(f"results/{fname}")
        print(f"\n{title}\n{df.to_string()}")
        return df

    print(f"\n\n{'#'*72}\n RESULTS  (total wall-clock {total/60:.1f} min)\n{'#'*72}")
    dfp = save(prim, "primary_metric.csv",
               "PRIMARY  (AUC: minesweeper/questions; else Accuracy)  [mean±std %]",
               add_avg=True)
    save(acc, "accuracy.csv",        "ACCURACY [%]")
    save(f1r, "macro_f1.csv",        "MACRO-F1 [%]")
    save(rt,  "runtime_seconds.csv", "RUNTIME [s per dataset x model, all splits x seeds]")

    if dfp is not None:
        core  = dfp.drop(index="AVERAGE", errors="ignore").map(_mean_pm)
        ranks = core.rank(axis=1, ascending=False)
        summary = pd.DataFrame({
            "avg_primary_%": core.mean(axis=0).round(2),
            "mean_rank":     ranks.mean(axis=0).round(2),
        }).sort_values("mean_rank")
        print("\nOVERALL  (averaged over datasets & seeds; lower mean_rank = better)")
        print(summary.to_string())
        summary.to_csv("results/overall_summary.csv")

    print("\nCSVs -> ./results/  "
          "(primary_metric, accuracy, macro_f1, runtime_seconds, overall_summary)")


def run(datasets, models, device="cuda", quick=False, num_seeds=1, seed_start=0,
        glognn_fp32=True, hidden_big=None, root="data"):
    os.makedirs("results", exist_ok=True)
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available -> using CPU")
        device = "cpu"

    seeds = [seed_start + i for i in range(num_seeds)]
    prim, acc, f1r, rt = [], [], [], []
    grand = time.time()

    for dname in datasets:
        print(f"\n{'='*72}\nDATASET: {dname}\n{'='*72}")
        try:
            data, in_dim, num_classes, is_auc = load_dataset(dname, root)
        except Exception as e:
            print(f"  !! could not load {dname}: {e}")
            continue

        base = get_config(dname, quick)
        base["aux_weight"] = 1e-3
        if hidden_big and dname in BIG_DATASETS:
            base["hidden"] = min(base["hidden"], hidden_big)

        n_sp   = min(num_splits(data), 2 if quick else 10)
        metric = "AUC" if is_auc else "Acc"
        print(f"  nodes={data.num_nodes} feats={in_dim} classes={num_classes} "
              f"splits={n_sp} seeds={num_seeds} metric={metric} device={device}")

        graphs = {}

        def graph_on(dev):
            if dev not in graphs:
                graphs[dev] = Graph(data.edge_index, data.num_nodes, dev)
            return graphs[dev]

        gdev = graph_on(device)
        rp, ra, rf, rtt = ({"dataset": dname} for _ in range(4))

        for m in models:
            cfg = resolve_cfg(m, dname, base, quick)
            if m == "glognn++":
                cfg["glognn"]["use_double"] = not glognn_fp32
                if hidden_big and dname in BIG_DATASETS:
                    cfg["glognn"]["hidden"] = min(cfg["glognn"]["hidden"], hidden_big)

            def run_all(dev, graph):
                sc = {"primary": [], "acc": [], "f1": []}
                approx = False
                for seed in seeds:
                    for s in range(n_sp):
                        data._tr, data._va, data._te = get_split(data, s)
                        res, ap = train_one(m, data, graph, in_dim, num_classes,
                                            is_auc, cfg, dev, seed * 100 + s)
                        approx = approx or ap
                        for kk in sc:
                            sc[kk].append(res[kk])
                return sc, approx

            used_cpu = False
            t0 = time.time()
            try:
                sc, approx = run_all(device, gdev)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and device == "cuda":
                    torch.cuda.empty_cache()
                    gc.collect()
                    print(f"    {m}: CUDA OOM -> retrying on CPU")
                    try:
                        sc, approx = run_all("cpu", graph_on("cpu"))
                        used_cpu = True
                    except RuntimeError as e2:
                        print(f"    {m}: CPU retry failed ({str(e2)[:50]}) -> skip")
                        sc = None
                else:
                    print(f"    {m}: error ({str(e)[:60]}) -> skip")
                    sc = None
            secs = time.time() - t0

            if not sc or not sc["primary"]:
                rp[m] = ra[m] = rf[m] = "err"
                rtt[m] = f"{secs:.1f}"
                continue

            pm  = np.mean(sc["primary"]) * 100
            ps  = np.std(sc["primary"])  * 100
            am  = np.mean(sc["acc"])     * 100
            fm  = np.mean(sc["f1"])      * 100

            rp[m], ra[m], rf[m], rtt[m] = (
                f"{pm:.2f}±{ps:.2f}", f"{am:.2f}", f"{fm:.2f}", f"{secs:.1f}")

            tag  = "  <-- PRITAM" if m == "pritam" else ""
            note = "  [2hop~approx]"   if (m == "h2gcn" and approx) else ""
            note += "  [cpu-fallback]" if used_cpu else ""
            print(f"    {m:9s}  {metric} {pm:5.2f}±{ps:4.2f}  "
                  f"Acc {am:5.2f}  F1 {fm:5.2f}  ({secs:6.1f}s){tag}{note}")

        prim.append(rp); acc.append(ra); f1r.append(rf); rt.append(rtt)
        del gdev, graphs
        if device == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    _report(prim, acc, f1r, rt, models, time.time() - grand)


# ===========================================================================
#  Entry point
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="Heterophilic node-classification benchmark — "
                    "PRITAM (3-channel) vs faithful baselines")
    ap.add_argument("--datasets",    nargs="+", default=ALL_DATASETS,
                    choices=ALL_DATASETS, metavar="DS")
    ap.add_argument("--models",      nargs="+", default=ALL_MODELS,
                    choices=ALL_MODELS,   metavar="M")
    ap.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--num_seeds",   type=int, default=5)
    ap.add_argument("--seed_start",  type=int, default=0)
    ap.add_argument("--quick",       action="store_true",
                    help="Smoke test: 2 splits, 40 epochs")
    ap.add_argument("--glognn_fp32", action="store_true", default=True,
                    help="Run GloGNN++ in float32 (faster on GPU, near-identical results)")
    ap.add_argument("--hidden_big",  type=int, default=None,
                    help="Cap hidden dim on large datasets (OOM guard)")
    ap.add_argument("--root",        default="data",
                    help="Dataset root directory (default: ./data)")
    args = ap.parse_args()

    print(f"device      = {args.device}")
    print(f"models      = {args.models}")
    print(f"datasets    = {args.datasets}")
    print(f"seeds       = {args.num_seeds}  (start={args.seed_start})")
    print(f"quick       = {args.quick}")
    print(f"glognn_fp32 = {args.glognn_fp32}")
    print(f"hidden_big  = {args.hidden_big}")
    print(f"data_root   = {args.root}")
    if args.device == "cuda" and torch.cuda.is_available():
        print(f"GPU         = {torch.cuda.get_device_name(0)}")

    run(
        datasets    = args.datasets,
        models      = args.models,
        device      = args.device,
        quick       = args.quick,
        num_seeds   = args.num_seeds,
        seed_start  = args.seed_start,
        glognn_fp32 = args.glognn_fp32,
        hidden_big  = args.hidden_big,
        root        = args.root,
    )


if __name__ == "__main__":
    main()
