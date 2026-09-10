"""
pritam.py
==============================================================================
Standalone PRITAM model (3-channel: ego + lowpass + modularity).

Note on Inputs:
The forward passes of these modules expect a graph object `g` with the 
following precomputed attributes as PyTorch tensors:
    - g.A      : Unnormalized adjacency matrix (sparse)
    - g.A_norm : Symmetrically normalized adjacency matrix without self loops (sparse)
    - g.deg    : Node degrees (dense, 1D tensor)
    - g.two_m  : Sum of all node degrees (scalar)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def spmm(A, X):
    return torch.sparse.mm(A, X)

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