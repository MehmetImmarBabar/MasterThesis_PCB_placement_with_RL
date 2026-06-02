"""
graph_converter.py
==================
Converts the PCB placement environment's networkx graph to tensor format
for GCN processing within the PPO policy.

Provides:
  - build_node_features(env) → np.ndarray (N, NODE_FEAT_DIM)
  - build_adj_norm(env)      → np.ndarray (N, N)
  - build_tensors(env)       → tuple[Tensor, Tensor]

No PyTorch Geometric dependency — uses plain PyTorch and NumPy.
The adjacency is the symmetric normalised form  Â = D^{-½}(A+I)D^{-½}
that Kipf & Welling (2017) use for spectral graph convolution.

Node feature layout (NODE_FEAT_DIM = 11):
  0  is_connector   — footprint is an edge connector
  1  is_ic          — large IC (U prefix or IC-class footprint)
  2  is_sw_loop     — member of the switching loop group
  3  is_input_side  — connected to VIN / input rail
  4  is_output_side — connected to VOUT / output rail
  5  area_ratio     — (w × h) / board_area          ∈ [0, 1]
  6  degree_ratio   — graph degree / max_degree      ∈ [0, 1]
  7  width_norm     — component width / board_width  ∈ [0, 1]
  8  height_norm    — component height / board_height∈ [0, 1]
  9  gnd_pads_norm  — GND pad count / max_gnd_pads   ∈ [0, 1]
 10  net_count_norm — net count / max_net_count       ∈ [0, 1]
"""

from __future__ import annotations

import numpy as np
import torch

NODE_FEAT_DIM: int = 11


def build_node_features(env) -> np.ndarray:
    """
    Return (N, NODE_FEAT_DIM) float32 node feature matrix.

    Parameters
    ----------
    env : PCBPlacementEnv (or subclass)
        Fully initialised environment; uses env.components ordering so the
        row index matches the component index used in the observation.
    """
    refs = list(env.components)
    N = len(refs)
    X = np.zeros((N, NODE_FEAT_DIM), dtype=np.float32)

    board_area = max(env.board_w * env.board_h, 1e-6)
    max_degree = max((env.G.degree(r) for r in refs), default=1)
    gnd_pads   = [env.G.nodes[r].get("gnd_pads",   0) for r in refs]
    net_counts = [env.G.nodes[r].get("net_count",   1) for r in refs]
    max_gnd    = max(max(gnd_pads),   1)
    max_net    = max(max(net_counts), 1)

    for i, ref in enumerate(refs):
        w, h = env.sizes.get(ref, (1.0, 1.0))
        X[i, 0]  = 1.0 if ref in env.connector_refs else 0.0
        X[i, 1]  = 1.0 if ref in env.ic_refs        else 0.0
        X[i, 2]  = 1.0 if ref in env.sw_loop        else 0.0
        X[i, 3]  = 1.0 if ref in env.input_refs     else 0.0
        X[i, 4]  = 1.0 if ref in env.output_refs    else 0.0
        X[i, 5]  = min((w * h) / board_area, 1.0)
        X[i, 6]  = env.G.degree(ref) / max(max_degree, 1)
        X[i, 7]  = min(w / max(env.board_w, 1e-6), 1.0)
        X[i, 8]  = min(h / max(env.board_h, 1e-6), 1.0)
        X[i, 9]  = gnd_pads[i]   / max_gnd
        X[i, 10] = net_counts[i] / max_net

    return X


def build_adj_norm(env) -> np.ndarray:
    """
    Return (N, N) symmetric normalised adjacency  Â = D^{-½}(A+I)D^{-½}.

    Net weights from the netlist graph are incorporated so high-weight nets
    (VIN, VOUT, SW) contribute proportionally more to GCN message passing.
    Self-loops (A + I) prevent vanishing features for isolated nodes.
    """
    refs = list(env.components)
    N    = len(refs)
    idx  = {ref: i for i, ref in enumerate(refs)}

    A = np.zeros((N, N), dtype=np.float32)
    for ref in refs:
        i = idx[ref]
        for nbr in env.G.neighbors(ref):
            if nbr not in idx:
                continue
            j = idx[nbr]
            w = float(env.G[ref][nbr].get("weight", 1.0))
            A[i, j] += w
            A[j, i] += w

    A += np.eye(N, dtype=np.float32)                   # self-loops
    deg        = A.sum(axis=1).clip(min=1e-6)
    D_inv_sqrt = np.diag(deg ** -0.5)
    return (D_inv_sqrt @ A @ D_inv_sqrt).astype(np.float32)


def build_tensors(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (node_feats, adj_norm) as CPU float32 tensors."""
    return (
        torch.from_numpy(build_node_features(env)),
        torch.from_numpy(build_adj_norm(env)),
    )
