"""
aggregation.py — Token aggregation strategy and feature extraction.

Strategy:
  - Select the last N_LAYERS transformer layers (captures high-level semantics)
  - Pool by: mean over ALL real tokens (not just last token)
  - Concatenate selected layers → richer representation
  - Geometric features: layer-wise activation norms and inter-layer cosine drift
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Number of final transformer layers to concatenate.
N_LAYERS = 4


def aggregate(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Convert per-token hidden states into a single feature vector.

    Args:
        hidden_states:  Tensor of shape ``(n_layers, seq_len, hidden_dim)``.
                        Layer 0 is token embeddings; layer -1 is the last layer.
        attention_mask: 1-D tensor of shape ``(seq_len,)`` -- 1 for real tokens.

    Returns:
        1-D feature tensor of shape ``(N_LAYERS * hidden_dim,)``.
    """
    mask = attention_mask.bool()  # (seq_len,)

    # Select the last N_LAYERS layers (skip embedding layer at index 0)
    selected = hidden_states[-N_LAYERS:]  # (N_LAYERS, seq_len, hidden_dim)

    layer_vecs = []
    for layer in selected:
        real_tokens = layer[mask]          # (n_real, hidden_dim)
        vec = real_tokens.mean(dim=0)      # (hidden_dim,)
        layer_vecs.append(vec)

    feature = torch.cat(layer_vecs, dim=0)  # (N_LAYERS * hidden_dim,)
    return feature.float()


def extract_geometric_features(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract hand-crafted geometric/statistical features.

    Features:
      1. Layer-wise mean activation norm (one scalar per layer)
      2. Inter-layer cosine similarity (representation drift)
      3. Token variance in the last layer

    Args:
        hidden_states:  (n_layers, seq_len, hidden_dim)
        attention_mask: (seq_len,)

    Returns:
        1-D float tensor.
    """
    mask = attention_mask.bool()
    n_layers, seq_len, hidden_dim = hidden_states.shape

    features = []

    # 1. Layer-wise mean activation L2-norm
    for i in range(n_layers):
        layer = hidden_states[i]
        real  = layer[mask].float()
        norm  = real.norm(dim=-1).mean()
        features.append(norm)

    # 2. Inter-layer cosine drift
    for i in range(n_layers - 1):
        l1 = hidden_states[i][mask].float()
        l2 = hidden_states[i + 1][mask].float()
        cos = F.cosine_similarity(l1, l2, dim=-1)
        features.append(cos.mean())

    # 3. Token variance in the last layer
    last = hidden_states[-1][mask].float()
    if last.shape[0] > 1:
        var = last.var(dim=0).mean()
    else:
        var = torch.tensor(0.0)
    features.append(var)

    return torch.stack(features).float()


def aggregation_and_feature_extraction(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    use_geometric: bool = False,
) -> torch.Tensor:
    """Aggregate hidden states and optionally append geometric features."""
    agg_features = aggregate(hidden_states, attention_mask)

    if use_geometric:
        geo_features = extract_geometric_features(hidden_states, attention_mask)
        return torch.cat([agg_features, geo_features], dim=0)

    return agg_features