#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NRCH Round-2 Revision Toolkit:
  1. PyTorch Scheme A Patch (Individual-Caption Alignment for MS COCO, Eqs. 2-4, 14-16, 33, 35).
  2. Deterministic Split Indices Generator & Exporter for MS COCO, MIRFlickr-25K, and NUS-WIDE
     (Produces coco_splits.json, mirflickr25k_splits.json, nuswide_splits.json,
      splits_manifest.json, and split_indices.zip for MDPI Supplementary Materials / GitHub / Zenodo).
  3. Multi-seed (42, 123, 2024) Mean +/- Std Formatter and Self-Verification Suite.

Usage Examples:
  # Run built-in verification tests (PyTorch Scheme A loss, gradients, Q_err, & split invariants)
  python nrch_scheme_a_and_splits.py --mode test

  # Export deterministic split JSONs & split_indices.zip using default canonical 0-based indices
  python nrch_scheme_a_and_splits.py --mode export-splits --output-dir ./reproducibility_splits

  # Export splits bound to your actual canonical sample ID files (.json / .txt / .csv / .npy)
  python nrch_scheme_a_and_splits.py --mode export-splits \
      --output-dir ./reproducibility_splits \
      --coco-ids /path/to/coco_image_ids.json \
      --mirflickr-ids /path/to/mirflickr_valid_ids.txt \
      --nuswide-ids /path/to/nuswide_valid_ids.txt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Optional PyTorch import so split export works even on CPU-only machines without PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


# =============================================================================
# GLOBAL PROTOCOL CONSTANTS (Strictly aligned with Section 4.1.1 & 4.1.2)
# =============================================================================
DEFAULT_SPLIT_SEED: int = 42
EVAL_RUN_SEEDS: Tuple[int, int, int] = (42, 123, 2024)

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "coco": {
        "display_name": "MS COCO",
        "total_samples": 123_287,
        "num_query": 5_000,
        "num_database": 118_287,
        "num_train": 10_000,
        "num_classes": 80,
        "captions_per_image": 5,
        "protocol_notes": {
            "partition_level": "image-level prior to caption expansion",
            "train_parf_and_knn_text": "mean of 5 frozen CLIP caption embeddings per image",
            "train_auxiliary_single_modality_text": (
                "all 5 individual frozen CLIP caption embeddings supervised via W_t "
                "with 1/5 averaging (Scheme A, Eq. 15)"
            ),
            "i2t_database_texts": "all 5 captions per database image encoded individually (591,435 texts)",
            "t2i_query_caption_index": 0,
        },
    },
    "mirflickr25k": {
        "display_name": "MIRFlickr-25K",
        "total_samples": 20_015,
        "num_query": 2_000,
        "num_database": 18_015,
        "num_train": 10_000,
        "num_classes": 24,
        "captions_per_image": 1,
        "protocol_notes": {
            "partition_level": "valid image-text pair level",
            "text_representation": "all tags concatenated into one sequence and encoded by frozen CLIP",
        },
    },
    "nuswide": {
        "display_name": "NUS-WIDE",
        "total_samples": 195_834,
        "num_query": 2_100,
        "num_database": 193_734,
        "num_train": 10_500,
        "num_classes": 21,
        "captions_per_image": 1,
        "protocol_notes": {
            "partition_level": "valid image-text pair level (21 most frequent concepts)",
            "text_representation": "associated tag sequence encoded by frozen CLIP",
        },
    },
}


# =============================================================================
# PART 1: PYTORCH SCHEME A MODULE, LOSS PATCH & INFERENCE UTILITIES
# =============================================================================
if TORCH_AVAILABLE:

    def strict_sign(x: torch.Tensor) -> torch.Tensor:
        """
        Strict binarization into {-1, +1} without zero entries.
        Maps x >= 0 -> +1.0 and x < 0 -> -1.0, matching binary hash constraints.
        """
        return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))

    class PARFHashNet(nn.Module):
        """
        Pre-Alignment-Aware Residual Fusion (PARF) module with shared single-modality
        linear projection heads (W_v, W_t), matching Sections 3.3, 3.5.1, and 3.8.

        Trainable parameter count at d=512, K=64:
            W_v, W_t:   2 * (64 * 512)  =  65,536
            W_r^v,W_r^t:2 * (64 * 512)  =  65,536
            W_g^v,W_g^t:2 * (64 * 1024) = 131,072
            c_g^v,c_g^t:2 * 64          =     128
            Total                       = 262,272 (~0.26M, exact match with Table 6).
        """

        def __init__(
            self,
            feat_dim: int = 512,
            code_len: int = 64,
            gate_bias_init: float = -2.0,
        ) -> None:
            super().__init__()
            if feat_dim <= 0 or code_len <= 0:
                raise ValueError(
                    f"feat_dim and code_len must be positive, got ({feat_dim}, {code_len})."
                )
            self.feat_dim = feat_dim
            self.code_len = code_len

            # Modality-specific linear projections W_v, W_t in R^(K x d) (no bias, Eq. 2 & 33)
            self.W_v = nn.Linear(feat_dim, code_len, bias=False)
            self.W_t = nn.Linear(feat_dim, code_len, bias=False)

            # Cross-modal residual projections W_r^v, W_r^t in R^(K x d) (Eq. 3)
            self.W_r_v = nn.Linear(feat_dim, code_len, bias=False)
            self.W_r_t = nn.Linear(feat_dim, code_len, bias=False)

            # Adaptive gating layers W_g^v, W_g^t in R^(K x 2d) with biases c_g^v, c_g^t (Eq. 4)
            self.gate_v = nn.Linear(2 * feat_dim, code_len, bias=True)
            self.gate_t = nn.Linear(2 * feat_dim, code_len, bias=True)

            self._init_parameters(gate_bias_init)

        def _init_parameters(self, gate_bias_init: float) -> None:
            """Initialize weights with Xavier uniform and gate biases to -2.0 (Section 4.1.4)."""
            for layer in (self.W_v, self.W_t, self.W_r_v, self.W_r_t, self.gate_v, self.gate_t):
                nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(self.gate_v.bias, gate_bias_init)
            nn.init.constant_(self.gate_t.bias, gate_bias_init)

        def forward_parf(
            self, f_v: torch.Tensor, f_t_avg: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Paired PARF forward pass used ONLY during training (Phase A & Phase B).

            Args:
                f_v:     Frozen CLIP image features, shape (M, d).
                f_t_avg: Frozen CLIP image-level text features (averaged over L=5 captions on
                         MS COCO, or single tag embedding on L=1 datasets), shape (M, d).
            Returns:
                z_v, z_t: Continuous PARF representations, each shape (M, K).
            """
            if f_v.ndim != 2 or f_t_avg.ndim != 2 or f_v.shape != f_t_avg.shape:
                raise ValueError(
                    f"Expected 2D tensors of identical shape (M, d), got {f_v.shape} and {f_t_avg.shape}."
                )

            # Adaptive gates (Eq. 4)
            g_v = torch.sigmoid(self.gate_v(torch.cat([f_v, f_t_avg], dim=-1)))
            g_t = torch.sigmoid(self.gate_t(torch.cat([f_t_avg, f_v], dim=-1)))

            # Cross-modal residual corrections (Eq. 3)
            delta_v = self.W_r_v(f_t_avg)
            delta_t = self.W_r_t(f_v)

            # Gated residual fusion on top of modality-specific linear projections (Eq. 2)
            z_v = self.W_v(f_v) + g_v * delta_v
            z_t = self.W_t(f_t_avg) + g_t * delta_t
            return z_v, z_t

        def forward_single_modality(
            self, f_v: torch.Tensor, f_t_captions: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Scheme A auxiliary single-modality forward pass (Eq. 14).
            Reuses the exact linear projection heads W_v and W_t WITHOUT PARF.

            Args:
                f_v:          Frozen CLIP image features, shape (M, d).
                f_t_captions: Frozen CLIP individual caption features:
                              - shape (M, L, d) for multi-caption datasets (L=5 on MS COCO), OR
                              - shape (M, d)    for single-text datasets (L=1).
            Returns:
                z_tilde_v:     shape (M, K)
                z_tilde_t_all: shape (M, L, K) (L=1 when 2D input is passed)
            """
            if f_v.ndim != 2:
                raise ValueError(f"Expected f_v shape (M, d), got {f_v.shape}.")

            if f_t_captions.ndim == 2:
                f_t_3d = f_t_captions.unsqueeze(1)  # (M, 1, d)
            elif f_t_captions.ndim == 3:
                f_t_3d = f_t_captions  # (M, L, d)
            else:
                raise ValueError(
                    f"Expected f_t_captions of shape (M, d) or (M, L, d), got {f_t_captions.shape}."
                )

            if f_t_3d.shape[0] != f_v.shape[0] or f_t_3d.shape[2] != self.feat_dim:
                raise ValueError(
                    f"Shape mismatch: f_v={f_v.shape}, f_t_captions={f_t_captions.shape}, feat_dim={self.feat_dim}."
                )

            z_tilde_v = self.W_v(f_v)        # (M, K)
            z_tilde_t_all = self.W_t(f_t_3d)  # (M, L, K) via broadcasting on last dim
            return z_tilde_v, z_tilde_t_all

        @torch.no_grad()
        def encode_image_inference(
            self, f_v: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            PARF-free single-modality image inference (Section 3.8, Eq. 33).
            Returns (pre_sign_continuous z_tilde_v, binary_codes b_v in {-1, +1}^K).
            """
            z_tilde_v = self.W_v(f_v)
            b_v = strict_sign(z_tilde_v)
            return z_tilde_v, b_v

        @torch.no_grad()
        def encode_text_inference(
            self, f_t_individual: torch.Tensor
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            PARF-free single-modality text inference on individual captions (Section 3.8, Eq. 33).
            Matches the exact single-caption input distribution supervised by Scheme A Eq. (15).
            Returns (pre_sign_continuous z_tilde_t, binary_codes b_t in {-1, +1}^K).
            """
            z_tilde_t = self.W_t(f_t_individual)
            b_t = strict_sign(z_tilde_t)
            return z_tilde_t, b_t

        def count_trainable_params(self) -> int:
            """Return total number of trainable scalar parameters."""
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def compute_single_modality_loss_scheme_a(
        z_tilde_v: torch.Tensor,
        z_tilde_t_all: torch.Tensor,
        b_target: torch.Tensor,
        eta_v: float = 1.0,
        eta_t: float = 1.0,
        normalize_by_mk: bool = True,
    ) -> torch.Tensor:
        """
        DROP-IN PYTORCH PATCH FOR SCHEME A (Section 3.5.1, Eq. 15):

            L_single(Theta) = eta_v * ||Z_tilde^v - B||_F^2
                            + (eta_t / L) * sum_{l=1}^{L} ||Z_tilde^{t,(l)} - B||_F^2

        When normalize_by_mk=True (recommended and stated in Section 3.5.1), both branches
        are normalized by the exact same sample-bit count (M * K), preventing any factor-of-L
        modality weighting imbalance on MS COCO (L=5) while collapsing cleanly when L=1.

        Args:
            z_tilde_v:      (M, K) single-modality image projections F^v W_v^T.
            z_tilde_t_all:  (M, L, K) or (M, K) individual-caption text projections F^{t,(l)} W_t^T.
            b_target:       (M, K) fixed discrete binary targets B_M in {-1, +1}^{M x K}.
            eta_v:          Weight for image single-modality quantization (default 1.0).
            eta_t:          Weight for text single-modality quantization (default 1.0).
            normalize_by_mk: If True, divides squared Frobenius norms by M*K (i.e., MSE mean).
        Returns:
            Scalar differentiable loss tensor L_single.
        """
        if z_tilde_t_all.ndim == 2:
            z_tilde_t_all = z_tilde_t_all.unsqueeze(1)  # (M, 1, K)

        if z_tilde_v.shape != b_target.shape:
            raise ValueError(
                f"Shape mismatch: z_tilde_v={z_tilde_v.shape} vs b_target={b_target.shape}."
            )
        if z_tilde_t_all.shape[0] != b_target.shape[0] or z_tilde_t_all.shape[2] != b_target.shape[1]:
            raise ValueError(
                f"Shape mismatch: z_tilde_t_all={z_tilde_t_all.shape} vs b_target={b_target.shape}."
            )

        num_samples, num_captions, code_len = z_tilde_t_all.shape
        b_expanded = b_target.unsqueeze(1)  # (M, 1, K) broadcasts across L captions

        if normalize_by_mk:
            # Image loss: (1 / (M*K)) * ||Z_tilde^v - B||_F^2
            loss_v = F.mse_loss(z_tilde_v, b_target, reduction="mean")
            # Text loss: (1 / L) * sum_{l=1}^L (1 / (M*K)) * ||Z_tilde^{t,(l)} - B||_F^2
            #          = mean over (M, L, K)
            loss_t = ((z_tilde_t_all - b_expanded) ** 2).mean()
        else:
            # Unnormalized Frobenius norm version with exact 1/L caption averaging
            loss_v = ((z_tilde_v - b_target) ** 2).sum()
            loss_t = ((z_tilde_t_all - b_expanded) ** 2).sum() / float(num_captions)

        return eta_v * loss_v + eta_t * loss_t

    def compute_phase_a_quantization_block(
        model: PARFHashNet,
        f_v: torch.Tensor,
        f_t_captions: torch.Tensor,
        b_target: torch.Tensor,
        alpha_v: float = 1.0,
        alpha_t: float = 1.0,
        eta_v: float = 1.0,
        eta_t: float = 1.0,
        lambda_single: float = 0.5,
        normalize_by_mk: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Drop-in Phase A helper combining PARF quantization and Scheme A single-modality loss.

        How to integrate into your existing Phase A mini-batch training loop:
          1. Ensure your MS COCO DataLoader returns `f_t_captions` with shape `(batch_size, 5, 512)`
             (for MIRFlickr-25K / NUS-WIDE, shape `(batch_size, 512)` or `(batch_size, 1, 512)` works).
          2. Call `out = compute_phase_a_quantization_block(model, f_v, f_t_captions, b_batch, ...)`.
          3. Pass `out["z_v"], out["z_t"]` to your existing `L_SPD` and `L_ITBI^A` functions.
          4. Total Phase A loss:
                 loss_total = out["l_quant_parf"] + l_spd + l_itbi_a + lambda_single * out["l_single"]
        """
        # Form image-level averaged text feature solely for PARF (Eqs. 2-4)
        f_t_avg = f_t_captions.mean(dim=1) if f_t_captions.ndim == 3 else f_t_captions

        # 1. Paired PARF branch
        z_v, z_t = model.forward_parf(f_v, f_t_avg)
        if normalize_by_mk:
            l_quant_parf = alpha_v * F.mse_loss(z_v, b_target) + alpha_t * F.mse_loss(z_t, b_target)
        else:
            l_quant_parf = (
                alpha_v * ((z_v - b_target) ** 2).sum()
                + alpha_t * ((z_t - b_target) ** 2).sum()
            )

        # 2. Auxiliary single-modality branch on individual captions (Scheme A, Eqs. 14-15)
        z_tilde_v, z_tilde_t_all = model.forward_single_modality(f_v, f_t_captions)
        l_single = compute_single_modality_loss_scheme_a(
            z_tilde_v=z_tilde_v,
            z_tilde_t_all=z_tilde_t_all,
            b_target=b_target,
            eta_v=eta_v,
            eta_t=eta_t,
            normalize_by_mk=normalize_by_mk,
        )

        return {
            "z_v": z_v,
            "z_t": z_t,
            "z_tilde_v": z_tilde_v,
            "z_tilde_t_all": z_tilde_t_all,
            "l_quant_parf": l_quant_parf,
            "l_single": l_single,
            "l_quant_combined": l_quant_parf + lambda_single * l_single,
        }

    @torch.no_grad()
    def compute_quantization_error(
        z_tilde_test: torch.Tensor, ambiguous_threshold: float = 0.3
    ) -> Dict[str, float]:
        """
        Compute inference-time quantization error Q_err (Section 4.5, Eq. 35) and
        ambiguous-region mass (|z_k| < 0.3) for reporting in Section 4.5 / Figure 4.

            Q_err = (1 / (N_test * K)) * ||sgn(Z_tilde_test) - Z_tilde_test||_F^2
        """
        if z_tilde_test.ndim != 2:
            raise ValueError(f"Expected 2D tensor (N_test, K), got {z_tilde_test.shape}.")
        b_test = strict_sign(z_tilde_test)
        q_err = ((b_test - z_tilde_test) ** 2).mean().item()
        ambiguous_ratio = (z_tilde_test.abs() < ambiguous_threshold).float().mean().item()
        mean_abs_val = z_tilde_test.abs().mean().item()
        return {
            "Q_err": float(q_err),
            "ambiguous_ratio_lt_0.3": float(ambiguous_ratio),
            "mean_abs_pre_sign": float(mean_abs_val),
        }


# =============================================================================
# PART 2: MULTI-SEED METRIC FORMATTER (FOR TABLES 2-5 MEAN +/- STD)
# =============================================================================
def summarize_multi_seed_metrics(
    values: Sequence[float],
    as_percent: bool = True,
    decimals: int = 2,
    ddof: int = 1,
) -> Dict[str, Any]:
    """
    Compute mean and standard deviation across the three fixed random seeds (42, 123, 2024).

    Args:
        values:     Sequence of metric values (e.g., [0.8134, 0.8144, 0.8139] or percent values).
        as_percent: If True and max(values) <= 1.0, scales by 100 before formatting.
        decimals:   Decimal places for Table reporting (default 2, e.g., '81.39 +/- 0.05').
        ddof:       Delta degrees of freedom for std (1 = sample std, standard for 3 seeds).
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        raise ValueError("At least 2 runs are required to compute standard deviation.")
    if as_percent and float(np.max(arr)) <= 1.0:
        arr = arr * 100.0
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=ddof))
    formatted = f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"
    return {"mean": mean_val, "std": std_val, "formatted": formatted}


# =============================================================================
# PART 3: DETERMINISTIC SPLIT INDICES GENERATOR & EXPORTER (3 DATASETS)
# =============================================================================
def _sha256_of_ids(ids: Sequence[Union[int, str]]) -> str:
    """Compute a stable SHA-256 fingerprint of an ordered sequence of sample IDs."""
    payload = json.dumps(list(ids), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_canonical_ids(id_file: Path, expected_count: int) -> List[Union[int, str]]:
    """
    Load exact dataset sample IDs from .json, .txt, .csv, or .npy, validate uniqueness,
    and return a canonically sorted list.
    """
    if not id_file.exists():
        raise FileNotFoundError(f"Sample ID file not found: {id_file}")

    suffix = id_file.suffix.lower()
    raw_ids: List[Union[int, str]] = []

    try:
        if suffix == ".json":
            with id_file.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                # Support dict wrappers like {"ids": [...]} or {"image_ids": [...]}
                for key in ("ids", "image_ids", "sample_ids", "valid_ids"):
                    if key in data and isinstance(data[key], list):
                        data = data[key]
                        break
            if not isinstance(data, list):
                raise ValueError("JSON file must contain a list of sample IDs.")
            raw_ids = data
        elif suffix == ".npy":
            arr = np.load(id_file, allow_pickle=False)
            raw_ids = arr.tolist()
        elif suffix == ".csv":
            with id_file.open("r", encoding="utf-8") as f:
                reader = csv.reader(f)
                rows = [r[0].strip() for r in reader if r and r[0].strip()]
            # Drop header row if non-numeric while rest are numeric
            if len(rows) == expected_count + 1:
                rows = rows[1:]
            raw_ids = [int(x) if x.isdigit() else x for x in rows]
        else:
            # Plain text: one ID per line
            with id_file.open("r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            raw_ids = [int(x) if x.isdigit() else x for x in lines]
    except Exception as exc:
        raise RuntimeError(f"Failed to parse sample IDs from {id_file}: {exc}") from exc

    if len(raw_ids) != expected_count:
        raise ValueError(
            f"Expected {expected_count} IDs in {id_file}, but found {len(raw_ids)}."
        )
    if len(set(raw_ids)) != expected_count:
        raise ValueError(f"Duplicate sample IDs detected in {id_file}.")

    # Canonical sort ensures permutation invariance regardless of OS/filesystem order
    if all(isinstance(x, (int, np.integer)) for x in raw_ids):
        canonical_ids: List[Union[int, str]] = sorted(int(x) for x in raw_ids)
    else:
        canonical_ids = sorted(str(x) for x in raw_ids)
    return canonical_ids


def generate_deterministic_split(
    dataset_key: str,
    canonical_ids: Optional[Sequence[Union[int, str]]] = None,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> Dict[str, Any]:
    """
    Deterministically partition a benchmark dataset into strictly disjoint query & database
    sets, then sample the training set from the database (matching Section 4.1.1).

    Uses `numpy.random.RandomState(split_seed)` (MT19937), which is guaranteed by NumPy's
    legacy compatibility policy to produce identical permutations across NumPy versions.
    """
    if dataset_key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset_key}'. Choose from {list(DATASET_SPECS)}.")

    spec = DATASET_SPECS[dataset_key]
    n_total: int = spec["total_samples"]
    n_query: int = spec["num_query"]
    n_db: int = spec["num_database"]
    n_train: int = spec["num_train"]

    assert n_query + n_db == n_total, "Spec mismatch: num_query + num_database != total_samples"
    assert n_train <= n_db, "Spec mismatch: num_train > num_database"

    if canonical_ids is None:
        id_source = "canonical_0_based_indices"
        sorted_ids: List[Union[int, str]] = list(range(n_total))
    else:
        id_source = "external_canonical_sample_ids"
        if len(canonical_ids) != n_total or len(set(canonical_ids)) != n_total:
            raise ValueError(
                f"{dataset_key}: canonical_ids must contain exactly {n_total} unique items."
            )
        sorted_ids = (
            sorted(int(x) for x in canonical_ids)
            if all(isinstance(x, (int, np.integer)) for x in canonical_ids)
            else sorted(str(x) for x in canonical_ids)
        )

    # Deterministic permutation using legacy-stable MT19937 RandomState
    rng = np.random.RandomState(split_seed)
    perm_all = rng.permutation(n_total)

    # Partition 1: Disjoint Query and Retrieval Database
    query_pos = np.sort(perm_all[:n_query])
    db_pos = np.sort(perm_all[n_query:])

    # Partition 2: Training subset randomly sampled from the Retrieval Database
    train_local_perm = rng.permutation(n_db)
    train_pos = np.sort(db_pos[train_local_perm[:n_train]])

    query_ids = [sorted_ids[int(i)] for i in query_pos]
    database_ids = [sorted_ids[int(i)] for i in db_pos]
    train_ids = [sorted_ids[int(i)] for i in train_pos]

    # Strict integrity assertions (prevent any silent leakage or overlap)
    query_set = set(query_ids)
    db_set = set(database_ids)
    train_set = set(train_ids)
    assert len(query_set) == n_query, "Query set cardinality violation."
    assert len(db_set) == n_db, "Database set cardinality violation."
    assert len(train_set) == n_train, "Training set cardinality violation."
    assert query_set.isdisjoint(db_set), "LEAKAGE ERROR: Query and Database sets overlap!"
    assert train_set.issubset(db_set), "PROTOCOL ERROR: Training set is not a subset of Database!"
    assert query_set.isdisjoint(train_set), "LEAKAGE ERROR: Query and Training sets overlap!"

    return {
        "dataset": spec["display_name"],
        "dataset_key": dataset_key,
        "split_seed": split_seed,
        "rng_algorithm": "numpy.random.RandomState (MT19937)",
        "evaluation_run_seeds": list(EVAL_RUN_SEEDS),
        "id_source": id_source,
        "counts": {
            "total": n_total,
            "query": n_query,
            "database": n_db,
            "train": n_train,
        },
        "protocol_notes": spec["protocol_notes"],
        "sha256": {
            "query_ids": _sha256_of_ids(query_ids),
            "database_ids": _sha256_of_ids(database_ids),
            "train_ids": _sha256_of_ids(train_ids),
        },
        # Store exact canonically sorted IDs/indices for 100% reproducible lookup
        "query_ids": query_ids,
        "database_ids": database_ids,
        "train_ids": train_ids,
    }


def export_all_splits(
    output_dir: Union[str, Path],
    split_seed: int = DEFAULT_SPLIT_SEED,
    id_paths: Optional[Dict[str, Optional[Path]]] = None,
    make_zip: bool = True,
) -> Dict[str, Path]:
    """
    Generate and export split JSON files for MS COCO, MIRFlickr-25K, and NUS-WIDE,
    write a top-level manifest, and package everything into `split_indices.zip`.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    id_paths = id_paths or {}

    exported_files: Dict[str, Path] = {}
    manifest: Dict[str, Any] = {
        "title": "NRCH Exact Dataset Split Indices (MS COCO, MIRFlickr-25K, NUS-WIDE)",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split_seed": split_seed,
        "evaluation_run_seeds": list(EVAL_RUN_SEEDS),
        "rng_algorithm": "numpy.random.RandomState (MT19937)",
        "numpy_version": np.__version__,
        "datasets": {},
    }

    for key in ("coco", "mirflickr25k", "nuswide"):
        custom_id_path = id_paths.get(key)
        canonical_ids = (
            load_canonical_ids(custom_id_path, DATASET_SPECS[key]["total_samples"])
            if custom_id_path is not None
            else None
        )
        split_obj = generate_deterministic_split(
            dataset_key=key,
            canonical_ids=canonical_ids,
            split_seed=split_seed,
        )

        json_filename = f"{key}_splits.json"
        json_path = out_path / json_filename
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(split_obj, f, separators=(",", ":"), ensure_ascii=True)

        exported_files[key] = json_path
        manifest["datasets"][key] = {
            "file": json_filename,
            "display_name": split_obj["dataset"],
            "id_source": split_obj["id_source"],
            "counts": split_obj["counts"],
            "sha256": split_obj["sha256"],
        }

    manifest_path = out_path / "splits_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=True)
    exported_files["manifest"] = manifest_path

    if make_zip:
        zip_path = out_path / "split_indices.zip"
        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for key in ("coco", "mirflickr25k", "nuswide", "manifest"):
                file_path = exported_files[key]
                zf.write(file_path, arcname=file_path.name)
            # Also bundle this generator script so reviewers can inspect exact split logic
            current_script = Path(__file__).resolve()
            if current_script.exists():
                zf.write(current_script, arcname="nrch_scheme_a_and_splits.py")
        exported_files["zip"] = zip_path

    return exported_files


# =============================================================================
# PART 4: BUILT-IN SELF-VERIFICATION SUITE
# =============================================================================
def run_self_tests() -> None:
    """
    Verify all mathematical invariants of Scheme A (PyTorch) and dataset split exports.
    Raises AssertionError if any invariant fails.
    """
    print("=" * 72)
    print("Running NRCH Scheme A & Reproducibility Split Verification Suite")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # A. Verify Deterministic Split Generator & Strict Leakage Checks
    # -------------------------------------------------------------------------
    for key in ("coco", "mirflickr25k", "nuswide"):
        s1 = generate_deterministic_split(key, split_seed=42)
        s2 = generate_deterministic_split(key, split_seed=42)
        assert s1["sha256"] == s2["sha256"], f"Non-deterministic split detected for {key}!"
        print(
            f"[PASS] Split '{key}' deterministic & leakage-free | "
            f"total={s1['counts']['total']:,}, query={s1['counts']['query']:,}, "
            f"db={s1['counts']['database']:,}, train={s1['counts']['train']:,} | "
            f"train_sha256={s1['sha256']['train_ids'][:12]}..."
        )

    # Verify Multi-seed Mean +/- Std formatting
    ms_summary = summarize_multi_seed_metrics([0.8134, 0.8144, 0.8139], as_percent=True)
    assert ms_summary["formatted"] == "81.39 ± 0.05", f"Unexpected format: {ms_summary}"
    print(f"[PASS] Multi-seed formatter check: {ms_summary['formatted']}")

    # -------------------------------------------------------------------------
    # B. Verify PyTorch Scheme A Module, Exact Loss, Gradients & Q_err
    # -------------------------------------------------------------------------
    if not TORCH_AVAILABLE:
        print("[WARN] PyTorch is not installed in this Python environment; skipping PyTorch tests.")
        return

    torch.manual_seed(42)

    # Test 1: Trainable parameter count matches Table 6 (~0.26M at d=512, K=64)
    model = PARFHashNet(feat_dim=512, code_len=64, gate_bias_init=-2.0)
    n_params = model.count_trainable_params()
    assert n_params == 262_272, f"Expected 262,272 params, got {n_params}"
    print(f"[PASS] PARFHashNet trainable params (d=512, K=64): {n_params:,} (~{n_params / 1e6:.2f}M)")

    # Test 2: Exact equivalence between vectorized Scheme A loss (L=5) and explicit sum_{l=1}^5
    batch_size, num_captions, feat_dim, code_len = 16, 5, 512, 64
    f_v = torch.randn(batch_size, feat_dim)
    f_t_5 = torch.randn(batch_size, num_captions, feat_dim)
    b_target = strict_sign(torch.randn(batch_size, code_len))

    z_tilde_v, z_tilde_t_5 = model.forward_single_modality(f_v, f_t_5)
    loss_vec = compute_single_modality_loss_scheme_a(
        z_tilde_v, z_tilde_t_5, b_target, eta_v=1.0, eta_t=1.0, normalize_by_mk=True
    )

    # Explicit manual loop over l = 0..4
    manual_v = ((z_tilde_v - b_target) ** 2).mean()
    manual_t = sum(((z_tilde_t_5[:, l, :] - b_target) ** 2).mean() for l in range(num_captions)) / 5.0
    loss_manual = 1.0 * manual_v + 1.0 * manual_t
    assert torch.allclose(loss_vec, loss_manual, atol=1e-6), (
        f"Scheme A loss mismatch: vec={loss_vec.item()} vs manual={loss_manual.item()}"
    )
    print(f"[PASS] Scheme A L=5 loss exact match: {loss_vec.item():.6f}")

    # Test 3: Verify L=1 (2D input) reduces identically to standard single-text auxiliary loss
    f_t_1 = f_t_5[:, 0, :]
    z_tilde_v1, z_tilde_t1 = model.forward_single_modality(f_v, f_t_1)
    loss_l1 = compute_single_modality_loss_scheme_a(
        z_tilde_v1, z_tilde_t1, b_target, eta_v=1.0, eta_t=1.0, normalize_by_mk=True
    )
    loss_l1_ref = F.mse_loss(z_tilde_v1, b_target) + F.mse_loss(z_tilde_t1.squeeze(1), b_target)
    assert torch.allclose(loss_l1, loss_l1_ref, atol=1e-6), "L=1 reduction check failed!"
    print(f"[PASS] Scheme A L=1 reduction exact match: {loss_l1.item():.6f}")

    # Test 4: Verify L_single gradients update ONLY W_v and W_t (zero leak to PARF residual/gates)
    model.zero_grad()
    loss_vec.backward()
    assert model.W_v.weight.grad is not None and model.W_v.weight.grad.abs().sum() > 0
    assert model.W_t.weight.grad is not None and model.W_t.weight.grad.abs().sum() > 0
    for name in ("W_r_v", "W_r_t", "gate_v", "gate_t"):
        layer = getattr(model, name)
        assert layer.weight.grad is None, f"Unexpected gradient leak into {name} from L_single!"
    print("[PASS] Gradient isolation: L_single updates strictly W_v & W_t (zero PARF leak)")

    # Test 5: Full Phase A combined block backpropagates cleanly to ALL parameters
    model.zero_grad()
    out = compute_phase_a_quantization_block(
        model, f_v, f_t_5, b_target, lambda_single=0.5, normalize_by_mk=True
    )
    out["l_quant_combined"].backward()
    for p_name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), (
            f"Invalid gradient in {p_name} during combined Phase A step."
        )
    print(f"[PASS] Combined Phase A step finite gradients | loss={out['l_quant_combined'].item():.6f}")

    # Test 6: PARF-free single-modality inference & Q_err (including zero edge case)
    z_q_img, b_q_img = model.encode_image_inference(f_v)
    z_q_txt, b_q_txt = model.encode_text_inference(f_t_1)
    assert set(torch.unique(b_q_img).tolist()).issubset({-1.0, 1.0})
    assert set(torch.unique(b_q_txt).tolist()).issubset({-1.0, 1.0})
    assert torch.all(strict_sign(torch.zeros(4, 8)) == 1.0)
    q_stats = compute_quantization_error(z_q_txt)
    print(
        f"[PASS] PARF-free inference & Q_err check | "
        f"Q_err={q_stats['Q_err']:.4f}, ambiguous(|z|<0.3)={q_stats['ambiguous_ratio_lt_0.3']:.2%}"
    )
    print("=" * 72)
    print("All verification checks PASSED.")
    print("=" * 72)


# =============================================================================
# PART 5: CLI ENTRY POINT
# =============================================================================
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NRCH Scheme A PyTorch Patch & Deterministic 3-Dataset Split Exporter"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("test", "export-splits", "all"),
        default="all",
        help="Execution mode: 'test', 'export-splits', or 'all' (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./nrch_split_indices",
        help="Output directory for exported JSON split files and split_indices.zip.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help=f"Fixed random seed for dataset partitioning (default: {DEFAULT_SPLIT_SEED}).",
    )
    parser.add_argument(
        "--coco-ids",
        type=str,
        default=None,
        help="Optional path to MS COCO 123,287 canonical image IDs (.json/.txt/.csv/.npy).",
    )
    parser.add_argument(
        "--mirflickr-ids",
        type=str,
        default=None,
        help="Optional path to MIRFlickr-25K 20,015 valid sample IDs (.json/.txt/.csv/.npy).",
    )
    parser.add_argument(
        "--nuswide-ids",
        type=str,
        default=None,
        help="Optional path to NUS-WIDE 195,834 valid sample IDs (.json/.txt/.csv/.npy).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.mode in ("test", "all"):
            run_self_tests()

        if args.mode in ("export-splits", "all"):
            id_paths: Dict[str, Optional[Path]] = {
                "coco": Path(args.coco_ids) if args.coco_ids else None,
                "mirflickr25k": Path(args.mirflickr_ids) if args.mirflickr_ids else None,
                "nuswide": Path(args.nuswide_ids) if args.nuswide_ids else None,
            }
            exported = export_all_splits(
                output_dir=args.output_dir,
                split_seed=args.split_seed,
                id_paths=id_paths,
                make_zip=True,
            )
            print("\nExported reproducibility artifacts:")
            for label, path in exported.items():
                size_kb = path.stat().st_size / 1024.0
                print(f"  - {label:14s}: {path.resolve()} ({size_kb:,.1f} KB)")
            print(
                "\nTip: Upload 'split_indices.zip' directly to MDPI Supplementary Materials "
                "and mirror it in your GitHub/Zenodo repository."
            )
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())