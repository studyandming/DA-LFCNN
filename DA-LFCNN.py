# One-click runnable .py (TXT data) — Stratified K-Fold CV
#
# Explain:
# - Stratified K-fold cross-validation (recommended for small N=360)
# - For each fold:
#     train/val split happens INSIDE the training portion only
#     best checkpoint selected ONLY by val metric (val_loss or val_acc)
#     test evaluated ONCE on the held-out fold
# - Reports mean ± std over folds (and optionally over training seeds per fold)
#
# Data format:
#   DATA_TXT  : concatenated trials, total rows = N * 4608, columns = 8 channels
#   LABELS_TXT: N lines of 0/1
#
# Requirements: pip install numpy torch

import os
import math
import random
import argparse
from datetime import datetime
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# 1) INPUT PATHS
# ============================================================
DATA_TXT = r""
LABELS_TXT = r""  # labels file


# ============================================================
# 2) EXPERIMENT CONFIG
# ============================================================
# K-fold config
N_FOLDS = 5
KFOLD_SEED = 0  # controls stratified fold assignment

# Training randomness seeds
# If you want just CV : [x]

TRAIN_SEEDS: List[int] = [288]

# Inner train/val split inside training portion of each fold
INNER_VAL_RATIO = 0.2          # e.g., 0.20 => train:0.80, val:0.20 within the fold's training set
INNER_SPLIT_SEED_OFFSET = 1000  # per fold seed = KFOLD_SEED + offset + fold_id

# Best checkpoint selection metric
BEST_METRIC = "val_loss"
EARLY_STOP_PATIENCE = 80

# Preprocessing
USE_BASELINE_CORRECTION = False
USE_ZSCORE = True
AMP_SCALE = 1.0

# Notch filter (power line)
USE_NOTCH_FILTER = True
NOTCH_FREQ_HZ = 50.0          # mains frequency
NOTCH_WIDTH_HZ = 2.0          # total width, e.g. 2.0 => 49~51 Hz
NOTCH_HARMONICS = 1           # 1=>only 50; 3=>50/100/150

# Bandpass filter
USE_BANDPASS_FILTER = False   # set True to enable
BANDPASS_LOW_HZ = 1.0         # low cutoff (Hz)
BANDPASS_HIGH_HZ = 50.0       # high cutoff (Hz)



# Task segment
FS = 512
TRIAL_LEN = 4608
TASK_START_S = 3
TASK_END_S = 9
TASK_LEN = int(round((TASK_END_S - TASK_START_S) * FS))  # 3072

# Baseline segment
BASELINE_START_S = 0
BASELINE_END_S = 3
BASELINE_MODE = "subtract_mean"

# Train-only sliding-window augmentation (recommended)
USE_SLIDING_WINDOW_AUG = True
AUG_WINDOW_S = 6.0
AUG_STEP_S = 0.25
AUG_RANDOM_JITTER_S = 0.1
AUG_PAD_MODE = "reflect"

# Training
EPOCHS = 400
BATCH_SIZE = 100
LR = 5e-4
WEIGHT_DECAY = 3e-4
GRAD_CLIP_NORM = 1.0

# Debug: set True to print optimizer weight_decay each fold/seed
DEBUG_OPTIM = False


# LR scheduler (val loss)
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 25
MIN_LR = 1e-6

# Model
K_COMPONENTS = 6
N_FILTERS = 8
KERNEL_SIZE = 63          # odd kernel (cleaner padding)
DROPOUT = 0.25
HIDDEN = 64

# Optional class weighting (auto from train split)
USE_CLASS_WEIGHT = False

# EMA (default off based on your experiments)
USE_EMA = False
EMA_DECAY = 0.995
EMA_WARMUP_EPOCHS = 1
EVAL_WITH_EMA = True       # only applies when USE_EMA=True

# Logging
RESULTS_TXT = ""

# Ablation switch: "rad" / "tan" / "concat" / "gate" / "scalar_gate" / "se_attn"
MODEL_MODE = "gate"


# -----------------------
# Reproducibility
# -----------------------
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -----------------------
# Data utils
# -----------------------
def _class_balance(y: np.ndarray) -> Dict[int, int]:
    vals, cnts = np.unique(y, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnts)}


def ensure_nct(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {x.shape}")
    if x.shape[-1] == 8:  # (N,T,C)
        x = np.transpose(x, (0, 2, 1))  # (N,C,T)
    return x


def load_trials_from_txt(
    data_txt_path: str,
    labels_txt_path: str,
    n_channels: int = 8,
    trial_len: int = 4608,
) -> Tuple[np.ndarray, np.ndarray]:
    if not os.path.isfile(data_txt_path):
        raise FileNotFoundError(f"DATA_TXT not found: {data_txt_path}")
    if not os.path.isfile(labels_txt_path):
        raise FileNotFoundError(f"LABELS_TXT not found: {labels_txt_path}")

    try:
        data = np.loadtxt(data_txt_path)
    except Exception:
        data = np.loadtxt(data_txt_path, delimiter=",")

    if data.ndim != 2:
        raise ValueError(f"Data must be 2D array, got shape {data.shape}")
    if data.shape[1] != n_channels:
        raise ValueError(f"Expected {n_channels} columns, got shape {data.shape}")

    total_rows = data.shape[0]
    if total_rows % trial_len != 0:
        raise ValueError(f"Total rows {total_rows} not divisible by trial_len={trial_len}")

    n_trials = total_rows // trial_len
    X = data.reshape(n_trials, trial_len, n_channels)  # (N,4608,8)

    y = np.loadtxt(labels_txt_path).astype(np.int64).reshape(-1)
    if len(y) != n_trials:
        raise ValueError(f"Labels length {len(y)} != n_trials {n_trials}")
    if not np.all(np.isin(y, [0, 1])):
        bad = np.unique(y[~np.isin(y, [0, 1])])
        raise ValueError(f"Labels must be 0/1 only. Found: {bad}")

    return X, y


def crop_seconds(x_nct: np.ndarray, fs: int, start_s: float, end_s: float) -> np.ndarray:
    start = int(round(start_s * fs))
    end = int(round(end_s * fs))
    if x_nct.shape[-1] < end:
        raise ValueError(f"T={x_nct.shape[-1]} < required end={end}")
    return x_nct[:, :, start:end]


def build_results_path(model_mode: str) -> str:
    if RESULTS_TXT:
        root, ext = os.path.splitext(RESULTS_TXT)
        return f"{root}_{model_mode}{ext or '.txt'}"
    return f"results_v7_kfold_{model_mode}.txt"


def baseline_correct_task_segment(
    x_full_nct: np.ndarray,
    fs: int,
    task_start_s: float,
    task_end_s: float,
    baseline_start_s: float,
    baseline_end_s: float,
    mode: str = "subtract_mean",
) -> np.ndarray:
    baseline = crop_seconds(x_full_nct, fs, baseline_start_s, baseline_end_s)
    task = crop_seconds(x_full_nct, fs, task_start_s, task_end_s)
    if mode == "subtract_mean":
        b_mean = baseline.mean(axis=-1, keepdims=True)
        return task - b_mean
    raise ValueError(f"Unknown BASELINE_MODE: {mode}")


def zscore_trial_channel(x_nct: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = x_nct.mean(axis=-1, keepdims=True)
    std = x_nct.std(axis=-1, keepdims=True)
    return (x_nct - mean) / (std + eps)




def bandpass_filter_fft(
    x_nct: np.ndarray,
    fs: int,
    low_hz: float = 1.0,
    high_hz: float = 40.0,
) -> np.ndarray:
    """
    FFT-based bandpass filter using a hard frequency mask (no SciPy dependency).
    Keeps frequencies in [low_hz, high_hz] and removes the rest.
    Works for x shape (N, C, T).
    """
    x = np.asarray(x_nct, dtype=np.float32)
    T = x.shape[-1]

    nyq = float(fs) / 2.0
    low = max(0.0, float(low_hz))
    high = min(nyq, float(high_hz))

    if high <= 0.0:
        return np.zeros_like(x, dtype=np.float32)

    if low >= high:
        # Degenerate band: return unchanged to avoid silent empty signal
        return x.astype(np.float32)

    X = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(T, d=1.0 / float(fs))

    keep = (freqs >= low) & (freqs <= high)
    X = X * keep[np.newaxis, np.newaxis, :]

    y = np.fft.irfft(X, n=T, axis=-1)
    return y.astype(np.float32)


def notch_filter_fft(
    x_nct: np.ndarray,
    fs: int,
    f0: float = 50.0,
    width_hz: float = 2.0,
    harmonics: int = 3,
) -> np.ndarray:
    """
    FFT-based notch filter: removes a narrow band around f0 (and its harmonics).
    This avoids extra dependencies (e.g., SciPy) and works for shape (N, C, T).
    """
    x = np.asarray(x_nct, dtype=np.float32)
    T = x.shape[-1]

    X = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(T, d=1.0 / float(fs))

    half = float(width_hz) / 2.0
    mask = np.ones(freqs.shape, dtype=np.float32)

    for h in range(1, int(harmonics) + 1):
        fh = float(f0) * h
        if fh >= float(fs) / 2.0:
            break
        band = (freqs >= (fh - half)) & (freqs <= (fh + half))
        mask[band] = 0.0

    X = X * mask[np.newaxis, np.newaxis, :]
    y = np.fft.irfft(X, n=T, axis=-1)
    return y.astype(np.float32)


def pad_or_crop_to_len(x_ct: np.ndarray, target_len: int, mode: str = "reflect") -> np.ndarray:
    c, t = x_ct.shape
    if t == target_len:
        return x_ct
    if t > target_len:
        start = (t - target_len) // 2
        return x_ct[:, start:start + target_len]
    pad_total = target_len - t
    left = pad_total // 2
    right = pad_total - left
    if mode == "reflect":
        return np.pad(x_ct, ((0, 0), (left, right)), mode="reflect")
    if mode == "zero":
        return np.pad(x_ct, ((0, 0), (left, right)), mode="constant", constant_values=0.0)
    raise ValueError(f"Unknown pad mode: {mode}")


def stratified_kfold_indices(y: np.ndarray, n_folds: int, seed: int) -> List[np.ndarray]:
    """Return list of test indices for each fold (stratified)."""
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    fold_bins: List[List[int]] = [[] for _ in range(n_folds)]

    for c in classes:
        idx_c = np.where(y == c)[0].tolist()
        rng.shuffle(idx_c)
        # distribute round-robin to folds
        for i, idx in enumerate(idx_c):
            fold_bins[i % n_folds].append(idx)

    # convert to arrays and shuffle within fold
    fold_tests = []
    for f in range(n_folds):
        arr = np.array(fold_bins[f], dtype=np.int64)
        rng.shuffle(arr)
        fold_tests.append(arr)
    return fold_tests


def stratified_train_val_split(y: np.ndarray, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Split indices into train/val (stratified)."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("INNER_VAL_RATIO must be in (0,1).")
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    tr_idx, va_idx = [], []
    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        n_c = len(idx_c)
        n_va = int(math.floor(n_c * val_ratio))
        va = idx_c[:n_va]
        tr = idx_c[n_va:]
        tr_idx.append(tr)
        va_idx.append(va)
    tr = np.concatenate(tr_idx) if tr_idx else np.array([], dtype=np.int64)
    va = np.concatenate(va_idx) if va_idx else np.array([], dtype=np.int64)
    rng.shuffle(tr); rng.shuffle(va)
    return tr, va


# -----------------------
# Datasets
# -----------------------
class MEGDataset(Dataset):
    def __init__(self, x_nct: np.ndarray, y: np.ndarray):
        self.x = torch.tensor(x_nct, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class TaskSlidingAugDataset(Dataset):
    """Train-only sliding-window augmentation within task segment (N,C,TASK_LEN)."""
    def __init__(
        self,
        x_task_nct: np.ndarray,
        y: np.ndarray,
        fs: int,
        aug_window_s: float,
        aug_step_s: float,
        jitter_s: float,
        target_len: int,
        pad_mode: str = "reflect",
        use_zscore: bool = True,
    ):
        self.x = x_task_nct
        self.y = y
        self.fs = fs
        self.use_zscore = use_zscore
        self.pad_mode = pad_mode
        self.target_len = target_len

        self.win_len = int(round(aug_window_s * fs))
        if self.win_len <= 0 or self.win_len > target_len:
            raise ValueError(f"AUG_WINDOW_S must be in (0, {target_len/fs}] seconds.")

        max_start = target_len - self.win_len
        step = max(1, int(round(aug_step_s * fs)))
        starts = list(range(0, max_start + 1, step))
        if len(starts) == 0:
            starts = [0]
        self.starts = np.array(starts, dtype=np.int64)
        self.mult = len(self.starts)
        self.jitter = float(jitter_s)

    def __len__(self):
        return self.x.shape[0] * self.mult

    def __getitem__(self, idx):
        trial_idx = idx // self.mult
        win_idx = idx % self.mult
        x_ct = self.x[trial_idx]  # (C,T)
        y = int(self.y[trial_idx])

        jitter = 0
        if self.jitter > 0:
            jitter = int(round(np.random.uniform(-self.jitter, self.jitter) * self.fs))

        start = int(self.starts[win_idx]) + jitter
        start = max(0, min(start, self.target_len - self.win_len))
        end = start + self.win_len

        x_win = x_ct[:, start:end]
        x_out = pad_or_crop_to_len(x_win, self.target_len, mode=self.pad_mode)

        if self.use_zscore:
            m = x_out.mean(axis=-1, keepdims=True)
            s = x_out.std(axis=-1, keepdims=True)
            x_out = (x_out - m) / (s + 1e-6)

        return torch.tensor(x_out, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# -----------------------
# Model
# -----------------------
class SpatialProjection(nn.Module):
    def __init__(self, in_ch: int, k_components: int):
        super().__init__()
        self.proj = nn.Conv1d(in_channels=in_ch, out_channels=k_components, kernel_size=1, bias=False)

    def forward(self, x):
        return self.proj(x)


class TemporalBlock(nn.Module):
    def __init__(self, k_components: int, n_filters: int, kernel_size: int, dropout: float):
        super().__init__()
        self.dw = nn.Conv1d(
            in_channels=k_components,
            out_channels=k_components * n_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=k_components,
            bias=False
        )
        self.bn = nn.BatchNorm1d(k_components * n_filters)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dw(x)
        x = self.bn(x)
        x = F.elu(x)
        x = x.mean(dim=-1)
        x = self.drop(x)
        return x


class LFBranch(nn.Module):
    def __init__(self, in_ch: int, k_components: int, n_filters: int, kernel_size: int, dropout: float):
        super().__init__()
        self.spatial = SpatialProjection(in_ch=in_ch, k_components=k_components)
        self.temporal = TemporalBlock(k_components, n_filters, kernel_size, dropout)
        self.out_dim = k_components * n_filters

    def forward(self, x):
        s = self.spatial(x)
        z = self.temporal(s)
        return z, s


class TwoBranchLFNetVectorGate(nn.Module):
    def __init__(self, k_components: int, n_filters: int, kernel_size: int, dropout: float, hidden: int):
        super().__init__()
        self.rad_idx = torch.tensor([0, 2, 4, 6], dtype=torch.long)
        self.tan_idx = torch.tensor([1, 3, 5, 7], dtype=torch.long)

        self.rad_branch = LFBranch(4, k_components, n_filters, kernel_size, dropout)
        self.tan_branch = LFBranch(4, k_components, n_filters, kernel_size, dropout)

        feat_dim = self.rad_branch.out_dim
        self.gate = nn.Sequential(
            nn.Linear(feat_dim * 2, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, feat_dim)
        )
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2)
        )

    def forward(self, x):
        device = x.device
        xr = x.index_select(1, self.rad_idx.to(device))
        xt = x.index_select(1, self.tan_idx.to(device))
        zr, _ = self.rad_branch(xr)
        zt, _ = self.tan_branch(xt)
        alpha = torch.sigmoid(self.gate(torch.cat([zr, zt], dim=-1)))
        z = alpha * zr + (1.0 - alpha) * zt
        logits = self.classifier(z)
        return logits, alpha


class DALFNetAblation(nn.Module):
    """Unified model for ablations: rad-only / tan-only / concat / gate.

    Note: To keep the rest of the training/eval code unchanged, forward() always
    returns (logits, alpha). For non-gate modes, alpha is a (B,1) NaN placeholder.
    """
    def __init__(self, k_components: int, n_filters: int, kernel_size: int, dropout: float, hidden: int, mode: str):
        super().__init__()
        if mode not in ["rad", "tan", "concat", "gate", "scalar_gate", "se_attn"]:
            raise ValueError(f"MODEL_MODE must be one of ['rad','tan','concat','gate','scalar_gate','se_attn'], got: {mode}")
        self.mode = mode

        self.rad_idx = torch.tensor([0, 2, 4, 6], dtype=torch.long)
        self.tan_idx = torch.tensor([1, 3, 5, 7], dtype=torch.long)

        self.rad_branch = LFBranch(4, k_components, n_filters, kernel_size, dropout)
        self.tan_branch = LFBranch(4, k_components, n_filters, kernel_size, dropout)

        feat_dim = self.rad_branch.out_dim  # = k_components * n_filters

        # fusion heads (only for adaptive fusion modes)
        if self.mode == "gate":
            # feature-wise vector gate (B,feat_dim)
            self.gate = nn.Sequential(
                nn.Linear(feat_dim * 2, hidden),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, feat_dim),
            )
            self.scalar_gate = None
            self.se_attn = None
        elif self.mode == "scalar_gate":
            # global scalar gate (B,1)
            self.gate = None
            self.scalar_gate = nn.Sequential(
                nn.Linear(feat_dim * 2, hidden),
                nn.ELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 1),
            )
            self.se_attn = None
        elif self.mode == "se_attn":
            # SE/FiLM-style cross-branch reweighting: a = sigmoid(W z_r), z = a ⊙ z_t
            self.gate = None
            self.scalar_gate = None
            self.se_attn = nn.Linear(feat_dim, feat_dim, bias=True)
        else:
            self.gate = None
            self.scalar_gate = None
            self.se_attn = None
        # classifier input dim
        in_dim = feat_dim * 2 if self.mode == "concat" else feat_dim
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):
        device = x.device
        xr = x.index_select(1, self.rad_idx.to(device))
        xt = x.index_select(1, self.tan_idx.to(device))

        zr, _ = self.rad_branch(xr)  # (B, feat_dim)
        zt, _ = self.tan_branch(xt)  # (B, feat_dim)

        if self.mode == "rad":
            z = zr
            alpha = torch.full((x.size(0), 1), float("nan"), device=device)
        elif self.mode == "tan":
            z = zt
            alpha = torch.full((x.size(0), 1), float("nan"), device=device)
        elif self.mode == "concat":
            z = torch.cat([zr, zt], dim=-1)  # (B, 2*feat_dim)
            alpha = torch.full((x.size(0), 1), float("nan"), device=device)
        elif self.mode == "scalar_gate":
            g = torch.sigmoid(self.scalar_gate(torch.cat([zr, zt], dim=-1)))  # (B,1)
            z = g * zr + (1.0 - g) * zt
            alpha = g  # keep alpha as (B,1) for logging
        elif self.mode == "se_attn":
            a = torch.sigmoid(self.se_attn(zr))  # (B,feat_dim) conditioned on radial
            z = a * zt
            alpha = a  # log a as alpha-like attribution (feature-wise)
        else:  # gate
            alpha = torch.sigmoid(self.gate(torch.cat([zr, zt], dim=-1)))  # (B, feat_dim)
            z = alpha * zr + (1.0 - alpha) * zt
        logits = self.classifier(z)
        return logits, alpha


# -----------------------
# EMA helper (optional)
# -----------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self._init_shadow(model)

    def _init_shadow(self, model: nn.Module):
        for name, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=(1.0 - self.decay))

    def apply_to(self, model: nn.Module):
        self.backup = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[name] = p.detach().clone()
            p.data.copy_(self.shadow[name].data)

    def restore(self, model: nn.Module):
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.backup[name].data)
        self.backup = {}


# -----------------------
# Train / Eval
# -----------------------
def acc_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == y).float().mean().item()


def make_class_weight(y_train: np.ndarray, device: str) -> Optional[torch.Tensor]:
    if not USE_CLASS_WEIGHT:
        return None
    pos = int((y_train == 1).sum())
    neg = int((y_train == 0).sum())
    if pos == 0 or neg == 0:
        return None
    w0 = (pos + neg) / (2.0 * neg)
    w1 = (pos + neg) / (2.0 * pos)
    return torch.tensor([w0, w1], device=device, dtype=torch.float32)


def train_epoch(model, loader, optim, device, class_weight: Optional[torch.Tensor], ema: Optional[EMA], epoch: int):
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits, y, weight=class_weight)
        loss.backward()
        if GRAD_CLIP_NORM and GRAD_CLIP_NORM > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optim.step()
        if ema is not None and epoch > EMA_WARMUP_EPOCHS:
            ema.update(model)


@torch.no_grad()
def eval_epoch(model, loader, device, class_weight: Optional[torch.Tensor], ema: Optional[EMA]):
    if ema is not None and EVAL_WITH_EMA:
        ema.apply_to(model)
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    alphas = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, alpha = model(x)
        loss = F.cross_entropy(logits, y, weight=class_weight)
        total_loss += loss.item() * x.size(0)
        total_acc += acc_from_logits(logits, y) * x.size(0)
        alphas.append(alpha.detach().cpu().numpy())
    n = len(loader.dataset)
    a = np.concatenate(alphas, axis=0) if alphas else np.array([np.nan], dtype=np.float32)
    if ema is not None and EVAL_WITH_EMA:
        ema.restore(model)
    return total_loss / max(n, 1), total_acc / max(n, 1), float(a.mean()), float(a.std())


def init_best(metric: str) -> float:
    if metric == "val_loss":
        return float("inf")
    if metric == "val_acc":
        return -float("inf")
    raise ValueError("BEST_METRIC must be 'val_loss' or 'val_acc'")


def is_better(best: float, current: float, metric: str) -> bool:
    if metric == "val_loss":
        return current < best
    if metric == "val_acc":
        return current > best
    raise ValueError("BEST_METRIC must be 'val_loss' or 'val_acc'")


def preprocess_full_to_task(X_full_nct: np.ndarray) -> np.ndarray:
    # Optional bandpass first (keep only [low, high])
    if USE_BANDPASS_FILTER:
        X_full_nct = bandpass_filter_fft(
            X_full_nct,
            fs=FS,
            low_hz=BANDPASS_LOW_HZ,
            high_hz=BANDPASS_HIGH_HZ,
        )

    # Optional notch (powerline) after bandpass
    if USE_NOTCH_FILTER:
        X_full_nct = notch_filter_fft(
            X_full_nct,
            fs=FS,
            f0=NOTCH_FREQ_HZ,
            width_hz=NOTCH_WIDTH_HZ,
            harmonics=NOTCH_HARMONICS,
        )

    if USE_BASELINE_CORRECTION:
        X_task = baseline_correct_task_segment(
            x_full_nct=X_full_nct,
            fs=FS,
            task_start_s=TASK_START_S,
            task_end_s=TASK_END_S,
            baseline_end_s=BASELINE_END_S,
            mode=BASELINE_MODE,
        )
    else:
        X_task = crop_seconds(X_full_nct, FS, TASK_START_S, TASK_END_S)

    if AMP_SCALE is not None and AMP_SCALE != 1.0:
        X_task = X_task * float(AMP_SCALE)

    if USE_ZSCORE:
        X_task = zscore_trial_channel(X_task)

    return X_task

def mean_std(xs: List[float]) -> Tuple[float, float]:
    arr = np.array(xs, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1) if len(arr) > 1 else 0.0)


def run_one_fold_one_seed(
    fold_id: int,
    train_seed: int,
    X_task: np.ndarray,
    y: np.ndarray,
    trainval_idx: np.ndarray,
    test_idx: np.ndarray,
    device: str,
) -> Dict[str, Any]:
    # Repro for training randomness
    seed_everything(train_seed)

    # Inner train/val split within trainval
    y_trainval = y[trainval_idx]
    inner_seed = KFOLD_SEED + INNER_SPLIT_SEED_OFFSET + int(fold_id)
    rel_tr, rel_va = stratified_train_val_split(y_trainval, val_ratio=INNER_VAL_RATIO, seed=inner_seed)
    tr_idx = trainval_idx[rel_tr]
    va_idx = trainval_idx[rel_va]

    X_tr, y_tr = X_task[tr_idx], y[tr_idx]
    X_va, y_va = X_task[va_idx], y[va_idx]
    X_te, y_te = X_task[test_idx], y[test_idx]

    if USE_SLIDING_WINDOW_AUG:
        train_ds = TaskSlidingAugDataset(
            x_task_nct=X_tr,
            y=y_tr,
            fs=FS,
            aug_window_s=AUG_WINDOW_S,
            aug_step_s=AUG_STEP_S,
            jitter_s=AUG_RANDOM_JITTER_S,
            target_len=TASK_LEN,
            pad_mode=AUG_PAD_MODE,
            use_zscore=False,
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=0)
        mult = train_ds.mult
    else:
        train_loader = DataLoader(MEGDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True, drop_last=False, num_workers=0)
        mult = 1

    val_loader = DataLoader(MEGDataset(X_va, y_va), batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)
    test_loader = DataLoader(MEGDataset(X_te, y_te), batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0)

    model = DALFNetAblation(K_COMPONENTS, N_FILTERS, KERNEL_SIZE, DROPOUT, HIDDEN, mode=MODEL_MODE).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    if DEBUG_OPTIM:
        print('OPTIM weight_decay =', optim.param_groups[0]['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="min", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=MIN_LR
    )
    class_weight = make_class_weight(y_tr, device=device)
    ema = EMA(model, EMA_DECAY) if USE_EMA else None

    best_score = init_best(BEST_METRIC)
    best_epoch = -1
    best_state: Dict[str, torch.Tensor] = {}
    best_ema_shadow: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0

    for ep in range(1, EPOCHS + 1):
        train_epoch(model, train_loader, optim, device, class_weight, ema, epoch=ep)
        va_loss, va_acc, _, _ = eval_epoch(model, val_loader, device, class_weight, ema)
        scheduler.step(va_loss)

        current = va_loss if BEST_METRIC == "val_loss" else va_acc
        if is_better(best_score, current, BEST_METRIC):
            best_score = current
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ema is not None:
                best_ema_shadow = {k: v.detach().cpu().clone() for k, v in ema.shadow.items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= EARLY_STOP_PATIENCE:
            break

    if best_state:
        model.load_state_dict(best_state)
    if USE_EMA and ema is not None and best_ema_shadow is not None:
        ema.shadow = {k: v.clone() for k, v in best_ema_shadow.items()}

    # Evaluate once on val/test using best checkpoint
    va_loss_best, va_acc_best, _, _ = eval_epoch(model, val_loader, device, class_weight, ema)
    te_loss, te_acc, te_am, te_as = eval_epoch(model, test_loader, device, class_weight, ema)

    return {
        "fold": int(fold_id),
        "train_seed": int(train_seed),
        "best_epoch": int(best_epoch),
        "val_loss": float(va_loss_best),
        "val_acc": float(va_acc_best),
        "test_loss": float(te_loss),
        "test_acc": float(te_acc),
        "alpha_mean": float(te_am),
        "alpha_std": float(te_as),
        "mult": int(mult),
        "sizes": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te))},
        "balances": {"train": _class_balance(y_tr), "val": _class_balance(y_va), "test": _class_balance(y_te)},
    }


def run_one_mode(mode: str, X_task: np.ndarray, y: np.ndarray, fold_tests: List[np.ndarray], device: str):
    """Run training and evaluation for one MODEL_MODE."""
    global MODEL_MODE
    MODEL_MODE = mode
    
    print("\n" + "="*80)
    print(f"开始运行模式: {MODEL_MODE}")
    print("="*80)
    print("Run time:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("Device:", device)
    print("DATA_TXT:", DATA_TXT)
    print("LABELS_TXT:", LABELS_TXT)
    print("MODEL_MODE:", MODEL_MODE)
    print("CONFIG:",
          f"N_FOLDS={N_FOLDS}, KFOLD_SEED={KFOLD_SEED}, TRAIN_SEEDS={TRAIN_SEEDS},",
          f"INNER_VAL_RATIO={INNER_VAL_RATIO}, BEST_METRIC={BEST_METRIC}, patience={EARLY_STOP_PATIENCE},",
          f"baseline={USE_BASELINE_CORRECTION}, zscore={USE_ZSCORE}, amp={AMP_SCALE},",
          f"aug={USE_SLIDING_WINDOW_AUG},",
          f"EMA={USE_EMA} decay={EMA_DECAY} eval_with_ema={EVAL_WITH_EMA},",
          f"kernel={KERNEL_SIZE}, wd={WEIGHT_DECAY}, drop={DROPOUT}")
    if USE_SLIDING_WINDOW_AUG:
        print("AUG_PARAMS:", f"window={AUG_WINDOW_S}s step={AUG_STEP_S}s jitter={AUG_RANDOM_JITTER_S}s pad={AUG_PAD_MODE}")

    all_runs: List[Dict[str, Any]] = []
    fold_summaries: List[Dict[str, Any]] = []

    all_idx = np.arange(len(y), dtype=np.int64)

    for fold_id in range(N_FOLDS):
        test_idx = fold_tests[fold_id]
        trainval_mask = np.ones(len(y), dtype=bool)
        trainval_mask[test_idx] = False
        trainval_idx = all_idx[trainval_mask]

        print(f"\n=== FOLD {fold_id}/{N_FOLDS-1} ===")
        print(f"Fold sizes  trainval={len(trainval_idx)}  test={len(test_idx)}")
        print(f"Balances    trainval={_class_balance(y[trainval_idx])}  test={_class_balance(y[test_idx])}")

        fold_runs = []
        for train_seed in TRAIN_SEEDS:
            r = run_one_fold_one_seed(
                fold_id=fold_id,
                train_seed=train_seed,
                X_task=X_task,
                y=y,
                trainval_idx=trainval_idx,
                test_idx=test_idx,
                device=device,
            )
            fold_runs.append(r)
            all_runs.append(r)
            print(f"[fold {fold_id} train {train_seed}] "
                  f"best_ep={r['best_epoch']} | val_loss={r['val_loss']:.4f} val_acc={r['val_acc']:.4f} | "
                  f"test_acc={r['test_acc']:.4f} test_loss={r['test_loss']:.4f} | "
                  f"alpha_mean={r['alpha_mean']:.3f} alpha_std={r['alpha_std']:.3f} | mult={r['mult']} | "
                  f"sizes={r['sizes']}")

        # summarize within fold over TRAIN_SEEDS
        ta = [rr["test_acc"] for rr in fold_runs]
        vl = [rr["val_loss"] for rr in fold_runs]
        va = [rr["val_acc"] for rr in fold_runs]
        tl = [rr["test_loss"] for rr in fold_runs]
        m_ta, s_ta = mean_std(ta)
        m_vl, s_vl = mean_std(vl)
        m_va, s_va = mean_std(va)
        m_tl, s_tl = mean_std(tl)

        fold_summaries.append({
            "fold": fold_id,
            "test_acc_mean": m_ta, "test_acc_std": s_ta,
            "val_loss_mean": m_vl, "val_loss_std": s_vl,
            "val_acc_mean": m_va, "val_acc_std": s_va,
            "test_loss_mean": m_tl, "test_loss_std": s_tl,
        })

        print(f"--- Fold {fold_id} summary over TRAIN_SEEDS ---")
        print(f"Test Acc: {m_ta:.4f} ± {s_ta:.4f} | Val Loss: {m_vl:.4f} ± {s_vl:.4f} | Val Acc: {m_va:.4f} ± {s_va:.4f}")

    # Overall summary: average over folds by taking per-run list
    test_accs = [r["test_acc"] for r in all_runs]
    val_losses = [r["val_loss"] for r in all_runs]
    val_accs = [r["val_acc"] for r in all_runs]
    test_losses = [r["test_loss"] for r in all_runs]

    ta_m, ta_s = mean_std(test_accs)
    vl_m, vl_s = mean_std(val_losses)
    va_m, va_s = mean_std(val_accs)
    tl_m, tl_s = mean_std(test_losses)

    print("\n===== OVERALL SUMMARY (all folds × train_seed) =====")
    print(f"Val Loss  : {vl_m:.4f} ± {vl_s:.4f}")
    print(f"Val Acc   : {va_m:.4f} ± {va_s:.4f}")
    print(f"Test Acc  : {ta_m:.4f} ± {ta_s:.4f}")
    print(f"Test Loss : {tl_m:.4f} ± {tl_s:.4f}")

    # Also summarize over folds (mean of fold means) when TRAIN_SEEDS>1
    fold_means = [fs["test_acc_mean"] for fs in fold_summaries]
    fm_m, fm_s = mean_std(fold_means)
    print("\n===== FOLD-MEAN SUMMARY (mean±std over folds; each fold averaged over TRAIN_SEEDS) =====")
    print(f"Fold-mean Test Acc: {fm_m:.4f} ± {fm_s:.4f}")

    # Save results
    results_file = build_results_path(MODEL_MODE)
    lines = []
    lines.append(f"Run time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Device: {device}")
    lines.append(f"DATA_TXT: {DATA_TXT}")
    lines.append(f"LABELS_TXT: {LABELS_TXT}")
    lines.append(f"MODEL_MODE: {MODEL_MODE}")
    lines.append(f"N_FOLDS: {N_FOLDS}")
    lines.append(f"KFOLD_SEED: {KFOLD_SEED}")
    lines.append(f"TRAIN_SEEDS: {TRAIN_SEEDS}")
    lines.append(f"INNER_VAL_RATIO: {INNER_VAL_RATIO}")
    lines.append(f"BEST_METRIC: {BEST_METRIC}")
    lines.append(f"PREPROCESS: baseline={USE_BASELINE_CORRECTION}, zscore={USE_ZSCORE}, amp={AMP_SCALE}")
    lines.append(f"AUG: {USE_SLIDING_WINDOW_AUG}")
    if USE_SLIDING_WINDOW_AUG:
        lines.append(f"AUG_PARAMS: window={AUG_WINDOW_S}s step={AUG_STEP_S}s jitter={AUG_RANDOM_JITTER_S}s pad={AUG_PAD_MODE}")
    lines.append(f"EMA: {USE_EMA} decay={EMA_DECAY} eval_with_ema={EVAL_WITH_EMA} warmup_epochs={EMA_WARMUP_EPOCHS}")
    lines.append(f"MODEL: K={K_COMPONENTS}, n_filters={N_FILTERS}, kernel={KERNEL_SIZE}, dropout={DROPOUT}, hidden={HIDDEN}")
    lines.append(f"OPT: lr={LR}, wd={WEIGHT_DECAY}, grad_clip={GRAD_CLIP_NORM}")
    lines.append("")
    lines.append("PER-RUN RESULTS (fold, train_seed):")
    for r in all_runs:
        lines.append(
            f"fold {r['fold']} train {r['train_seed']}: best_ep={r['best_epoch']} | "
            f"val_loss={r['val_loss']:.6f} val_acc={r['val_acc']:.6f} | "
            f"test_acc={r['test_acc']:.6f} test_loss={r['test_loss']:.6f} | "
            f"alpha_mean={r['alpha_mean']:.6f} alpha_std={r['alpha_std']:.6f} | mult={r['mult']} | "
            f"sizes={r['sizes']} balances={r['balances']}"
        )
    lines.append("")
    lines.append("PER-FOLD SUMMARY (averaged over TRAIN_SEEDS):")
    for fs in fold_summaries:
        lines.append(
            f"fold {fs['fold']}: "
            f"test_acc={fs['test_acc_mean']:.6f} ± {fs['test_acc_std']:.6f} | "
            f"val_loss={fs['val_loss_mean']:.6f} ± {fs['val_loss_std']:.6f} | "
            f"val_acc={fs['val_acc_mean']:.6f} ± {fs['val_acc_std']:.6f}"
        )
    lines.append("")
    lines.append("OVERALL SUMMARY (all folds × train_seed):")
    lines.append(f"Val Loss  : {vl_m:.6f} ± {vl_s:.6f}")
    lines.append(f"Val Acc   : {va_m:.6f} ± {va_s:.6f}")
    lines.append(f"Test Acc  : {ta_m:.6f} ± {ta_s:.6f}")
    lines.append(f"Test Loss : {tl_m:.6f} ± {tl_s:.6f}")
    lines.append("")
    lines.append("FOLD-MEAN SUMMARY (mean±std over folds; each fold averaged over TRAIN_SEEDS):")
    lines.append(f"Fold-mean Test Acc: {fm_m:.6f} ± {fm_s:.6f}")

    with open(results_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n保存结果到: {results_file}")
    print(f"模式 {MODEL_MODE} 运行完成！")
    print("="*80)


def main():
    global MODEL_MODE, DATA_TXT, LABELS_TXT, RESULTS_TXT
    parser = argparse.ArgumentParser(
        description="Train and evaluate DA-LFCNN with stratified K-fold cross-validation."
    )
    parser.add_argument(
        "--data-txt",
        type=str,
        default=None,
        help="Path to a trial-concatenated TXT data file.",
    )
    parser.add_argument(
        "--labels-txt",
        type=str,
        default=None,
        help="Path to the matching 0/1 labels TXT file.",
    )
    parser.add_argument(
        "--results-txt",
        type=str,
        default=None,
        help="Optional base path for results; mode names are appended automatically.",
    )
    parser.add_argument("--mode", type=str, default=None, choices=["rad", "tan", "concat", "gate", "scalar_gate", "se_attn"], 
                        help="如果指定，只运行该模式；否则依次运行所有模式")
    args = parser.parse_args()

    DATA_TXT = os.path.abspath(args.data_txt or DATA_TXT) if (args.data_txt or DATA_TXT) else ""
    LABELS_TXT = os.path.abspath(args.labels_txt or LABELS_TXT) if (args.labels_txt or LABELS_TXT) else ""
    RESULTS_TXT = os.path.abspath(args.results_txt) if args.results_txt else RESULTS_TXT

    if not DATA_TXT:
        parser.error("Please provide --data-txt because DATA_TXT is empty in the script.")
    if not LABELS_TXT:
        parser.error("Please provide --labels-txt because LABELS_TXT is empty in the script.")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load and preprocess (只加载一次)
    print("加载数据...")
    X_raw, y = load_trials_from_txt(DATA_TXT, LABELS_TXT, n_channels=8, trial_len=TRIAL_LEN)
    X_full = ensure_nct(X_raw)
    print("Loaded:", X_full.shape, "labels:", y.shape, "overall balance:", _class_balance(y))
    X_task = preprocess_full_to_task(X_full)

    # Build stratified folds (只构建一次)
    fold_tests = stratified_kfold_indices(y, n_folds=N_FOLDS, seed=KFOLD_SEED)

    # 确定要运行的模式列表
    if args.mode:
        modes_to_run = [args.mode]
    else:
        modes_to_run = ["rad", "tan", "concat", "scalar_gate", "se_attn", "gate"]

    # 依次运行每个模式
    for mode in modes_to_run:
        run_one_mode(mode, X_task, y, fold_tests, device)


if __name__ == "__main__":
    main()
