# -*- coding: utf-8 -*-
"""
FINAL TEST VISUALIZATION ONLY
=============================

Purpose
-------
Generate a large set of publication-ready visualizations from an ALREADY-TRAINED,
FROZEN proposed_full model.

Scientific safeguards
---------------------
- TRAINING: NO
- CENTER RECOMPUTATION: NO
- THRESHOLD SEARCH: NO
- MODEL SELECTION: NO
- DATA AUGMENTATION: NO
- FINAL TEST VISUALIZATION ONLY

The script loads:
    1) best_deep_svdd.pth
    2) best_autoencoder_full.pth (optional, only for reconstruction figures)
    3) frozen_artifact.json
    4) FINAL_TEST_predictions.csv (if present, used for consistency checking)

It then performs ONE deterministic Test forward pass using the frozen checkpoint
and frozen Validation-selected threshold, and saves 20+ scientific figures.

IMPORTANT
---------
Set MODEL_SOURCE_PY below to the exact FINAL Full-model Python file used to
produce your frozen checkpoint. If left blank, the script searches the current
folder. If more than one candidate is found, it STOPS rather than guessing.
"""

from __future__ import annotations

import os
import re
import json
import math
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.decomposition import PCA


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

# Strongly recommended: fill this with the EXACT final Full-model source file.
# Example:
# MODEL_SOURCE_PY = r"D:\研究生文件（杂）\消融实验代码\PROPOSED_FULL_only_VALIDATION_TES(5).py"
MODEL_SOURCE_PY = r""

# How many representative cases per TP/TN/FP/FN gallery.
CASES_PER_GROUP = 6

# Save publication-ready PNG and PDF for standard plots.
SAVE_PDF = True
SAVE_DPI = 600

# If FINAL_TEST_predictions.csv already exists, verify that the visualization
# forward pass reproduces its labels/predictions. This protects against loading
# the wrong checkpoint/source code.
STRICT_VERIFY_EXISTING_TEST_OUTPUT = True
SCORE_TOLERANCE = 1e-4

# Max samples used by t-SNE. Current Test N=800, so all samples are used.
TSNE_MAX_SAMPLES = 1000

# Random seed is used only for deterministic visualization sampling / t-SNE.
VIS_SEED = 42


# =============================================================================
# 1. GLOBAL PLOT STYLE
# =============================================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.unicode_minus": False,
    "lines.linewidth": 1.8,
    "figure.dpi": 120,
    "savefig.dpi": SAVE_DPI,
    "savefig.bbox": "tight",
})

rng = np.random.default_rng(VIS_SEED)
np.random.seed(VIS_SEED)
torch.manual_seed(VIS_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(VIS_SEED)


# =============================================================================
# 2. LOCATE + IMPORT THE EXACT FINAL MODEL SOURCE
# =============================================================================

def locate_model_source() -> Path:
    if MODEL_SOURCE_PY.strip():
        p = Path(MODEL_SOURCE_PY).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(
                f"MODEL_SOURCE_PY does not exist:\n{p}\n"
                "Please set MODEL_SOURCE_PY to the exact final Full-model .py file."
            )
        return p

    current = Path(__file__).resolve().parent
    candidates = sorted(current.glob("PROPOSED_FULL_only_VALIDATION_TES*.py"))

    if len(candidates) == 1:
        return candidates[0].resolve()

    if len(candidates) == 0:
        py_files = sorted(p.name for p in current.glob("*.py"))
        raise FileNotFoundError(
            "No PROPOSED_FULL_only_VALIDATION_TES*.py file was found in:\n"
            f"{current}\n\nPython files in this folder:\n  "
            + "\n  ".join(py_files)
            + "\n\nSet MODEL_SOURCE_PY explicitly at the top of this script."
        )

    names = "\n  ".join(str(p) for p in candidates)
    raise RuntimeError(
        "Multiple candidate Full-model source files were found.\n"
        "For scientific reproducibility this script will NOT guess which one is final.\n"
        "Set MODEL_SOURCE_PY explicitly. Candidates:\n  " + names
    )


def import_model_module(source_py: Path):
    spec = importlib.util.spec_from_file_location("landslide_final_full", str(source_py))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create import spec for: {source_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SOURCE_PY = locate_model_source()
print("\n" + "=" * 100)
print("FINAL TEST VISUALIZATION ONLY")
print("=" * 100)
print(f"Final model source : {SOURCE_PY}")
print("Training           : NO")
print("Center recompute   : NO")
print("Threshold search   : NO")
print("Model selection    : NO")
print("Augmentation       : NO")
print("=" * 100)

M = import_model_module(SOURCE_PY)

# Reuse EXACT classes/helpers from the user's final code.
config = M.config
FULL_ONLY_ROOT = Path(M.FULL_ONLY_ROOT)
Encoder = M.Encoder
Autoencoder = M.Autoencoder
DeepSVDD = M.DeepSVDD
SharedH5Store = M.SharedH5Store
LandslideImageDataset = M.LandslideImageDataset
custom_collate = M.custom_collate
load_state_dict_compat = M.load_state_dict_compat
normalize_channel_indices = M.normalize_channel_indices
resize_image_mask_if_needed = M.resize_image_mask_if_needed
normalize_image_per_band = M.normalize_image_per_band
get_preview_rgb = M.get_preview_rgb
safe_tsne = M.safe_tsne
_load_test_only = M._load_test_only
_set_full_only_output_root = M._set_full_only_output_root

_set_full_only_output_root()
FULL_ONLY_ROOT = Path(M.FULL_ONLY_ROOT)

OUTPUT_DIR = FULL_ONLY_ROOT / "FINAL_TEST_VISUALIZATIONS"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 3. SMALL HELPERS
# =============================================================================

def save_figure(fig, stem: str):
    png_path = OUTPUT_DIR / f"{stem}.png"
    fig.savefig(png_path, dpi=SAVE_DPI, bbox_inches="tight")
    if SAVE_PDF:
        pdf_path = OUTPUT_DIR / f"{stem}.pdf"
        fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def safe_metric_div(num, den):
    return float(num / den) if den else 0.0


def load_frozen_artifacts():
    artifact_path = FULL_ONLY_ROOT / "frozen_artifact.json"
    svdd_path = FULL_ONLY_ROOT / "best_deep_svdd.pth"
    ae_path = FULL_ONLY_ROOT / "best_autoencoder_full.pth"

    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing frozen_artifact.json: {artifact_path}")
    if not svdd_path.exists():
        raise FileNotFoundError(f"Missing best_deep_svdd.pth: {svdd_path}")

    with open(artifact_path, "r", encoding="utf-8") as f:
        artifact = json.load(f)

    threshold = float(artifact["fixed_validation_threshold"])

    # Frozen SVDD model. Center is loaded FROM checkpoint; never recomputed.
    model = DeepSVDD(encoder=Encoder(), center=None)
    state = load_state_dict_compat(str(svdd_path), config.device)
    if "center" not in state:
        raise RuntimeError(
            "The frozen checkpoint does not contain 'center'. Visualization refuses "
            "to recompute the center."
        )
    model.load_state_dict(state, strict=True)
    model = model.to(config.device)
    model.eval()

    # Frozen AE model is only used for reconstruction examples.
    ae_model = None
    if ae_path.exists():
        ae_model = Autoencoder()
        ae_state = load_state_dict_compat(str(ae_path), config.device)
        ae_model.load_state_dict(ae_state, strict=True)
        ae_model = ae_model.to(config.device)
        ae_model.eval()
    else:
        print(f"[WARN] AE checkpoint not found, reconstruction figures will be skipped: {ae_path}")

    return model, ae_model, threshold, artifact


def build_final_test_loader():
    test_imgs, test_annos, test_labels = _load_test_only()

    test_store = SharedH5Store(
        test_imgs,
        test_annos,
        preload_to_ram=config.preload_to_ram,
        name="Final Test Visualization",
    )

    test_dataset = LandslideImageDataset(
        test_imgs,
        test_annos,
        test_labels,
        use_augmentation=False,
        shared_store=test_store,
    )

    is_windows = os.name == "nt"
    num_workers = 0 if is_windows else min(8, max(1, (os.cpu_count() or 2) // 2))

    loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=custom_collate,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    return test_imgs, test_annos, np.asarray(test_labels, dtype=np.int64), test_dataset, loader


def collect_all_outputs(model, loader):
    scores = []
    labels = []
    latent = []
    terrain_embeddings = []

    with torch.no_grad():
        for imgs, _, y in loader:
            imgs = imgs.to(config.device, non_blocking=True)
            dist, z, _, terrain_embedding = model(imgs)
            scores.append(dist.detach().cpu().numpy())
            labels.append(y.numpy())
            latent.append(z.detach().cpu().numpy())
            terrain_embeddings.append(terrain_embedding.detach().cpu().numpy())

    return (
        np.concatenate(scores).astype(np.float64),
        np.concatenate(labels).astype(np.int64),
        np.concatenate(latent).astype(np.float32),
        np.concatenate(terrain_embeddings).astype(np.float32),
    )


def calculate_metrics(scores, labels, threshold):
    pred = (scores >= threshold).astype(np.int64)
    cm = confusion_matrix(labels, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    recall = safe_metric_div(tp, tp + fn)
    specificity = safe_metric_div(tn, tn + fp)
    precision = safe_metric_div(tp, tp + fp)
    npv = safe_metric_div(tn, tn + fn)
    accuracy = safe_metric_div(tp + tn, tp + tn + fp + fn)
    ba = 0.5 * (recall + specificity)
    f1 = safe_metric_div(2 * precision * recall, precision + recall)

    denom = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    mcc = ((tp * tn - fp * fn) / math.sqrt(float(denom))) if denom > 0 else 0.0

    fpr, tpr, roc_th = roc_curve(labels, scores)
    pr_precision, pr_recall, pr_th = precision_recall_curve(labels, scores)

    return {
        "scores": scores,
        "labels": labels,
        "pred": pred,
        "threshold": float(threshold),
        "cm": cm,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy),
        "ba": float(ba),
        "recall": float(recall),
        "specificity": float(specificity),
        "precision": float(precision),
        "npv": float(npv),
        "f1": float(f1),
        "mcc": float(mcc),
        "fpr": fpr,
        "tpr": tpr,
        "roc_thresholds": roc_th,
        "pr_precision": pr_precision,
        "pr_recall": pr_recall,
        "pr_thresholds": pr_th,
    }


def verify_against_existing_outputs(scores, labels, threshold, pred):
    pred_csv = FULL_ONLY_ROOT / "FINAL_TEST_predictions.csv"
    metrics_csv = FULL_ONLY_ROOT / "FINAL_TEST_metrics.csv"

    report = []

    if pred_csv.exists():
        old = pd.read_csv(pred_csv)
        if len(old) != len(labels):
            raise RuntimeError(
                f"Existing FINAL_TEST_predictions.csv has N={len(old)}, "
                f"but visualization forward pass has N={len(labels)}."
            )

        if "true_label" in old.columns:
            old_y = old["true_label"].to_numpy(dtype=np.int64)
            if not np.array_equal(old_y, labels):
                raise RuntimeError("Test label order differs from existing FINAL_TEST_predictions.csv")

        if "pred_label" in old.columns:
            old_pred = old["pred_label"].to_numpy(dtype=np.int64)
            same_pred = bool(np.array_equal(old_pred, pred))
            report.append(f"Predictions identical: {same_pred}")
            if STRICT_VERIFY_EXISTING_TEST_OUTPUT and not same_pred:
                raise RuntimeError(
                    "Predictions do not match the existing frozen Final Test output. "
                    "Likely wrong source/checkpoint/configuration."
                )

        if "anomaly_score" in old.columns:
            old_scores = old["anomaly_score"].to_numpy(dtype=np.float64)
            max_diff = float(np.max(np.abs(old_scores - scores)))
            report.append(f"Max score difference: {max_diff:.6g}")
            if STRICT_VERIFY_EXISTING_TEST_OUTPUT and max_diff > SCORE_TOLERANCE:
                raise RuntimeError(
                    f"Anomaly scores differ from the existing Final Test output by max={max_diff:.6g} "
                    f"> tolerance={SCORE_TOLERANCE}."
                )

        if "frozen_validation_threshold" in old.columns:
            old_th = float(old["frozen_validation_threshold"].iloc[0])
            th_diff = abs(old_th - threshold)
            report.append(f"Threshold difference: {th_diff:.6g}")
            if STRICT_VERIFY_EXISTING_TEST_OUTPUT and th_diff > 1e-10:
                raise RuntimeError("Frozen threshold differs from existing FINAL_TEST_predictions.csv")

    if metrics_csv.exists():
        report.append(f"Existing metrics file found: {metrics_csv.name}")

    if report:
        text = "\n".join(report)
        print("\n[Consistency check]\n" + text)
        (OUTPUT_DIR / "consistency_check.txt").write_text(text, encoding="utf-8")
    else:
        print("\n[Consistency check] No existing Final Test CSV found; proceeding with frozen checkpoint only.")


def get_preprocessed_sample(dataset, dataset_index: int):
    # Dataset view contains all Test samples; indices preserve sorted test order.
    base_idx = dataset.indices[dataset_index]
    image, mask = dataset.store.get(base_idx)
    image = np.asarray(image, dtype=np.float32).copy()
    mask = np.asarray(mask, dtype=np.float32).copy()
    image, mask = resize_image_mask_if_needed(image, mask)
    image = normalize_image_per_band(image)
    return (
        torch.tensor(image, dtype=torch.float32),
        torch.tensor(mask, dtype=torch.float32),
    )


def choose_case_indices(scores, labels, pred, threshold, k=6):
    idx = np.arange(len(labels))
    tp = idx[(labels == 1) & (pred == 1)]
    tn = idx[(labels == 0) & (pred == 0)]
    fp = idx[(labels == 0) & (pred == 1)]
    fn = idx[(labels == 1) & (pred == 0)]

    # Typical correct cases: strongest separation.
    tp_sel = tp[np.argsort(scores[tp])[::-1][:k]] if len(tp) else np.array([], dtype=int)
    tn_sel = tn[np.argsort(scores[tn])[:k]] if len(tn) else np.array([], dtype=int)

    # Error cases: closest to frozen threshold -> most interpretable boundary errors.
    fp_sel = fp[np.argsort(np.abs(scores[fp] - threshold))[:k]] if len(fp) else np.array([], dtype=int)
    fn_sel = fn[np.argsort(np.abs(scores[fn] - threshold))[:k]] if len(fn) else np.array([], dtype=int)

    return {"TP": tp_sel, "TN": tn_sel, "FP": fp_sel, "FN": fn_sel}


# =============================================================================
# 4. STANDARD RESULT FIGURES
# =============================================================================

def fig_01_roc(metrics):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(metrics["fpr"], metrics["tpr"], label=f"ROC-AUC = {metrics['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "--", linewidth=1.0, alpha=0.7)
    # Operating point from frozen threshold.
    op_fpr = 1.0 - metrics["specificity"]
    op_tpr = metrics["recall"]
    ax.scatter([op_fpr], [op_tpr], s=45, label="Frozen operating point", zorder=3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Final Test ROC Curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "01_FINAL_TEST_ROC")


def fig_02_pr(metrics):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(metrics["pr_recall"], metrics["pr_precision"], label=f"AP = {metrics['ap']:.4f}")
    ax.scatter([metrics["recall"]], [metrics["precision"]], s=45,
               label="Frozen operating point", zorder=3)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Final Test Precision–Recall Curve")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "02_FINAL_TEST_PR")


def fig_03_confusion_counts(metrics):
    disp = ConfusionMatrixDisplay(metrics["cm"], display_labels=["Normal", "Landslide"])
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    disp.plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title("Final Test Confusion Matrix")
    fig.tight_layout()
    save_figure(fig, "03_FINAL_TEST_ConfusionMatrix_Counts")


def fig_04_confusion_normalized(metrics):
    cm = metrics["cm"].astype(float)
    row_sum = cm.sum(axis=1, keepdims=True)
    cmn = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum != 0)
    disp = ConfusionMatrixDisplay(cmn, display_labels=["Normal", "Landslide"])
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    disp.plot(ax=ax, colorbar=False, values_format=".3f")
    ax.set_title("Final Test Normalized Confusion Matrix")
    fig.tight_layout()
    save_figure(fig, "04_FINAL_TEST_ConfusionMatrix_Normalized")


def fig_05_score_hist(metrics):
    s = metrics["scores"]
    y = metrics["labels"]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.hist(s[y == 0], bins=35, alpha=0.65, label="Normal")
    ax.hist(s[y == 1], bins=25, alpha=0.65, label="Landslide")
    ax.axvline(metrics["threshold"], linestyle="--", linewidth=1.5,
               label=f"Frozen threshold = {metrics['threshold']:.4f}")
    ax.set_xlabel(r"Squared center distance $s_i=\|z_i-c\|_2^2$")
    ax.set_ylabel("Count")
    ax.set_title("Final Test Anomaly-Score Distribution")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "05_FINAL_TEST_ScoreDistribution")


def fig_06_score_box(metrics):
    s = metrics["scores"]
    y = metrics["labels"]
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.boxplot([s[y == 0], s[y == 1]], tick_labels=["Normal", "Landslide"], showfliers=True)
    ax.axhline(metrics["threshold"], linestyle="--", linewidth=1.5, label="Frozen threshold")
    ax.set_ylabel("Squared center distance")
    ax.set_title("Final Test Score Boxplot")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "06_FINAL_TEST_ScoreBoxplot")


def fig_07_score_violin(metrics):
    s = metrics["scores"]
    y = metrics["labels"]
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    ax.violinplot([s[y == 0], s[y == 1]], showmeans=True, showmedians=True)
    ax.set_xticks([1, 2], ["Normal", "Landslide"])
    ax.axhline(metrics["threshold"], linestyle="--", linewidth=1.5, label="Frozen threshold")
    ax.set_ylabel("Squared center distance")
    ax.set_title("Final Test Score Violin Plot")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "07_FINAL_TEST_ScoreViolin")


def fig_08_score_strip(metrics):
    s = metrics["scores"]
    y = metrics["labels"]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    x0 = rng.normal(0.0, 0.035, size=np.sum(y == 0))
    x1 = rng.normal(1.0, 0.035, size=np.sum(y == 1))
    ax.scatter(x0, s[y == 0], s=14, alpha=0.55, label="Normal")
    ax.scatter(x1, s[y == 1], s=18, alpha=0.65, label="Landslide")
    ax.axhline(metrics["threshold"], linestyle="--", linewidth=1.5, label="Frozen threshold")
    ax.set_xticks([0, 1], ["Normal", "Landslide"])
    ax.set_ylabel("Squared center distance")
    ax.set_title("Final Test Per-Sample Anomaly Scores")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "08_FINAL_TEST_ScoreStrip")


def fig_09_sorted_scores(metrics):
    s = metrics["scores"]
    y = metrics["labels"]
    order = np.argsort(s)
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    x = np.arange(len(s))
    ax.scatter(x[y[order] == 0], s[order][y[order] == 0], s=13, alpha=0.65, label="Normal")
    ax.scatter(x[y[order] == 1], s[order][y[order] == 1], s=17, alpha=0.75, label="Landslide")
    ax.axhline(metrics["threshold"], linestyle="--", linewidth=1.5, label="Frozen threshold")
    ax.set_xlabel("Samples sorted by anomaly score")
    ax.set_ylabel("Squared center distance")
    ax.set_title("Sorted Final Test Anomaly Scores")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "09_FINAL_TEST_SortedScores")


def fig_10_metrics_bar(metrics):
    names = ["ROC-AUC", "AP", "Accuracy", "BA", "Recall", "Specificity", "F1", "MCC"]
    vals = [
        metrics["roc_auc"], metrics["ap"], metrics["accuracy"], metrics["ba"],
        metrics["recall"], metrics["specificity"], metrics["f1"], metrics["mcc"],
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    bars = ax.bar(np.arange(len(vals)), vals)
    ax.set_xticks(np.arange(len(vals)), names, rotation=25, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Metric value")
    ax.set_title("Final Test Performance Summary")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.018, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "10_FINAL_TEST_MetricsSummary")


# =============================================================================
# 5. EMBEDDING VISUALIZATIONS
# =============================================================================

def sample_for_embedding(features, labels, max_samples=1000):
    n = len(labels)
    if n <= max_samples:
        return features, labels
    idx = rng.choice(n, size=max_samples, replace=False)
    return features[idx], labels[idx]


def fig_11_latent_tsne(latent, labels):
    feat, y = sample_for_embedding(latent, labels, TSNE_MAX_SAMPLES)
    proj = safe_tsne(feat, random_state=VIS_SEED)
    if proj is None:
        return
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.scatter(proj[y == 0, 0], proj[y == 0, 1], s=18, alpha=0.6, label="Normal")
    ax.scatter(proj[y == 1, 0], proj[y == 1, 1], s=22, alpha=0.7, label="Landslide")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Final Test t-SNE of 512-D Latent Representations")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "11_FINAL_TEST_Latent_tSNE")


def fig_12_latent_pca(latent, labels):
    pca = PCA(n_components=2)
    proj = pca.fit_transform(latent)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.scatter(proj[labels == 0, 0], proj[labels == 0, 1], s=18, alpha=0.6, label="Normal")
    ax.scatter(proj[labels == 1, 0], proj[labels == 1, 1], s=22, alpha=0.7, label="Landslide")
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")
    ax.set_title("Final Test PCA of 512-D Latent Representations")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "12_FINAL_TEST_Latent_PCA")


def fig_13_terrain_tsne(terrain, labels):
    feat, y = sample_for_embedding(terrain, labels, TSNE_MAX_SAMPLES)
    proj = safe_tsne(feat, random_state=VIS_SEED)
    if proj is None:
        return
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.scatter(proj[y == 0, 0], proj[y == 0, 1], s=18, alpha=0.6, label="Normal")
    ax.scatter(proj[y == 1, 0], proj[y == 1, 1], s=22, alpha=0.7, label="Landslide")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Final Test t-SNE of 32-D Terrain Embeddings")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "13_FINAL_TEST_TerrainEmbedding_tSNE")


def fig_14_terrain_pca(terrain, labels):
    pca = PCA(n_components=2)
    proj = pca.fit_transform(terrain)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.scatter(proj[labels == 0, 0], proj[labels == 0, 1], s=18, alpha=0.6, label="Normal")
    ax.scatter(proj[labels == 1, 0], proj[labels == 1, 1], s=22, alpha=0.7, label="Landslide")
    ax.set_xlabel(f"PC1 ({100*pca.explained_variance_ratio_[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({100*pca.explained_variance_ratio_[1]:.1f}% variance)")
    ax.set_title("Final Test PCA of 32-D Terrain Embeddings")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "14_FINAL_TEST_TerrainEmbedding_PCA")


# =============================================================================
# 6. CASE-LEVEL VISUALIZATIONS
# =============================================================================

def infer_one_sample(model, dataset, idx):
    img, mask = get_preprocessed_sample(dataset, idx)
    img_b = img.unsqueeze(0).to(config.device)
    with torch.no_grad():
        dist, z, terrain_response, terrain_embedding = model(img_b)
    preview, preview_label = get_preview_rgb(img)
    return {
        "img": img,
        "mask": mask.numpy(),
        "preview": preview,
        "preview_label": preview_label,
        "terrain_response": terrain_response[0, 0].detach().cpu().numpy(),
        "score": float(dist[0].item()),
    }


def make_case_gallery(case_name, indices, model, dataset, test_imgs, metrics, stem):
    if len(indices) == 0:
        return
    rows = len(indices)
    fig, axes = plt.subplots(rows, 3, figsize=(10.2, 3.0 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, 0)

    for r, idx in enumerate(indices):
        out = infer_one_sample(model, dataset, int(idx))
        axes[r, 0].imshow(out["preview"])
        axes[r, 0].set_title(out["preview_label"])
        axes[r, 1].imshow(out["mask"], cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title("Binary mask")
        axes[r, 2].imshow(out["terrain_response"], cmap="viridis")
        axes[r, 2].set_title("Learned terrain response")

        for c in range(3):
            axes[r, c].axis("off")

        label = metrics["labels"][idx]
        pred = metrics["pred"][idx]
        score = metrics["scores"][idx]
        axes[r, 0].set_ylabel(
            f"{case_name} | idx={idx}\ntrue={label}, pred={pred}\nscore={score:.4f}",
            rotation=0, labelpad=58, va="center", fontsize=8,
        )

    fig.suptitle(f"Representative {case_name} Cases on the Final Test Set", fontsize=13)
    fig.tight_layout()
    save_figure(fig, stem)


def fig_15_to_18_case_galleries(case_groups, model, dataset, test_imgs, metrics):
    make_case_gallery("TP", case_groups["TP"], model, dataset, test_imgs, metrics,
                      "15_FINAL_TEST_Representative_TP")
    make_case_gallery("TN", case_groups["TN"], model, dataset, test_imgs, metrics,
                      "16_FINAL_TEST_Representative_TN")
    make_case_gallery("FP", case_groups["FP"], model, dataset, test_imgs, metrics,
                      "17_FINAL_TEST_Representative_FP")
    make_case_gallery("FN", case_groups["FN"], model, dataset, test_imgs, metrics,
                      "18_FINAL_TEST_Representative_FN")


def fig_19_mixed_cases(case_groups, model, dataset, metrics):
    selected = []
    for group in ["TP", "TN", "FP", "FN"]:
        for idx in case_groups[group][:2]:
            selected.append((group, int(idx)))
    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 3, figsize=(10.2, 3.0 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, 0)

    for r, (group, idx) in enumerate(selected):
        out = infer_one_sample(model, dataset, idx)
        axes[r, 0].imshow(out["preview"])
        axes[r, 0].set_title(out["preview_label"])
        axes[r, 1].imshow(out["mask"], cmap="gray", vmin=0, vmax=1)
        axes[r, 1].set_title("Binary mask")
        axes[r, 2].imshow(out["terrain_response"], cmap="viridis")
        axes[r, 2].set_title("Terrain response")
        for c in range(3):
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(
            f"{group} | idx={idx}\nscore={metrics['scores'][idx]:.4f}",
            rotation=0, labelpad=55, va="center", fontsize=8,
        )

    fig.suptitle("Representative Correct and Error Cases on the Final Test Set", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "19_FINAL_TEST_MixedRepresentativeCases")


def fig_20_terrain_inputs_and_response(case_groups, model, dataset, metrics):
    # Use up to 3 TP + 3 TN for clean interpretation.
    selected = [("TP", int(i)) for i in case_groups["TP"][:3]] + \
               [("TN", int(i)) for i in case_groups["TN"][:3]]
    if not selected:
        return

    terrain_idx = normalize_channel_indices(config.terrain_channel_indices, config.in_channels)
    fig, axes = plt.subplots(len(selected), 4, figsize=(13.0, 3.0 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, 0)

    for r, (group, idx) in enumerate(selected):
        img, mask = get_preprocessed_sample(dataset, idx)
        img_b = img.unsqueeze(0).to(config.device)
        with torch.no_grad():
            _, _, terrain_response, _ = model(img_b)

        preview, preview_label = get_preview_rgb(img)
        axes[r, 0].imshow(preview)
        axes[r, 0].set_title(preview_label)
        axes[r, 1].imshow(img[terrain_idx[0]].numpy(), cmap="terrain")
        axes[r, 1].set_title(f"Terrain channel {terrain_idx[0]}")
        axes[r, 2].imshow(img[terrain_idx[1]].numpy(), cmap="terrain")
        axes[r, 2].set_title(f"Terrain channel {terrain_idx[1]}")
        axes[r, 3].imshow(terrain_response[0, 0].detach().cpu().numpy(), cmap="viridis")
        axes[r, 3].set_title("Learned terrain response")
        for c in range(4):
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(f"{group} | idx={idx}", rotation=0, labelpad=45, va="center", fontsize=8)

    fig.suptitle("Terrain Inputs and Learned Terrain Response on Final Test Examples", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "20_FINAL_TEST_TerrainInputs_Response")


def fig_21_reconstruction_examples(case_groups, ae_model, dataset, metrics):
    if ae_model is None:
        return
    selected = []
    for group in ["TP", "TN", "FP", "FN"]:
        for idx in case_groups[group][:2]:
            selected.append((group, int(idx)))
    if not selected:
        return

    fig, axes = plt.subplots(len(selected), 3, figsize=(10.5, 3.0 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, 0)

    for r, (group, idx) in enumerate(selected):
        img, _ = get_preprocessed_sample(dataset, idx)
        img_b = img.unsqueeze(0).to(config.device)
        with torch.no_grad():
            recon, _, _ = ae_model(img_b)
        recon = recon[0].detach().cpu()
        orig_preview, preview_label = get_preview_rgb(img)
        recon_preview, _ = get_preview_rgb(recon)
        err = np.abs(orig_preview - recon_preview).mean(axis=2)

        axes[r, 0].imshow(orig_preview)
        axes[r, 0].set_title("Input " + preview_label)
        axes[r, 1].imshow(recon_preview)
        axes[r, 1].set_title("AE reconstruction")
        axes[r, 2].imshow(err, cmap="inferno")
        axes[r, 2].set_title("Preview reconstruction error")
        for c in range(3):
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(f"{group} | idx={idx}", rotation=0, labelpad=45, va="center", fontsize=8)

    fig.suptitle("Autoencoder Reconstruction Examples from the Frozen AE Checkpoint", fontsize=13)
    fig.tight_layout()
    save_figure(fig, "21_FINAL_TEST_AE_ReconstructionExamples")


def fig_22_score_vs_mask_ratio(model, dataset, metrics):
    # Ground-truth positive-mask ratio is available because this dataset includes masks.
    ratios = np.zeros(len(dataset), dtype=np.float64)
    for i in range(len(dataset)):
        _, mask = get_preprocessed_sample(dataset, i)
        ratios[i] = float(mask.mean().item())

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    y = metrics["labels"]
    ax.scatter(ratios[y == 0] * 100, metrics["scores"][y == 0], s=18, alpha=0.6, label="Normal")
    ax.scatter(ratios[y == 1] * 100, metrics["scores"][y == 1], s=22, alpha=0.7, label="Landslide")
    ax.axhline(metrics["threshold"], linestyle="--", linewidth=1.5, label="Frozen score threshold")
    ax.axvline(5.0, linestyle=":", linewidth=1.5, label="5% image-label rule")
    ax.set_xlabel("Positive mask area (%)")
    ax.set_ylabel("Squared center distance")
    ax.set_title("Final Test Score versus Positive Mask Area")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "22_FINAL_TEST_Score_vs_MaskPositiveArea")


# =============================================================================
# 7. EXPORT TABLES / MANIFEST
# =============================================================================

def export_metrics(metrics, test_imgs, test_annos):
    summary = {
        "ROC_AUC": metrics["roc_auc"],
        "AP": metrics["ap"],
        "Accuracy": metrics["accuracy"],
        "Balanced_Accuracy": metrics["ba"],
        "Recall": metrics["recall"],
        "Specificity": metrics["specificity"],
        "Precision": metrics["precision"],
        "NPV": metrics["npv"],
        "F1": metrics["f1"],
        "MCC": metrics["mcc"],
        "Threshold": metrics["threshold"],
        "TN": metrics["tn"],
        "FP": metrics["fp"],
        "FN": metrics["fn"],
        "TP": metrics["tp"],
    }
    pd.DataFrame([summary]).to_csv(
        OUTPUT_DIR / "FINAL_TEST_visualization_metrics.csv", index=False, encoding="utf-8-sig"
    )
    with open(OUTPUT_DIR / "FINAL_TEST_visualization_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    per_sample = pd.DataFrame({
        "index": np.arange(len(metrics["labels"])),
        "image_path": list(test_imgs),
        "mask_path": list(test_annos),
        "true_label": metrics["labels"],
        "anomaly_score": metrics["scores"],
        "frozen_validation_threshold": metrics["threshold"],
        "pred_label": metrics["pred"],
        "correct": (metrics["labels"] == metrics["pred"]).astype(np.int64),
    })
    per_sample.to_csv(
        OUTPUT_DIR / "FINAL_TEST_visualization_per_sample.csv", index=False, encoding="utf-8-sig"
    )


def export_feature_cache(latent, terrain, labels, scores, threshold):
    np.savez_compressed(
        OUTPUT_DIR / "FINAL_TEST_feature_cache.npz",
        latent_512=latent,
        terrain_embedding_32=terrain,
        labels=labels,
        scores=scores,
        threshold=np.asarray([threshold], dtype=np.float64),
    )


def export_manifest():
    rows = [
        (1, "01_FINAL_TEST_ROC", "ROC curve with frozen operating point", "Main result"),
        (2, "02_FINAL_TEST_PR", "Precision–recall curve with AP", "Main result"),
        (3, "03_FINAL_TEST_ConfusionMatrix_Counts", "Confusion matrix counts", "Main result"),
        (4, "04_FINAL_TEST_ConfusionMatrix_Normalized", "Normalized confusion matrix", "Main result"),
        (5, "05_FINAL_TEST_ScoreDistribution", "Normal/Landslide anomaly-score distributions", "Strongly recommended"),
        (6, "06_FINAL_TEST_ScoreBoxplot", "Score boxplot", "Supplementary"),
        (7, "07_FINAL_TEST_ScoreViolin", "Score violin plot", "Supplementary"),
        (8, "08_FINAL_TEST_ScoreStrip", "Per-sample score strip plot", "Supplementary"),
        (9, "09_FINAL_TEST_SortedScores", "Sorted anomaly scores", "Useful diagnostic"),
        (10, "10_FINAL_TEST_MetricsSummary", "Summary of principal Test metrics", "Optional"),
        (11, "11_FINAL_TEST_Latent_tSNE", "512-D latent t-SNE", "Interpretability"),
        (12, "12_FINAL_TEST_Latent_PCA", "512-D latent PCA", "Interpretability"),
        (13, "13_FINAL_TEST_TerrainEmbedding_tSNE", "32-D terrain embedding t-SNE", "Interpretability"),
        (14, "14_FINAL_TEST_TerrainEmbedding_PCA", "32-D terrain embedding PCA", "Interpretability"),
        (15, "15_FINAL_TEST_Representative_TP", "Representative true positives", "Case study"),
        (16, "16_FINAL_TEST_Representative_TN", "Representative true negatives", "Case study"),
        (17, "17_FINAL_TEST_Representative_FP", "Representative false positives", "Case study"),
        (18, "18_FINAL_TEST_Representative_FN", "Representative false negatives", "Case study"),
        (19, "19_FINAL_TEST_MixedRepresentativeCases", "Mixed TP/TN/FP/FN cases", "Strongly recommended"),
        (20, "20_FINAL_TEST_TerrainInputs_Response", "Terrain channels and learned terrain response", "Mechanism figure"),
        (21, "21_FINAL_TEST_AE_ReconstructionExamples", "AE reconstructions from frozen AE checkpoint", "Optional"),
        (22, "22_FINAL_TEST_Score_vs_MaskPositiveArea", "Score versus mask-positive area", "Supplementary diagnostic"),
    ]
    pd.DataFrame(rows, columns=["No", "FileStem", "Content", "RecommendedUse"]).to_csv(
        OUTPUT_DIR / "FIGURE_MANIFEST.csv", index=False, encoding="utf-8-sig"
    )


# =============================================================================
# 8. MAIN
# =============================================================================

def main():
    print(f"\nOutput directory : {OUTPUT_DIR.resolve()}")
    print(f"Device           : {config.device}")

    model, ae_model, threshold, artifact = load_frozen_artifacts()
    print(f"Frozen threshold : {threshold:.12g}")

    test_imgs, test_annos, test_labels, test_dataset, test_loader = build_final_test_loader()

    print("\nRunning ONE frozen Final Test forward pass for visualization features...")
    scores, labels, latent, terrain = collect_all_outputs(model, test_loader)

    if not np.array_equal(labels, test_labels):
        raise RuntimeError("Dataset labels and DataLoader labels are not in identical order.")

    metrics = calculate_metrics(scores, labels, threshold)
    verify_against_existing_outputs(scores, labels, threshold, metrics["pred"])

    print("\nFinal Test metrics reproduced by visualization script:")
    print(f"  ROC-AUC           = {metrics['roc_auc']:.4f}")
    print(f"  AP                = {metrics['ap']:.4f}")
    print(f"  Accuracy          = {metrics['accuracy']:.4f}")
    print(f"  Balanced Accuracy = {metrics['ba']:.4f}")
    print(f"  Recall            = {metrics['recall']:.4f}")
    print(f"  Specificity       = {metrics['specificity']:.4f}")
    print(f"  F1                = {metrics['f1']:.4f}")
    print(f"  MCC               = {metrics['mcc']:.4f}")
    print(f"  TN/FP/FN/TP       = {metrics['tn']}/{metrics['fp']}/{metrics['fn']}/{metrics['tp']}")

    export_metrics(metrics, test_imgs, test_annos)
    export_feature_cache(latent, terrain, labels, scores, threshold)

    # 1–10: standard result plots
    fig_01_roc(metrics)
    fig_02_pr(metrics)
    fig_03_confusion_counts(metrics)
    fig_04_confusion_normalized(metrics)
    fig_05_score_hist(metrics)
    fig_06_score_box(metrics)
    fig_07_score_violin(metrics)
    fig_08_score_strip(metrics)
    fig_09_sorted_scores(metrics)
    fig_10_metrics_bar(metrics)

    # 11–14: representation plots
    fig_11_latent_tsne(latent, labels)
    fig_12_latent_pca(latent, labels)
    fig_13_terrain_tsne(terrain, labels)
    fig_14_terrain_pca(terrain, labels)

    # 15–22: representative / mechanism plots
    case_groups = choose_case_indices(
        metrics["scores"], metrics["labels"], metrics["pred"], metrics["threshold"],
        k=CASES_PER_GROUP,
    )
    fig_15_to_18_case_galleries(case_groups, model, test_dataset, test_imgs, metrics)
    fig_19_mixed_cases(case_groups, model, test_dataset, metrics)
    fig_20_terrain_inputs_and_response(case_groups, model, test_dataset, metrics)
    fig_21_reconstruction_examples(case_groups, ae_model, test_dataset, metrics)
    fig_22_score_vs_mask_ratio(model, test_dataset, metrics)

    export_manifest()

    print("\n" + "=" * 100)
    print("FINAL TEST VISUALIZATION COMPLETE")
    print("=" * 100)
    print(f"Figures saved to: {OUTPUT_DIR.resolve()}")
    print("No training, center recomputation, model selection, or threshold tuning was performed.")
    print("=" * 100)

    # release GPU memory
    del model
    if ae_model is not None:
        del ae_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
