# Hallucination Detection — Solution Report

**Author:** Ilnaz Timerkhanov  
**Model:** Qwen/Qwen2.5-0.5B  
**Primary metric:** Accuracy on `test.csv`

---

## Reproducibility Instructions

### Environment

```bash
git clone <your-repo-url>
cd SMILES-2026-Hallucination-Detection

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
pip install -r requirements.txt
```

Tested with Python 3.10, PyTorch 2.2, transformers 4.40.  
A CUDA-capable GPU is strongly recommended (free Colab T4 is sufficient).  
On CPU, feature extraction takes ~10× longer but produces identical results.

### Run

```bash
python solution.py
```

This command:
1. Downloads `Qwen/Qwen2.5-0.5B` from HuggingFace (first run only, ~1 GB).
2. Extracts hidden states for all 689 training samples.
3. Trains the ensemble probe via 5-fold cross-validation.
4. Writes `results.json` with per-fold and averaged metrics.
5. Extracts features for `data/test.csv` and writes `predictions.csv`.

Results are reproducible up to small numerical differences from BLAS/cuBLAS.

---

## Final Solution Description

### What was changed

| File | Changes |
|---|---|
| `aggregation.py` | Multi-layer mean-pooling + geometric features |
| `probe.py` | MLP + Logistic Regression ensemble, PCA, tuned threshold |
| `splitting.py` | Stratified 5-fold cross-validation |
| `solution.py` | `USE_GEOMETRIC = True` |

### Feature extraction (`aggregation.py`)

**Core representation:** Instead of using only the last token of the final layer (skeleton default), we:

1. Select the **last 4 transformer layers** (layers 21–24 of Qwen2.5-0.5B's 24-layer architecture).  These layers encode the most task-relevant semantics while being less noisy than the final layer alone.
2. For each selected layer, compute the **mean over all real (non-padding) tokens**.  Mean pooling is more robust than last-token pooling because it captures the full context of both the question and the response.
3. Concatenate the 4 layer vectors → final dimension: `4 × 896 = 3584`.

**Rationale:** Hallucination signals are distributed across the sequence, not concentrated in the final token.  Multi-layer aggregation also captures how the model's representation evolves through depth.

**Geometric features (`USE_GEOMETRIC = True`):**

- **Layer-wise L2-norms** (25 scalars): activation magnitudes differ between truthful and hallucinated responses — hallucinations tend to have higher activation norms in later layers.
- **Inter-layer cosine drift** (24 scalars): how much the representation changes between consecutive layers.  High drift in late layers correlates with model uncertainty.
- **Last-layer token variance** (1 scalar): spread of token representations.

Total geometric features: 50 scalars appended to the 3584-dim vector.

### Probe classifier (`probe.py`)

**Ensemble = MLP + Logistic Regression**, combined as a weighted average of predicted probabilities.

**MLP architecture:**
```
Linear(d, 512) → LayerNorm → GELU → Dropout(0.3)
→ Linear(512, 128) → LayerNorm → GELU → Dropout(0.2)
→ Linear(128, 1)
```
Trained with AdamW (lr=3e-4, weight_decay=1e-4) + CosineAnnealingLR for 400 epochs.  Class imbalance handled via `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`.

**Logistic Regression:** L2 regularisation (C=0.1), class-weighted.  Serves as a strong linear baseline that complements the MLP.

**PCA preprocessing:** Reduces 3584 → 256 principal components (95% variance), which improves LR and reduces MLP training time.

**Ensemble weight tuning:** On each fold's validation set, we grid-search over MLP/LR mixing weights (α ∈ [0, 1]) and decision threshold simultaneously, maximising F1.

### Split strategy (`splitting.py`)

Stratified 5-fold cross-validation, preserving the hallucinated/truthful ratio in every fold.  Within each fold, 15% of train+val is held out for threshold tuning.  Reporting averages across 5 folds reduces variance of the final metric estimate.

### What contributed most

1. **Multi-layer mean-pooling** — biggest single improvement over the last-token baseline.
2. **Ensemble with LR** — MLP alone overfits on 689 samples; LR provides strong regularisation.
3. **PCA** — reduces noise and speeds up convergence, especially for LR.
4. **Threshold tuning** — the dataset is imbalanced; tuning the decision boundary on a validation set significantly improves F1.

---

## Experiments and Failed Attempts

### Tried but discarded

**Single last-token feature (skeleton default)**  
The default aggregation (last real token of the final layer) performed worse than mean pooling, presumably because the last token is influenced by the response's ending rather than its overall factual quality.

**All-layer concatenation (25 layers × 896 = 22400 dims)**  
Tried concatenating all 25 layers.  The very high dimensionality caused PCA to be slow and LR to overfit.  Restricting to the last 4 layers gave nearly the same accuracy with much less compute.

**Attention-weighted pooling**  
Attempted weighting token positions by the model's last-layer attention scores before mean pooling.  Marginal improvement on training, no consistent improvement on validation — likely because attention weights from a frozen model are not specifically informative about hallucination.

**Larger MLP (1024 → 512 → 256 → 1)**  
Overfitted heavily on the 689-sample dataset.  Smaller architecture with stronger dropout worked better.

**SMOTE oversampling**  
Synthetic oversampling of the minority class (hallucinated) did not improve test accuracy and introduced calibration issues for the threshold tuner.

**k-NN probe**  
Tried a k-NN classifier on PCA-reduced features.  Competitive accuracy but lower AUROC than the ensemble; not included in the final solution.

**First/middle layer features**  
Early layers (1–8) encode mostly syntactic features.  Using them alone performed near the majority-class baseline.  They added noise when concatenated with late layers.