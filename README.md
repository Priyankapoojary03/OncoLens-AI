# OncoLens AI — Cyst Malignancy Classification from Ultrasound

**Classify a single ultrasound image as benign (non-cancerous) or malignant (cancerous).**

---

## Quick Start

```bash
cd oncolens-ai
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

### 1. Get training data

Download the [BUSI breast ultrasound dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) and organize it:

```
data/raw/
  benign/       ← benign cyst images
  malignant/    ← malignant/cancerous images
```

(You can exclude BUSI's `normal/` folder for binary classification.)

### 2. Preprocess & train

```bash
python src/preprocess.py --input data/raw --output data/processed
python src/train.py --data data/processed --arch resnet50 --epochs 30
python src/evaluate.py --data data/processed --checkpoint models/oncolens_resnet50_best.pt
```

### 3. Analyze a single image

**Web app (recommended):**

```bash
streamlit run app.py
```

Upload an ultrasound image and click **Analyze**.

**Command line:**

```bash
cd src
python predict.py --image ../data/processed/malignant/example.png \
  --checkpoint ../models/oncolens_resnet50_best.pt --gradcam
```

---

## Project Structure

```
oncolens-ai/
  app.py              ← Streamlit web UI (single-image upload)
  requirements.txt
  data/
    raw/              ← downloaded dataset
    processed/        ← preprocessed images
  src/
    preprocess.py     ← CLAHE, denoise, resize
    dataset.py        ← PyTorch DataLoader
    model.py          ← ResNet50 / EfficientNet / DenseNet
    train.py          ← training + early stopping
    evaluate.py       ← ROC, PR curves, confusion matrix
    inference.py      ← single-image prediction pipeline
    predict.py        ← CLI for one image
    gradcam.py        ← interpretability heatmaps
  models/             ← saved checkpoints
  results/            ← evaluation plots
```

---


## 1. Problem Framing

Ultrasound is the first-line imaging modality for many soft-tissue cysts
(breast, thyroid, ovarian). Radiologists already use structured risk
scales — BI-RADS (breast), TI-RADS (thyroid), O-RADS (ovarian) — based on
visual features like shape, margin irregularity, echogenicity, and
vascularity. OncoLens AI reframes this as a **binary image classification
problem**: learn those visual cues directly from pixels using a
convolutional neural network (CNN), rather than hand-coded scoring rules.

**Important scope note for the paper:** this is a decision-support /
research classifier, not a diagnostic device. Every public dataset in
this space is small (hundreds to a few thousand images), so the paper's
contribution should be framed around methodology, interpretability, and
honest benchmarking — not claiming clinical-grade accuracy.

---

## 2. Datasets (public, no data-access issues)

| Dataset | Modality | Classes | Size | Link/Search term |
|---|---|---|---|---|
| **BUSI** (Breast Ultrasound Images) | Breast US | normal / benign / malignant | ~780 images | "Breast Ultrasound Images Dataset BUSI" |
| **DDTI** | Thyroid US | benign / malignant nodules (TI-RADS annotated) | ~480 images | "DDTI thyroid ultrasound dataset" |
| **TDID / TN-SCUI2020** | Thyroid US | benign / malignant | ~3600+ images | "TN-SCUI2020 challenge dataset" |
| **OTU-2D (MMOTU)** | Ovarian US | 8 tumor types incl. cystic | ~1400 images | "MMOTU ovarian tumor ultrasound dataset" |

**Recommendation:** start with **BUSI** — it's the cleanest, most-cited,
easiest to get running end-to-end, and has an explicit benign/malignant
split. Once your pipeline works, swap in DDTI or MMOTU to show
generalization (great for a paper's "cross-dataset evaluation" section).

Expected folder layout after download (put this under `data/raw/`):
```
data/raw/
  benign/
    img001.png ...
  malignant/
    img045.png ...
  normal/            (BUSI only — exclude or use as a 3rd class)
```

---

## 3. Methodology

### 3.1 Preprocessing
- Resize to 224×224 (matches ImageNet pretrained backbones)
- Speckle-noise reduction (ultrasound-specific): median filter or CLAHE
  contrast enhancement — this is a genuine methodological contribution
  point for the paper (ablate with/without it)
- Normalize to backbone's expected mean/std
- Augmentation: rotation ±15°, horizontal flip, brightness/contrast
  jitter, slight zoom — cysts are mostly rotation/flip-invariant, so
  this is safe and effectively multiplies small datasets

### 3.2 Model
- Transfer learning from ImageNet: **ResNet50** or **EfficientNet-B0**
  as baseline (small dataset → don't train from scratch)
- Freeze backbone initially, train classifier head, then fine-tune last
  N blocks at low LR
- Class-imbalance handling: weighted cross-entropy or focal loss
  (malignant is usually the minority class)

### 3.3 Interpretability (important for a medical-AI paper)
- **Grad-CAM** heatmaps to show which image regions drove the
  prediction — lets you visually sanity-check the model is looking at
  the lesion, not artifacts
- Report failure cases with Grad-CAM overlays in the paper's discussion

### 3.4 Evaluation
Use metrics that matter clinically, not just accuracy:
- Sensitivity (recall on malignant) — catching cancer matters most
- Specificity
- AUC-ROC, AUC-PR (PR curve matters more under class imbalance)
- Confusion matrix
- 5-fold stratified cross-validation (small dataset → single split is
  not statistically convincing for a paper)

---

## 4. Suggested Paper Structure

1. Abstract
2. Introduction & clinical motivation
3. Related work (radiomics, prior CNN cyst/tumor classifiers, TI-RADS/BI-RADS/O-RADS)
4. Dataset & preprocessing
5. Methodology (architecture, training procedure, loss function)
6. Experiments (baseline vs. fine-tuned, ablations: with/without CLAHE, augmentation, focal loss)
7. Results (metrics table, ROC curves, Grad-CAM examples, confusion matrix)
8. Discussion (limitations: dataset size, single-center bias, generalization)
9. Ethical considerations (explicitly state: research tool, not for clinical use, no patient re-identification risk since datasets are de-identified)
10. Conclusion & future work

---

## 5. Repo Structure

```
oncolens-ai/
  README.md
  requirements.txt
  data/
    raw/            # downloaded dataset goes here
    processed/       # preprocessed images (generated)
  src/
    preprocess.py    # cleaning, CLAHE, resize
    dataset.py        # PyTorch Dataset + DataLoader
    model.py           # model factory (ResNet50/EfficientNet)
    train.py             # training loop, cross-validation
    evaluate.py            # metrics, ROC, confusion matrix
    inference.py           # single-image prediction
    predict.py               # CLI for one image
    gradcam.py               # interpretability heatmaps
  app.py             # Streamlit web UI
  models/            # saved checkpoints (generated)
  results/           # metrics, plots (generated)
  notebooks/         # exploratory analysis
```

---

## 6. Milestones (suggested timeline)

| Week | Task |
|---|---|
| 1 | Download BUSI, run `preprocess.py`, verify class balance & image quality |
| 2 | Get baseline ResNet50 training/validating on a single split |
| 3 | Add cross-validation, class-weighted loss, augmentation ablations |
| 4 | Add Grad-CAM, generate qualitative figures |
| 5 | Cross-dataset test (train on BUSI, test on DDTI or vice versa) — strong paper contribution |
| 6 | Write-up, error analysis, limitations section |

---

## 7. Ethical / Regulatory Notes for the Paper

- State clearly this is **not a diagnostic device** — no clinical claims
- All recommended datasets are **de-identified and public**, so no IRB
  needed for reuse, but say so explicitly in the paper
- Report dataset demographics/limitations if known (single-center bias
  is common in these public sets)
- Discuss false-negative risk (missed cancer) as the primary safety
  concern, more important than overall accuracy
