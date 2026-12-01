# ABCP_finder

Anti-breast-cancer peptide (ABCP) prediction using embeddings from pretrained protein language models.

Peptide sequences are embedded with **ProtBERT** and **ESM2**, and the resulting fixed-length vectors are classified by multi-layer perceptrons trained on a cluster-split dataset of 885 sequences. A command-line tool wraps the trained models for batch screening.

---

## Attribution

This is collaborative research carried out with my mentor, [@darkest-opson](https://github.com/darkest-opson). The original repositories are
[ABCP_finder](https://github.com/darkest-opson/ABCP_finder) and
[abcp_finder_module](https://github.com/darkest-opson/abcp_finder_module);
this repository consolidates both into a single documented project and is published with permission.

**My contribution:** _TODO — describe the parts you worked on (e.g. dataset curation, embedding generation, MLP training and hyperparameter search, the evaluation suite, the CLI tool, documentation). Keep this specific and accurate._

---

## Results

Held-out test set (61 ABCP, 117 non-ABCP). Decision thresholds tuned on the training set using Youden's J statistic, not left at the 0.5 default.

| Metric | ProtBERT | ESM2 |
|---|---|---|
| Accuracy | **0.938** | 0.921 |
| AUC | **0.967** | 0.947 |
| F1 score | **0.906** | 0.877 |
| MCC | **0.862** | 0.824 |
| Precision | 0.946 | 0.943 |
| Recall | 0.869 | 0.820 |
| Specificity | 0.974 | 0.974 |
| Brier score | 0.063 | 0.061 |
| Tuned threshold | 0.6552 | 0.6400 |

ProtBERT embeddings outperform ESM2 on every headline metric here, despite ESM2 being the larger model.

Raw metric files: [`training/ProtBERT_test_metrics.csv`](training/ProtBERT_test_metrics.csv), [`training/ESM_test_metrics.csv`](training/ESM_test_metrics.csv).

---

## Guarding against data leakage

Peptide datasets contain many near-duplicate sequences. A random train/test split scatters near-identical peptides across both sides and inflates test scores, because the model is effectively scored on sequences it has already seen.

This project avoids that:

1. Sequences are clustered with **CD-HIT**.
2. Whole clusters — never individual sequences — are assigned to one of 5 folds ([`data/abcp_train_test_split.py`](data/abcp_train_test_split.py)).
3. The resulting split is verified by computing the pairwise train–test identity distribution and confirming it stays below **30%** ([`data/identity_check.py`](data/identity_check.py)).

The reported metrics therefore reflect generalisation to genuinely dissimilar sequences.

---

## Dataset

| Class | Clustered | Train | Test |
|---|---|---|---|
| ABCP | 301 | 240 | 61 |
| Non-ABCP | 584 | 467 | 117 |

FASTA files are in [`data/`](data/). Precomputed embedding matrices are in [`embeddings/`](embeddings/), so the classifiers can be retrained without access to a GPU.

---

## Models

| Component | Source |
|---|---|
| ProtBERT | [`Rostlab/prot_bert`](https://huggingface.co/Rostlab/prot_bert) |
| ESM2 | [`facebook/esm2_t33_650M_UR50D`](https://huggingface.co/facebook/esm2_t33_650M_UR50D) |
| Classifier | MLP (2 hidden layers, 128 units, batch norm, dropout 0.1), PyTorch |

Embeddings are mean-pooled over the sequence dimension. For ESM2 the special start and end tokens are excluded from pooling. Architecture and the tuned threshold are stored inside each checkpoint, so inference reproduces the trained model without hardcoded assumptions.

---

## Installation

```bash
git clone https://github.com/Tanushree0312/abcp-finder.git
cd abcp-finder

conda create -n abcp_finder python=3.10
conda activate abcp_finder

pip install -r requirements.txt
```

For GPU support, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Usage

```bash
python ABCP_finder.py -i example/sample.fasta
```

### Arguments

| Argument | Description | Default |
|---|---|---|
| `-i, --input` | Input FASTA file | required |
| `-m, --model` | `protbert`, `esm` or `both` | `both` |
| `-o, --output` | Output CSV path | `ABCP_predictions.csv` |
| `-d, --device` | `auto`, `cpu` or `gpu` | `auto` |

`auto` selects CUDA when available and falls back to CPU. Requesting `gpu` on a machine without CUDA warns and continues on CPU rather than failing.

### Examples

```bash
# Both models
python ABCP_finder.py -i peptides.fasta -m both -o predictions.csv

# ProtBERT only, forced GPU
python ABCP_finder.py -i peptides.fasta -m protbert -d gpu
```

### Input

```fasta
>peptide_1
GIMSLFKGVLKTAGKHVAG
>peptide_2
KLLKLLKKLLKLLKKK
```

### Output

A CSV with one row per input sequence, carrying class probabilities and a binary call per model:

| Sequence_ID | Sequence | ProtBERT_ABCP_probability | ProtBERT_prediction |
|---|---|---|---|
| peptide_1 | GIMSLFKGVLKTAGKHVAG | 0.9213 | 1 |
| peptide_2 | KLLKLLKKLLKLLKKK | 0.1342 | 0 |

`1` = predicted ABCP, `0` = predicted non-ABCP.

---

## Repository layout

```
abcp-finder/
├── ABCP_finder.py              # CLI predictor
├── data/                       # FASTA datasets, cluster-aware splitting, leakage check
├── embeddings/                 # Precomputed ProtBERT / ESM2 embedding matrices
├── notebooks/                  # 01 dataset prep → 04 final validation
├── training/                   # MLP training scripts and test metrics
├── models/                     # Trained checkpoints (protbert/, esm/)
└── example/sample.fasta
```

## Reproducing

```bash
# 1. Cluster-aware train/test split (requires CD-HIT .clstr files)
cd data && python abcp_train_test_split.py && python nonabcp_train_test_split.py

# 2. Verify train-test identity stays below 30%
python identity_check.py

# 3. Generate embeddings — see notebooks/02 and notebooks/03

# 4. Train classifiers from the precomputed embeddings
cd ../training && python train_protbert_mlp.py && python train_esm_mlp.py
```

---

## Licence

MIT — see [LICENSE](LICENSE).
