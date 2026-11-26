# Phase 2 Validation Report: Dataset Preprocessing & Vocabulary Construction

## 1. Executive Summary
Phase 2 establishes the numerical tokenization pipeline that converts the raw Penn Treebank (PTB) text files into exact integer sequence representations for the C++ Transformer. 

Crucially, **FP32, FP16, and Posit16** experiments will run on **the exact same deterministic token streams and input-target batches**, guaranteeing that experimental differences arise solely from arithmetic representation rather than data variance.

---

## 2. Validation Checklist Verification

| Requirement / Check | Status | Verification Details |
|---|---|---|
| **Vocabulary Uniqueness** | **PASSED** | Exactly 10,000 distinct tokens in `data/processed/vocab.txt`. Zero duplicates. |
| **Token ID Range** | **PASSED** | For all splits: $0 \le \text{token\_ID} < 10,000$. Fits embedding dimension lookup. |
| **Special Tokens** | **PASSED** | `<unk>` registered at ID `0`; `<eos>` registered at ID `9999`. |
| **Vocabulary Isolation** | **PASSED** | Vocabulary built strictly from `ptb.train.txt`. No validation or test leakage. |
| **Dataset Consistency** | **PASSED** | Train, validation, and test sets are encoded using the identical vocabulary. |
| **Causal Target Shift** | **PASSED** | Strictly verified: $\text{Target}[t] = \text{Input}[t+1]$ across all batches. |
| **Fixed Sequence Length** | **PASSED** | Sequence length configured to $64$, with batch size $16$ (provisional Phase 2 setting). |
| **Raw Files Intact** | **PASSED** | `data/raw/ptb.*.txt` files remain strictly unmodified. |

---

## 3. Dataset & Batching Statistics

| Dataset Split | Token File | Total Tokens | Stride / SeqLen | Batches (Batch Size = 16, SeqLen = 64) |
|---|---|---|---|---|
| **Training** | `train_ids.txt` | 929,589 | 64 | 907 batches (928,768 tokens) |
| **Validation** | `valid_ids.txt` | 73,760 | 64 | 72 batches (73,728 tokens) |
| **Test** | `test_ids.txt` | 82,430 | 64 | 80 batches (81,920 tokens) |

---

## 4. Next-Token Prediction Formulation
For each sequence $b$ in a batch at sequence step $t \in [0, 63]$:
\[
X_b = [x_0, x_1, x_2, \dots, x_{63}]
\]
\[
Y_b = [x_1, x_2, x_3, \dots, x_{64}]
\]
where $Y_b[t] = X_b[t+1]$ for all $t < 63$.
The causal attention mask constructed in Phase 3 will ensure token $t$ attends only to positions $\le t$.
