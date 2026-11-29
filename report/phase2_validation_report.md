# Phase 2 Validation Report: Dataset Preprocessing & Vocabulary Construction

## 1. Executive Summary
Phase 2 establishes the numerical tokenization pipeline that converts the raw Penn Treebank (PTB) text files into exact integer sequence representations for the C++ Transformer. 

Crucially, all five primary formats (FP32, IEEE FP16 with subnormals, cfloat16 without subnormals, bfloat16, and Posit16) use the same deterministic token streams and input-target batches. Double is an optional diagnostic reference.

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
| **Fixed Sequence Length** | **PASSED** | Phase 2 originally used sequence length $64$ and batch size $16$. The current model experiment uses sequence length $128$. |
| **Raw Files Intact** | **PASSED** | `data/raw/ptb.*.txt` files remain strictly unmodified. |

---

## 3. Dataset & Batching Statistics

| Dataset Split | Token File | Total Tokens | Stride / SeqLen | Batches (Batch Size = 16, SeqLen = 64) |
|---|---|---|---|---|
| **Training** | `train_ids.txt` | 929,589 | 64 | 907 batches (928,768 tokens) |
| **Validation** | `valid_ids.txt` | 73,760 | 64 | 72 batches (73,728 tokens) |
| **Test** | `test_ids.txt` | 82,430 | 64 | 80 batches (81,920 tokens) |

---

## Current GPT Experiment Batching

The table above records the original Phase 2 batch size of 16 and sequence length of 64. The current GPT experiment uses batch size 16 and sequence length 128, so its full-split batch counts differ:

| Dataset Split | Total Tokens | Current Sequence Length | Current Complete Batches |
|---|---:|---:|---:|
| **Training** | 929,589 | 128 | 453 |
| **Validation** | 73,760 | 128 | 36 |
| **Test** | 82,430 | 128 | 40 |

The loader uses only complete batches; it does not create a smaller final batch. A full training epoch therefore has 453 optimizer steps at the current settings.

---

## 4. Next-Token Prediction Formulation
For each current-model sequence $b$ in a batch at step $t \in [0, 127]$:
\[
X_b = [x_0, x_1, x_2, \dots, x_{127}]
\]
\[
Y_b = [x_1, x_2, x_3, \dots, x_{128}]
\]
where $Y_b[t] = X_b[t+1]$ for all $t < 128$.
The causal attention mask constructed in Phase 3 will ensure token $t$ attends only to positions $\le t$.
