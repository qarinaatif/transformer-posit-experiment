# Penn Treebank (PTB) Dataset Inspection Report & Tokenization Policy

## 1. Dataset Inspection Statistics

| Dataset Split | Sentence / Line Count | Total Tokens | Unique Tokens | `<unk>` Occurrences | `<eos>` in Raw Text | Uppercase Tokens |
|---|---|---|---|---|---|---|
| **Training (`ptb.train.txt`)** | 42,068 | 887,521 | 9,999 | 45,020 | 0 | Only `'N'` (32,481 times) |
| **Validation (`ptb.valid.txt`)** | 3,370 | 70,390 | 6,021 | 3,485 | 0 | Only `'N'` (2,603 times) |
| **Test (`ptb.test.txt`)** | 3,761 | 78,669 | 6,048 | 4,794 | 0 | Only `'N'` (2,523 times) |

### Key Observations:
1. **Punctuation & Pre-tokenization**: Words and punctuation (like commas, periods, dollar signs) are already separated by whitespace.
2. **Casing**: All words are lowercased, except the special token `'N'`, which represents numbers / numerical values in PTB.
3. **Special Tokens in Raw**:
   - `<unk>` already exists in the raw corpus (45,020 times in training).
   - `<eos>` is **not** present in the raw text. In standard PTB language modelling (Mikolov, Zaremba), each newline indicates a sentence boundary, and an `<eos>` token is appended to each sentence.
4. **Vocabulary Size**: Training raw text contains 9,999 unique tokens. With `<eos>` appended, the standard PTB vocabulary size becomes exactly **10,000**.

---

## 2. Tokenization & Preprocessing Policy

1. **Word-Level Tokenization**: Whitespace-delimited tokens as provided by PTB.
2. **Vocabulary Construction**:
   - Built strictly from `ptb.train.txt`.
   - Special tokens: `<unk>` (already exists in train) and `<eos>` (end-of-sentence marker appended to each line).
   - Expected vocabulary size: 10,000 tokens.
3. **Sentence Boundaries**:
   - Each non-empty line represents one sentence.
   - An `<eos>` token is appended to the end of each sentence during encoding.
4. **Out-of-Vocabulary (OOV) Tokens**:
   - Any token in validation or test data not present in the training vocabulary is mapped to `<unk>`.
5. **Consistency Guarantee**:
   - The same `vocab.txt` mapping is used across all splits and for all numerical representations (FP32, FP16, Posit16).
