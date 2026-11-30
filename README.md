# Transformer Posit Experiment

C++ decoder-only GPT experiments on the Penn Treebank dataset, comparing
FP32, IEEE FP16, cfloat16 without subnormals, bfloat16, and Posit16.

## Requirements

- MSYS2 UCRT64 with `g++`
- Git
- Universal library (included as a pinned submodule)

Clone the repository and initialize Universal:

```bash
git clone --recurse-submodules https://github.com/qarinaatif/transformer-posit-experiment.git
cd transformer-posit-experiment
```

## Build

Run from the repository root in an MSYS2 UCRT64 terminal:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic \
  -Iinclude -Iconfig \
  -Ithird_party/universal/include \
  -Ithird_party/universal/include/sw \
  src/main.cpp src/data_loader.cpp \
  -o trans_posit_check.exe
```

## One-batch smoke test

This runs one FP32 training batch and one batch each of validation and test.
It checks that the build, dataset paths, and logging work; it is not a full
training run or a performance comparison.

```bash
./trans_posit_check.exe --format fp32 --epochs 1 \
  --max-train-batches 1 --max-eval-batches 1
```

Run logs are written under `experiments/gpt2_preln_dropout01/` with a
timestamped run ID. The run summary is appended to
`report/gpt2_preln_dropout01_training_runs.csv`.

Do not begin multi-epoch experiments until one-batch smoke tests have passed
for each arithmetic format and a complete one-epoch run has been verified.