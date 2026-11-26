#include "../include/data_loader.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <cassert>

DataLoader::DataLoader(const std::string& tokenIdsFile, size_t batchSize, size_t seqLen, size_t vocabSize)
    : batchSize(batchSize), seqLen(seqLen), vocabSize(vocabSize), currentBatchIdx(0) {
    if (batchSize == 0 || seqLen == 0) {
        throw std::invalid_argument("batchSize and seqLen must be greater than zero.");
    }
    loadTokenIds(tokenIdsFile);

    // Number of tokens needed per batch is batchSize * seqLen
    // For autoregressive next-token prediction, targets are shifted by 1.
    // Each sequence b in a batch requires (seqLen + 1) contiguous tokens if contiguous,
    // or under continuous chunking with stride seqLen, we need:
    // offset + seqLen <= tokens.size() - 1 for the last sequence in the batch.
    size_t tokensPerBatch = batchSize * seqLen;
    if (tokens.size() > 1 && tokens.size() >= tokensPerBatch + 1) {
        numBatches = (tokens.size() - 1) / tokensPerBatch;
    } else {
        numBatches = 0;
    }
}

void DataLoader::loadTokenIds(const std::string& tokenIdsFile) {
    tokens.clear();
    std::ifstream file(tokenIdsFile);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open token IDs file: " + tokenIdsFile);
    }
    int id;
    while (file >> id) {
        tokens.push_back(id);
    }
}

void DataLoader::reset() {
    currentBatchIdx = 0;
}

bool DataLoader::hasNext() const {
    return currentBatchIdx < numBatches;
}

Batch DataLoader::nextBatch() {
    if (!hasNext()) {
        throw std::out_of_range("No more batches available in DataLoader.");
    }

    Batch batch;
    batch.batchSize = batchSize;
    batch.seqLen = seqLen;
    batch.inputs.resize(batchSize * seqLen);
    batch.targets.resize(batchSize * seqLen);

    // Each sequence b within batch currentBatchIdx spans:
    // offset = (currentBatchIdx * batchSize + b) * seqLen
    // input  = tokens[offset + 0 ... offset + seqLen - 1]
    // target = tokens[offset + 1 ... offset + seqLen]
    for (size_t b = 0; b < batchSize; ++b) {
        size_t offset = (currentBatchIdx * batchSize + b) * seqLen;
        for (size_t t = 0; t < seqLen; ++t) {
            size_t idx = b * seqLen + t;
            batch.inputs[idx] = tokens[offset + t];
            batch.targets[idx] = tokens[offset + t + 1];
        }
    }

    currentBatchIdx++;
    return batch;
}

bool DataLoader::validate(std::string& errorMsg) const {
    if (tokens.empty()) {
        errorMsg = "Dataset is empty.";
        return false;
    }

    // Check bounds: 0 <= token_ID < vocabSize
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (tokens[i] < 0 || static_cast<size_t>(tokens[i]) >= vocabSize) {
            errorMsg = "Token ID out of bounds at index " + std::to_string(i) +
                       ": " + std::to_string(tokens[i]) + " (allowed range [0, " +
                       std::to_string(vocabSize - 1) + "])";
            return false;
        }
    }

    if (numBatches == 0) {
        errorMsg = "Not enough tokens (" + std::to_string(tokens.size()) +
                   ") to form a single batch of batchSize " + std::to_string(batchSize) +
                   " and seqLen " + std::to_string(seqLen);
        return false;
    }

    errorMsg = "Validation passed: " + std::to_string(tokens.size()) +
               " tokens, " + std::to_string(numBatches) + " batches ready.";
    return true;
}

// Standalone runner & unit test for DataLoader with seqLen = 64
int main() {
    std::cout << "============================================================\n";
    std::cout << "Phase 2 DataLoader Validation (Sequence Length = 64)\n";
    std::cout << "============================================================\n";

    const size_t vocabSize = 10000;
    const size_t batchSize = 16;
    const size_t seqLen = 64;

    std::vector<std::pair<std::string, std::string>> datasets = {
        {"Train", "data/processed/train_ids.txt"},
        {"Validation", "data/processed/valid_ids.txt"},
        {"Test", "data/processed/test_ids.txt"}
    };

    for (const auto& [name, path] : datasets) {
        std::cout << "\n------------------------------------------------------------\n";
        std::cout << "Dataset: " << name << " (" << path << ")\n";
        std::cout << "Configuration: Batch Size = " << batchSize << ", Sequence Length = " << seqLen << "\n";

        DataLoader loader(path, batchSize, seqLen, vocabSize);

        std::string status;
        bool valid = loader.validate(status);
        std::cout << "Validation Status: " << status << "\n";
        if (!valid) {
            std::cerr << "FAIL: Validation failed for " << name << "\n";
            return 1;
        }

        std::cout << "Total Tokens: " << loader.getTotalTokens() << "\n";
        std::cout << "Available Batches: " << loader.getNumBatches() << "\n";

        // Inspect Batch 0
        Batch b0 = loader.nextBatch();
        assert(b0.batchSize == batchSize);
        assert(b0.seqLen == seqLen);
        assert(b0.inputs.size() == batchSize * seqLen);
        assert(b0.targets.size() == batchSize * seqLen);

        // Check target shifting across entire batch
        bool shiftCorrect = true;
        for (size_t b = 0; b < batchSize; ++b) {
            for (size_t t = 0; t < seqLen - 1; ++t) {
                if (b0.targets[b * seqLen + t] != b0.inputs[b * seqLen + t + 1]) {
                    shiftCorrect = false;
                    break;
                }
            }
        }
        std::cout << "Next-Token Prediction Shift Verification (target[t] == input[t+1]): "
                  << (shiftCorrect ? "PASSED" : "FAILED") << "\n";
        if (!shiftCorrect) {
            std::cerr << "FAIL: Shift verification failed in batch 0 of " << name << "\n";
            return 1;
        }

        // Display sample first 8 tokens of sequence 0
        std::cout << "Sample Sequence 0 (first 8 tokens):\n";
        std::cout << "  Input:  ";
        for (size_t t = 0; t < 8; ++t) std::cout << std::setw(5) << b0.inputs[t] << " ";
        std::cout << "\n  Target: ";
        for (size_t t = 0; t < 8; ++t) std::cout << std::setw(5) << b0.targets[t] << " ";
        std::cout << "\n";
    }

    std::cout << "\n============================================================\n";
    std::cout << "All Phase 2 DataLoader checks PASSED successfully!\n";
    std::cout << "============================================================\n";
    return 0;
}
