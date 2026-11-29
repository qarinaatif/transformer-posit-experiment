
#include "data_loader.h"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

DataLoader::DataLoader(
    const std::string& tokenIdsFile,
    std::size_t batchSize,
    std::size_t seqLen,
    std::size_t vocabSize
)
    : batchSize(batchSize),
      seqLen(seqLen),
      vocabSize(vocabSize) {

    if (batchSize == 0 || seqLen == 0 || vocabSize == 0) {
        throw std::invalid_argument(
            "Batch size, sequence length and vocabulary size must be positive."
        );
    }

    if (batchSize > std::numeric_limits<std::size_t>::max() / seqLen) {
        throw std::length_error("Batch dimensions are too large.");
    }

    loadTokenIds(tokenIdsFile);

    const std::size_t tokensPerBatch = batchSize * seqLen;

    if (tokens.size() >= tokensPerBatch + 1) {
        numBatches = (tokens.size() - 1) / tokensPerBatch;
    }
}

void DataLoader::loadTokenIds(const std::string& tokenIdsFile) {

    tokens.clear();

    std::ifstream file(tokenIdsFile);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open token IDs file: " + tokenIdsFile
        );
    }

    long long id;

    while (file >> id) {

        if (id < 0 ||
            static_cast<unsigned long long>(id) >
                static_cast<unsigned long long>(
                    std::numeric_limits<int>::max()
                )) {
            throw std::runtime_error("Invalid token ID in dataset.");
        }

        tokens.push_back(static_cast<int>(id));
    }

    if (!file.eof()) {
        throw std::runtime_error(
            "Invalid data found in token IDs file: " + tokenIdsFile
        );
    }

    if (tokens.empty()) {
        throw std::runtime_error("Token IDs file is empty.");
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
        throw std::out_of_range("No more batches available.");
    }

    Batch batch;

    batch.batchSize = batchSize;
    batch.seqLen = seqLen;

    batch.inputs.resize(batchSize * seqLen);
    batch.targets.resize(batchSize * seqLen);

    for (std::size_t b = 0; b < batchSize; ++b) {

        const std::size_t offset =
            (currentBatchIdx * batchSize + b) * seqLen;

        for (std::size_t t = 0; t < seqLen; ++t) {

            const std::size_t index = b * seqLen + t;

            batch.inputs[index] = tokens[offset + t];

            batch.targets[index] = tokens[offset + t + 1];
        }
    }

    ++currentBatchIdx;

    return batch;
}

std::size_t DataLoader::getTotalTokens() const {
    return tokens.size();
}

std::size_t DataLoader::getNumBatches() const {
    return numBatches;
}

std::size_t DataLoader::getBatchSize() const {
    return batchSize;
}

std::size_t DataLoader::getSeqLen() const {
    return seqLen;
}

std::size_t DataLoader::getVocabSize() const {
    return vocabSize;
}

bool DataLoader::validate(std::string& errorMsg) const {

    if (tokens.empty()) {
        errorMsg = "Dataset is empty.";
        return false;
    }

    for (std::size_t i = 0; i < tokens.size(); ++i) {

        if (tokens[i] < 0 ||
            static_cast<std::size_t>(tokens[i]) >= vocabSize) {

            errorMsg =
                "Token ID out of bounds at index " +
                std::to_string(i);

            return false;
        }
    }

    if (numBatches == 0) {

        errorMsg = "Not enough tokens to create one complete batch.";

        return false;
    }

    errorMsg =
        "Validation passed. Tokens: " +
        std::to_string(tokens.size()) +
        ", Batches: " +
        std::to_string(numBatches);

    return true;
}
