#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <string>
#include <vector>
#include <stdexcept>
#include <iostream>

struct Batch {
    // Flattened batch matrices of size (batchSize, seqLen)
    // Row-major order: index = b * seqLen + t
    std::vector<int> inputs;
    std::vector<int> targets;
    size_t batchSize;
    size_t seqLen;
};

class DataLoader {
public:
    DataLoader(const std::string& tokenIdsFile, size_t batchSize, size_t seqLen, size_t vocabSize);

    // Reset iterator to the start of the dataset
    void reset();

    // Check if more complete batches are available
    bool hasNext() const;

    // Retrieve the next batch with shifted inputs and targets
    Batch nextBatch();

    // Dataset statistics
    size_t getTotalTokens() const { return tokens.size(); }
    size_t getNumBatches() const { return numBatches; }
    size_t getBatchSize() const { return batchSize; }
    size_t getSeqLen() const { return seqLen; }
    size_t getVocabSize() const { return vocabSize; }

    // Validation utility to check token ID bounds and input-target shift correctness
    bool validate(std::string& errorMsg) const;

private:
    std::vector<int> tokens;
    size_t batchSize;
    size_t seqLen;
    size_t vocabSize;
    size_t numBatches;
    size_t currentBatchIdx;

    void loadTokenIds(const std::string& tokenIdsFile);
};

#endif // DATA_LOADER_H
