
#ifndef DATA_LOADER_H
#define DATA_LOADER_H

#include <cstddef>
#include <string>
#include <vector>

struct Batch {
    std::vector<int> inputs;
    std::vector<int> targets;

    std::size_t batchSize;
    std::size_t seqLen;
};

class DataLoader {
public:
    DataLoader(
        const std::string& tokenIdsFile,
        std::size_t batchSize,
        std::size_t seqLen,
        std::size_t vocabSize
    );

    void reset();

    bool hasNext() const;

    Batch nextBatch();

    std::size_t getTotalTokens() const;
    std::size_t getNumBatches() const;
    std::size_t getBatchSize() const;
    std::size_t getSeqLen() const;
    std::size_t getVocabSize() const;

    bool validate(std::string& errorMsg) const;

private:
    std::vector<int> tokens;

    std::size_t batchSize;
    std::size_t seqLen;
    std::size_t vocabSize;

    std::size_t numBatches = 0;
    std::size_t currentBatchIdx = 0;

    void loadTokenIds(const std::string& tokenIdsFile);
};

#endif
