#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>

using namespace std;

unordered_map<string, int> loadVocabulary(const string& vocabPath) {
    unordered_map<string, int> wordToId;
    ifstream file(vocabPath);
    if (!file.is_open()) {
        cerr << "Error: Cannot open vocab file: " << vocabPath << endl;
        return wordToId;
    }
    string token;
    int id = 0;
    while (getline(file, token)) {
        if (!token.empty()) {
            wordToId[token] = id++;
        }
    }
    return wordToId;
}

bool encodeSplit(const string& inputPath, const string& outputPath, const unordered_map<string, int>& wordToId) {
    ifstream inFile(inputPath);
    if (!inFile.is_open()) {
        cerr << "Error: Cannot open input file: " << inputPath << endl;
        return false;
    }

    ofstream outFile(outputPath);
    if (!outFile.is_open()) {
        cerr << "Error: Cannot open output file: " << outputPath << endl;
        return false;
    }

    auto unkIt = wordToId.find("<unk>");
    auto eosIt = wordToId.find("<eos>");
    if (unkIt == wordToId.end() || eosIt == wordToId.end()) {
        cerr << "Error: <unk> or <eos> missing from vocabulary!" << endl;
        return false;
    }
    int unkId = unkIt->second;
    int eosId = eosIt->second;

    string line, word;
    size_t lineCount = 0;
    size_t totalTokens = 0;
    size_t unkMapped = 0;

    while (getline(inFile, line)) {
        if (line.empty() || line.find_first_not_of(" \t\r\n") == string::npos) {
            continue;
        }
        lineCount++;
        stringstream ss(line);
        bool first = true;
        while (ss >> word) {
            auto it = wordToId.find(word);
            int id = unkId;
            if (it != wordToId.end()) {
                id = it->second;
            } else {
                unkMapped++;
            }
            if (!first) outFile << " ";
            outFile << id;
            first = false;
            totalTokens++;
        }
        // Append <eos> at the end of each sentence
        if (!first) outFile << " ";
        outFile << eosId << "\n";
        totalTokens++;
    }

    cout << "Encoded " << inputPath << " -> " << outputPath << endl;
    cout << "  Lines: " << lineCount << ", Total Tokens (including <eos>): " << totalTokens << endl;
    cout << "  Out-of-vocabulary tokens mapped to <unk>: " << unkMapped << endl;
    return true;
}

int main() {
    string vocabPath = "data/processed/vocab.txt";
    auto wordToId = loadVocabulary(vocabPath);
    if (wordToId.empty()) {
        cerr << "Vocabulary loading failed!" << endl;
        return 1;
    }
    cout << "Loaded vocabulary with " << wordToId.size() << " tokens." << endl;

    encodeSplit("data/raw/ptb.train.txt", "data/processed/train_ids.txt", wordToId);
    encodeSplit("data/raw/ptb.valid.txt", "data/processed/valid_ids.txt", wordToId);
    encodeSplit("data/raw/ptb.test.txt", "data/processed/test_ids.txt", wordToId);

    return 0;
}
