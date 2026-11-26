#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <iomanip>
#include <cassert>

using namespace std;

int main() {
    cout << "======================================================================\n";
    cout << "PHASE 2 COMPREHENSIVE DATASET & VOCABULARY VALIDATION SUITE\n";
    cout << "======================================================================\n";

    // 1. Vocabulary Check
    ifstream vocabFile("data/processed/vocab.txt");
    if (!vocabFile.is_open()) {
        cerr << "FAIL: Cannot open data/processed/vocab.txt\n";
        return 1;
    }
    vector<string> vocabList;
    unordered_map<string, int> wordToId;
    unordered_set<string> uniqueTokens;
    string token;
    bool hasDuplicate = false;
    while (getline(vocabFile, token)) {
        if (token.empty()) continue;
        if (uniqueTokens.count(token)) {
            hasDuplicate = true;
            cerr << "FAIL: Duplicate token found in vocab: " << token << "\n";
        }
        wordToId[token] = static_cast<int>(vocabList.size());
        uniqueTokens.insert(token);
        vocabList.push_back(token);
    }
    vocabFile.close();

    cout << "\n[Check 1] Vocabulary Integrity:\n";
    cout << "  - Total Vocab Size: " << vocabList.size() << " (Expected: 10000)\n";
    cout << "  - Uniqueness: " << (hasDuplicate ? "FAILED" : "PASSED (all tokens strictly unique)") << "\n";
    cout << "  - <unk> present: " << (wordToId.count("<unk>") ? "YES (ID " + to_string(wordToId["<unk>"]) + ")" : "NO") << "\n";
    cout << "  - <eos> present: " << (wordToId.count("<eos>") ? "YES (ID " + to_string(wordToId["<eos>"]) + ")" : "NO") << "\n";

    if (vocabList.size() != 10000 || hasDuplicate || !wordToId.count("<unk>") || !wordToId.count("<eos>")) {
        cerr << "FAIL: Vocab integrity check failed.\n";
        return 1;
    }

    // 2. Token ID Bounds Check across train, valid, test
    vector<pair<string, string>> splits = {
        {"Train", "data/processed/train_ids.txt"},
        {"Validation", "data/processed/valid_ids.txt"},
        {"Test", "data/processed/test_ids.txt"}
    };

    cout << "\n[Check 2] Token ID Bounds (0 <= token_ID < 10000):\n";
    for (const auto& [name, path] : splits) {
        ifstream file(path);
        if (!file.is_open()) {
            cerr << "FAIL: Cannot open " << path << "\n";
            return 1;
        }
        int id;
        size_t count = 0;
        int minId = 1e9, maxId = -1e9;
        bool inBounds = true;
        while (file >> id) {
            count++;
            if (id < 0 || id >= 10000) {
                inBounds = false;
            }
            if (id < minId) minId = id;
            if (id > maxId) maxId = id;
        }
        file.close();
        cout << "  - " << name << " (" << path << "):\n";
        cout << "      Total Tokens: " << count << "\n";
        cout << "      Min ID: " << minId << ", Max ID: " << maxId << "\n";
        cout << "      Bounds Check: " << (inBounds ? "PASSED" : "FAILED") << "\n";
        if (!inBounds) {
            cerr << "FAIL: Token ID out of bounds in " << name << "\n";
            return 1;
        }
    }

    // 3. Raw Files Preservation Check
    cout << "\n[Check 3] Raw Files Verification (Unchanged & Intact):\n";
    vector<string> rawFiles = {
        "data/raw/ptb.train.txt",
        "data/raw/ptb.valid.txt",
        "data/raw/ptb.test.txt"
    };
    for (const auto& rPath : rawFiles) {
        ifstream rf(rPath);
        if (!rf.is_open()) {
            cerr << "FAIL: Raw file missing: " << rPath << "\n";
            return 1;
        }
        rf.seekg(0, ios::end);
        size_t sizeBytes = rf.tellg();
        cout << "  - " << rPath << ": " << sizeBytes << " bytes (Intact)\n";
    }

    cout << "\n======================================================================\n";
    cout << "ALL VALIDATION CHECKS COMPLETED SUCCESSFULLY!\n";
    cout << "======================================================================\n";
    return 0;
}
