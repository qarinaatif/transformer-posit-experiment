#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>

using namespace std;

int main(int argc, char* argv[]) {
    string trainPath = "data/raw/ptb.train.txt";
    string vocabPath = "data/processed/vocab.txt";

    if (argc >= 2) trainPath = argv[1];
    if (argc >= 3) vocabPath = argv[2];

    ifstream file(trainPath);
    if (!file.is_open()) {
        cerr << "Error: Cannot open training file: " << trainPath << endl;
        return 1;
    }

    unordered_map<string, int> wordToId;
    vector<string> idToWord;

    // Helper lambda to add token if not present
    auto addToken = [&](const string& word) {
        if (wordToId.find(word) == wordToId.end()) {
            int id = static_cast<int>(idToWord.size());
            wordToId[word] = id;
            idToWord.push_back(word);
        }
    };

    // Ensure <unk> is present
    // PTB raw train text contains <unk>, but we explicitly ensure it is registered
    addToken("<unk>");

    string line, word;
    while (getline(file, line)) {
        stringstream ss(line);
        while (ss >> word) {
            addToken(word);
        }
    }
    file.close();

    // Ensure <eos> is present for sentence boundaries
    addToken("<eos>");

    // Save vocabulary
    ofstream outFile(vocabPath);
    if (!outFile.is_open()) {
        cerr << "Error: Cannot open vocab output file: " << vocabPath << endl;
        return 1;
    }

    for (const auto& w : idToWord) {
        outFile << w << "\n";
    }
    outFile.close();

    cout << "Vocabulary built successfully from: " << trainPath << endl;
    cout << "Total vocabulary size: " << idToWord.size() << endl;
    cout << "Saved to: " << vocabPath << endl;
    cout << "Sample tokens: " << endl;
    for (size_t i = 0; i < min(size_t(10), idToWord.size()); ++i) {
        cout << "  ID " << i << ": " << idToWord[i] << endl;
    }
    cout << "  <unk> ID: " << wordToId["<unk>"] << endl;
    cout << "  <eos> ID: " << wordToId["<eos>"] << endl;

    return 0;
}
