#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <cctype>

using namespace std;

void inspectFile(const string& filename) {
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Cannot open: " << filename << endl;
        return;
    }
    string line, word;
    size_t sentences = 0;
    size_t tokens = 0;
    size_t blankLines = 0;
    size_t upperCaseTokens = 0;
    size_t unkCount = 0;
    size_t eosCount = 0;
    unordered_set<string> vocabulary;

    while (getline(file, line)) {
        if (line.empty() || line.find_first_not_of(" \t\r\n") == string::npos) {
            blankLines++;
            continue;
        }
        sentences++;
        stringstream ss(line);
        while (ss >> word) {
            tokens++;
            vocabulary.insert(word);
            if (word == "<unk>") unkCount++;
            if (word == "<eos>") eosCount++;
            for (char c : word) {
                if (isupper(static_cast<unsigned char>(c))) {
                    upperCaseTokens++;
                    break;
                }
            }
        }
    }

    cout << "----------------------------------------" << endl;
    cout << "File: " << filename << endl;
    cout << "Sentences (non-blank lines): " << sentences << endl;
    cout << "Blank lines: " << blankLines << endl;
    cout << "Tokens: " << tokens << endl;
    cout << "Unique tokens: " << vocabulary.size() << endl;
    cout << "Tokens containing uppercase: " << upperCaseTokens << endl;
    cout << "<unk> occurrences: " << unkCount << endl;
    cout << "<eos> occurrences: " << eosCount << endl;
}

int main() {
    inspectFile("data/raw/ptb.train.txt");
    inspectFile("data/raw/ptb.valid.txt");
    inspectFile("data/raw/ptb.test.txt");
    return 0;
}
