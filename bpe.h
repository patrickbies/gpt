#pragma once

#include <map>
#include <vector>
#include <string>
#include <iostream>

using namespace std;

/**
 * purpose of this:
 *      take an input and convert to tokens
 *      take a list of tokens and convert to text
 *      
 *      train tokenizer from text and vocab size
 */
class BPETokenizer {
public:
    // can init tokenizer from pre-trained vocab, or train a vocab:
    BPETokenizer(int vs, string filename) {
        vocab_size = vs;
        train("hello world, he is the best!");
    }
private:
    int vocab_size;
    vector<string> vocab;

    // naive approach first:
    void train(string data) {
        for (int i = 0; i < 256; i++) {
            vocab.push_back(string(1, static_cast<char>(i)));
        }

        while (vocab.size() < vocab_size) {
            vector<uint32_t> enc = tokenize(data);

            // we want to find the most common pair:
            map<pair<int, int>, int> f;
            for (int i = 1; i < enc.size(); i++) {
                f[{enc[i-1], enc[i]}]++;
            }

            cout << (*f.end()).second << endl;
            return;
        }
    }

    vector<uint32_t> tokenize(const string& text) {
        vector<uint32_t> tokens;

        for (unsigned char c : text) {
            tokens.push_back(c);
        }

        return tokens;
    }
};