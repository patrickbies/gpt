#pragma once

#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include <iomanip>

using namespace std;

/**
 * purpose of this:
 *      take an input and convert to tokens
 *      take a list of tokens and convert to text
 *
 *      train tokenizer from text and vocab size
 */
class BPETokenizer
{
public:
    // can init tokenizer from pre-trained vocab, or train a vocab:
    BPETokenizer(int vs, string filename)
    {
        if (vs < 256)
            throw invalid_argument("vocab size must be >= 256");

        vocab_size = vs;
        ifstream in(filename, ios::binary);
        if (!in)
            throw runtime_error("cannot open " + filename);
        train(string(istreambuf_iterator<char>(in), {}));
    }

    // load merges written by save()
    BPETokenizer(const string &path);
    void save(const string &path) const;
    void print_vocab() const;

    vector<uint32_t> encode(const string &text);
    string decode(vector<uint32_t> tokens);

private:
    int vocab_size;
    vector<string> vocab;

    vector<pair<uint32_t, uint32_t>> merges;

    void merge(vector<uint32_t> &t, pair<uint32_t, uint32_t> p, uint32_t id);
    void train(string data);
};