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
    // starts as a plain byte tokenizer (256 tokens, no merges)
    BPETokenizer() { reset(); }

    // train() and load() both replace any merges the tokenizer already has
    void train(const string &text, size_t vocab_size);
    void load(const string &path); // merges written by save()
    void save(const string &path) const;

    size_t vocab_size() const { return vocab.size(); }
    void print_vocab() const;

    vector<uint32_t> encode(const string &text);
    string decode(vector<uint32_t> tokens);

private:
    vector<string> vocab;

    vector<pair<uint32_t, uint32_t>> merges;

    void reset();
    void merge(vector<uint32_t> &t, pair<uint32_t, uint32_t> p, uint32_t id);
};