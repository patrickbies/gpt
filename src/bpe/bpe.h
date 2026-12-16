#pragma once

#include <vector>
#include <string>
#include <string_view>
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
    // Marks the end of a story. encode() turns each occurrence in its text into the single token eot(),
    // and no merge ever spans one, so a story's tokens don't depend on the story before it.
    static constexpr string_view EOT = "<|endoftext|>";

    // starts as a plain byte tokenizer (256 tokens, no merges) plus eot()
    BPETokenizer() { reset(); }

    // train() and load() both replace any merges the tokenizer already has.
    // vocab_size counts the 256 bytes, the merges and eot().
    void train(const string &text, size_t vocab_size);
    void load(const string &path); // merges written by save()
    void save(const string &path) const;

    size_t vocab_size() const { return vocab.size() + 1; }
    uint32_t eot() const { return uint32_t(vocab.size()); } // the last id, after the bytes and merges
    void print_vocab() const;

    // const, so several threads can encode with one tokenizer at once
    vector<uint32_t> encode(const string &text) const;
    string decode(const vector<uint32_t> &tokens) const;

private:
    vector<string> vocab; // the bytes, then one entry per merge; eot() is not stored here

    vector<pair<uint32_t, uint32_t>> merges;

    void reset();
    static void merge(vector<uint32_t> &t, pair<uint32_t, uint32_t> p, uint32_t id);
};
