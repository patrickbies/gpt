#pragma once

#include "math/Tensor.h"
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using namespace std;

class BPETokenizer;

enum class Split
{
    train,
    val
};

// Each split is one stream of tokens: every story's tokens followed by the end-of-text token, back to back.
// A window can run from the end of one story into the next; the end-of-text token between them marks where
// the new story starts, as it does when generating.
class Dataset
{
public:
    // The first stories of a text file, up to max_bytes, ending after an end-of-text marker, to train the tokenizer on.
    static string text_sample(const string &text_path, size_t max_bytes);

    // Tokenizes a text file of stories, using every core, and writes the ids to bin_path as uint16:
    // the format the constructor reads.
    static void build(const string &text_path, const string &bin_path, const BPETokenizer &tokenizer);

    // Reads the token files build() wrote.
    Dataset(const string &train_bin, const string &val_bin);

    size_t size(Split split) const { return ids(split).size(); }

    // batch_size windows starting at random positions. Y is X shifted one token on: the next token at each position.
    pair<Tensor, Tensor> get_batch(Split split, size_t batch_size, size_t block_size) const;

    // Windows first to first + count - 1 of the ones that tile the split from its start: the same tokens on every
    // call, so losses on them can be compared across steps and runs. Throws if the split is too short for them.
    pair<Tensor, Tensor> get_fixed_batch(Split split, size_t first, size_t count, size_t block_size) const;

private:
    const vector<uint16_t> &ids(Split split) const { return split == Split::train ? train_ : val_; }
    static pair<Tensor, Tensor> windows(const vector<uint16_t> &ids, const vector<size_t> &starts, size_t block_size);

    vector<uint16_t> train_;
    vector<uint16_t> val_;
};
