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

class Dataset
{
public:
    Dataset(const vector<string> &paths, double val_frac);

    const vector<string> &train() const { return train_; }
    const vector<string> &val() const { return val_; }

    string tokenizer_sample(size_t max_bytes) const;

    void tokenize(BPETokenizer &tokenizer);

    pair<Tensor, Tensor> get_batch(Split split, size_t batch_size, size_t block_size) const;

private:
    vector<string> train_;
    vector<string> val_;
    vector<vector<uint32_t>> train_ids_;
    vector<vector<uint32_t>> val_ids_;
};
