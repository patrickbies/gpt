#pragma once

#include "../math/Tensor.h"
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

enum class Split
{
    train,
    val
};

// The corpus as raw text, split into train and val before any tokenizing.
class Dataset
{
public:
    Dataset(const vector<string> &paths, double val_frac);

    const vector<string> &train() const { return train_; }
    const vector<string> &val() const { return val_; }

    // slices of the train docs in proportion to their size, at most max_bytes in total
    string tokenizer_sample(size_t max_bytes) const;

    pair<Tensor, Tensor> get_batch(Split, size_t /*batch_size*/, size_t /*block_size*/)
    {
        throw logic_error("Dataset::get_batch is not implemented yet");
    }

private:
    vector<string> train_;
    vector<string> val_;
};
