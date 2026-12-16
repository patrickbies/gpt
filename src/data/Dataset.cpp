#include "data/Dataset.h"
#include "bpe/bpe.h"
#include "math/Random.h"

#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>

Dataset::Dataset(const vector<string> &paths, double val_frac)
{
    if (val_frac < 0 || val_frac >= 1)
        throw invalid_argument("val_frac must be in [0, 1)");

    for (const auto &path : paths)
    {
        ifstream in(path, ios::binary);
        if (!in)
            throw runtime_error("cannot open " + path);
        string text(istreambuf_iterator<char>(in), {});

        size_t n = text.size() - size_t(text.size() * val_frac);
        val_.push_back(text.substr(n));
        text.resize(n);
        train_.push_back(std::move(text));
    }
}

string Dataset::tokenizer_sample(size_t max_bytes) const
{
    size_t total = 0;
    for (const auto &d : train_)
        total += d.size();

    string sample;
    for (const auto &d : train_)
        sample += total <= max_bytes ? d : d.substr(0, size_t(double(d.size()) * max_bytes / total));
    return sample;
}

void Dataset::tokenize(BPETokenizer &tokenizer)
{
    train_ids_.clear();
    val_ids_.clear();

    for (const auto &d : train_)
        train_ids_.push_back(tokenizer.encode(d));
    for (const auto &d : val_)
        val_ids_.push_back(tokenizer.encode(d));
}

pair<Tensor, Tensor> Dataset::get_batch(Split split, size_t batch_size, size_t block_size) const
{
    bool is_train = split == Split::train;
    const auto &docs = is_train ? train_ids_ : val_ids_;
    const char *name = is_train ? "train" : "val";

    if (docs.size() != (is_train ? train_ : val_).size())
        throw logic_error("call tokenize() before get_batch()");
    if (batch_size == 0 || block_size == 0)
        throw invalid_argument("batch_size and block_size must be positive");

    // A doc of n tokens holds n - block_size windows. Picking docs in proportion to that makes every
    // window in the split equally likely, and no window runs across the end of one doc into the next.
    vector<double> windows;
    double total = 0;
    for (const auto &d : docs)
    {
        windows.push_back(d.size() > block_size ? double(d.size() - block_size) : 0.0);
        total += windows.back();
    }
    if (total == 0)
        throw invalid_argument(string("no ") + name + " doc has more than block_size = " + to_string(block_size) +
                               " tokens");

    mt19937 &rng = Random::engine();
    discrete_distribution<size_t> pick_doc(windows.begin(), windows.end());

    vector<float> x, y;
    x.reserve(batch_size * block_size);
    y.reserve(batch_size * block_size);

    for (size_t b = 0; b < batch_size; b++)
    {
        const auto &d = docs[pick_doc(rng)];
        size_t start = uniform_int_distribution<size_t>(0, d.size() - block_size - 1)(rng);

        for (size_t t = 0; t < block_size; t++)
        {
            x.push_back(float(d[start + t]));
            y.push_back(float(d[start + t + 1]));
        }
    }

    return {Tensor({batch_size, block_size}, x), Tensor({batch_size, block_size}, y)};
}
