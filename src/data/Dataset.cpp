#include "data/Dataset.h"

#include <fstream>
#include <iterator>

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
