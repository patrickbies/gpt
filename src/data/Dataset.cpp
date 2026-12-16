#include "data/Dataset.h"
#include "bpe/bpe.h"
#include "math/Random.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <thread>

static string read_file(const string &path, size_t max_bytes = SIZE_MAX)
{
    ifstream in(path, ios::binary);
    if (!in)
        throw runtime_error("cannot open " + path);

    string text;
    if (max_bytes == SIZE_MAX)
        text.assign(istreambuf_iterator<char>(in), {});
    else
    {
        text.resize(max_bytes);
        in.read(text.data(), streamsize(max_bytes));
        text.resize(size_t(in.gcount()));
    }
    return text;
}

static vector<uint16_t> read_ids(const string &path)
{
    ifstream in(path, ios::binary | ios::ate);
    if (!in)
        throw runtime_error("cannot open " + path);

    size_t bytes = size_t(in.tellg());
    if (bytes % sizeof(uint16_t) != 0)
        throw runtime_error(path + " is truncated");

    vector<uint16_t> ids(bytes / sizeof(uint16_t));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(ids.data()), streamsize(bytes));
    if (!in)
        throw runtime_error("failed reading " + path);
    return ids;
}

string Dataset::text_sample(const string &text_path, size_t max_bytes)
{
    string text = read_file(text_path, max_bytes);
    size_t end = text.rfind(BPETokenizer::EOT);
    if (end != string::npos) // drop the story the byte limit cut through
        text.resize(end + BPETokenizer::EOT.size());
    return text;
}

void Dataset::build(const string &text_path, const string &bin_path, const BPETokenizer &tokenizer)
{
    if (tokenizer.vocab_size() > 65536)
        throw invalid_argument("token ids are stored as uint16, so the vocab can have at most 65536 tokens");

    const string text = read_file(text_path);
    const string_view eot = BPETokenizer::EOT;

    // One chunk per thread, each cut just after an EOT, so every story is encoded whole.
    size_t n_threads = max(1u, thread::hardware_concurrency());
    vector<size_t> cuts = {0};
    for (size_t t = 1; t < n_threads; t++)
    {
        size_t at = text.find(eot, max(cuts.back(), text.size() * t / n_threads));
        if (at == string::npos)
            break;
        cuts.push_back(at + eot.size());
    }
    cuts.push_back(text.size());

    vector<vector<uint32_t>> parts(cuts.size() - 1);
    {
        vector<jthread> threads;
        for (size_t i = 0; i < parts.size(); i++)
            threads.emplace_back([&, i] { parts[i] = tokenizer.encode(text.substr(cuts[i], cuts[i + 1] - cuts[i])); });
    } // jthreads join here

    vector<uint16_t> ids;
    for (const auto &part : parts)
        ids.insert(ids.end(), part.begin(), part.end());

    // Written to a temporary file first, so an interrupted build never leaves a short file that looks complete.
    string tmp = bin_path + ".tmp";
    ofstream out(tmp, ios::binary);
    out.write(reinterpret_cast<const char *>(ids.data()), streamsize(ids.size() * sizeof(uint16_t)));
    out.close();
    if (!out)
        throw runtime_error("failed writing " + tmp);
    filesystem::rename(tmp, bin_path);
}

Dataset::Dataset(const string &train_bin, const string &val_bin)
    : train_(read_ids(train_bin)),
      val_(read_ids(val_bin))
{
}

pair<Tensor, Tensor> Dataset::windows(const vector<uint16_t> &ids, const vector<size_t> &starts, size_t block_size)
{
    vector<float> x, y;
    x.reserve(starts.size() * block_size);
    y.reserve(starts.size() * block_size);

    for (size_t start : starts)
        for (size_t t = 0; t < block_size; t++)
        {
            x.push_back(float(ids[start + t]));
            y.push_back(float(ids[start + t + 1]));
        }

    return {Tensor({starts.size(), block_size}, x), Tensor({starts.size(), block_size}, y)};
}

pair<Tensor, Tensor> Dataset::get_batch(Split split, size_t batch_size, size_t block_size) const
{
    const auto &d = ids(split);
    if (batch_size == 0 || block_size == 0)
        throw invalid_argument("batch_size and block_size must be positive");
    if (d.size() <= block_size)
        throw invalid_argument("the split has no more than block_size = " + to_string(block_size) + " tokens");

    // A window needs block_size + 1 tokens: its inputs plus the target after the last one.
    uniform_int_distribution<size_t> pick(0, d.size() - block_size - 1);
    vector<size_t> starts(batch_size);
    for (size_t &s : starts)
        s = pick(Random::engine());

    return windows(d, starts, block_size);
}

pair<Tensor, Tensor> Dataset::get_fixed_batch(Split split, size_t first, size_t count, size_t block_size) const
{
    const auto &d = ids(split);
    if (count == 0 || block_size == 0)
        throw invalid_argument("count and block_size must be positive");
    if ((first + count) * block_size + 1 > d.size())
        throw out_of_range("the split holds fewer than " + to_string(first + count) + " windows of " +
                           to_string(block_size) + " tokens");

    vector<size_t> starts(count);
    for (size_t i = 0; i < count; i++)
        starts[i] = (first + i) * block_size;

    return windows(d, starts, block_size);
}
