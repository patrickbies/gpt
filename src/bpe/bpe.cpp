#include "bpe.h"

vector<uint32_t> BPETokenizer::encode(const string &text)
{
    vector<uint32_t> tokens;
    tokens.reserve(text.size());

    for (unsigned char c : text)
        tokens.push_back(c);

    for (size_t i = 0; i < merges.size(); i++)
    {
        merge(tokens, merges[i], 256 + i);
    }

    return tokens;
}

string BPETokenizer::decode(vector<uint32_t> tokens)
{
    string res = "";
    for (auto &a : tokens)
        res += vocab[a];
    return res;
}

void BPETokenizer::merge(vector<uint32_t> &t, pair<uint32_t, uint32_t> p, uint32_t id)
{
    size_t w = 0;
    for (size_t r = 0; r < t.size(); r++)
    {
        if (r + 1 < t.size() && t[r] == p.first && t[r + 1] == p.second)
            t[w++] = id, r++;
        else
            t[w++] = t[r];
    }
    t.resize(w);
}

void BPETokenizer::train(string data)
{
    for (int i = 0; i < 256; i++)
    {
        vocab.push_back(string(1, static_cast<char>(i)));
    }

    vector<uint32_t> enc;
    enc.reserve(data.size());

    for (unsigned char c : data)
        enc.push_back(c);

    int made = 0;
    while (256 + made < vocab_size && enc.size() > 1)
    {
        vector<int> f((size_t)vocab_size * vocab_size, 0);
        pair<uint32_t, uint32_t> best;
        int c = -1;

        for (size_t i = 1; i < enc.size(); i++)
        {
            int &x = f[(size_t)enc[i - 1] * vocab_size + enc[i]];
            if (++x < c)
                continue;

            best = {enc[i - 1], enc[i]};
            c = x;
        }

        merges.push_back(best);
        vocab.push_back(vocab[best.first] + vocab[best.second]);
        merge(enc, best, vocab.size() - 1);
        made++;
    }
}

// tok.bin is just the merges, in order, as native-endian uint32_t pairs
BPETokenizer::BPETokenizer(const string &path)
{
    ifstream in(path, ios::binary);
    if (!in)
        throw runtime_error("cannot open " + path + " (run ./build/gpt tokenize first)");

    for (int i = 0; i < 256; i++)
        vocab.push_back(string(1, static_cast<char>(i)));

    uint32_t p[2];
    while (in.read(reinterpret_cast<char *>(p), sizeof(p)))
    {
        // a merge can only reference tokens that already exist
        if (p[0] >= vocab.size() || p[1] >= vocab.size())
            throw runtime_error(path + " is corrupt");
        merges.push_back({p[0], p[1]});
        vocab.push_back(vocab[p[0]] + vocab[p[1]]);
    }
    if (in.gcount() != 0)
        throw runtime_error(path + " is truncated");

    vocab_size = vocab.size();
}

void BPETokenizer::save(const string &path) const
{
    ofstream out(path, ios::binary);
    for (auto &[a, b] : merges)
    {
        uint32_t p[2] = {a, b};
        out.write(reinterpret_cast<const char *>(p), sizeof(p));
    }
    out.close();
    if (!out)
        throw runtime_error("failed writing " + path);
}

void BPETokenizer::print_vocab() const
{
    for (size_t i = 0; i < vocab.size(); i++)
    {
        cout << i << ": \"";

        for (unsigned char c : vocab[i])
        {
            if (c == '\n')
                cout << "\\n";
            else if (c == '\t')
                cout << "\\t";
            else if (c == '\r')
                cout << "\\r";
            else if (c == '\\')
                cout << "\\\\";
            else if (c == '"')
                cout << "\\\"";
            else if (c >= 32 && c <= 126)
                cout << static_cast<char>(c);
            else
                cout << "\\x" << hex << setw(2)
                     << setfill('0') << int(c) << dec;
        }

        cout << "\"\n";
    }
}