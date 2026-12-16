#include "bpe/bpe.h"

vector<uint32_t> BPETokenizer::encode(const string &text) const
{
    vector<uint32_t> tokens;
    tokens.reserve(text.size() / 3);

    // Each run of text between EOTs is merged on its own: short runs stay in cache, and no merge can span an EOT.
    vector<uint32_t> piece;
    for (size_t start = 0;;)
    {
        size_t end = min(text.find(EOT, start), text.size());

        piece.clear();
        for (size_t i = start; i < end; i++)
            piece.push_back((unsigned char)text[i]);
        for (size_t i = 0; i < merges.size() && piece.size() > 1; i++)
            merge(piece, merges[i], 256 + i);
        tokens.insert(tokens.end(), piece.begin(), piece.end());

        if (end == text.size())
            return tokens;
        tokens.push_back(eot());
        start = end + EOT.size();
    }
}

string BPETokenizer::decode(const vector<uint32_t> &tokens) const
{
    string res = "";
    for (uint32_t a : tokens)
        res += a == eot() ? string(EOT) : vocab.at(a);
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

void BPETokenizer::reset()
{
    merges.clear();
    vocab.clear();
    for (int i = 0; i < 256; i++)
        vocab.push_back(string(1, static_cast<char>(i)));
}

void BPETokenizer::train(const string &text, size_t vocab_size)
{
    if (vocab_size < 257)
        throw invalid_argument("vocab size must be >= 257: the 256 bytes and the end-of-text token");

    reset();

    // An EOT in the text becomes BOUNDARY, and no pair that touches it is counted, so no merge spans stories.
    constexpr uint32_t BOUNDARY = UINT32_MAX;
    const size_t ids = vocab_size - 1; // every id in enc is a byte or a merge, so below this
    vector<uint32_t> enc;
    enc.reserve(text.size());

    for (size_t start = 0;;)
    {
        size_t end = min(text.find(EOT, start), text.size());
        for (size_t i = start; i < end; i++)
            enc.push_back((unsigned char)text[i]);
        if (end == text.size())
            break;
        enc.push_back(BOUNDARY);
        start = end + EOT.size();
    }

    vector<int> f(ids * ids);
    while (vocab.size() < ids)
    {
        fill(f.begin(), f.end(), 0);
        pair<uint32_t, uint32_t> best;
        int c = -1;

        for (size_t i = 1; i < enc.size(); i++)
        {
            if (enc[i - 1] == BOUNDARY || enc[i] == BOUNDARY)
                continue;

            int &x = f[(size_t)enc[i - 1] * ids + enc[i]];
            if (++x < c)
                continue;

            best = {enc[i - 1], enc[i]};
            c = x;
        }
        if (c < 0) // no pairs left to merge
            break;

        merges.push_back(best);
        vocab.push_back(vocab[best.first] + vocab[best.second]);
        merge(enc, best, vocab.size() - 1);
    }
}

// tok.bin is just the merges, in order, as uint32_t pairs
void BPETokenizer::load(const string &path)
{
    ifstream in(path, ios::binary);
    if (!in)
        throw runtime_error("cannot open " + path);

    reset();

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
    cout << eot() << ": " << EOT << "\n";
}