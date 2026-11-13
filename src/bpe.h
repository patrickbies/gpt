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
    // can init tokenizer from pre-trained vocab, or train a vocab:
    BPETokenizer(int vs, string filename)
    {
        if (vs < 256)
            throw invalid_argument("vocab size must be >= 256");

        vocab_size = vs;
        ifstream in(filename, ios::binary);
        if (!in)
            throw runtime_error("cannot open " + filename);
        train(string(istreambuf_iterator<char>(in), {}));
    }

    vector<uint32_t> encode(const string &text)
    {
        vector<uint32_t> tokens;
        tokens.reserve(text.size());

        for (unsigned char c : text)
            tokens.push_back(c);

        // A merge only creates pairs that rank after it, so one pass per merge in training order
        // gives the same tokens as repeatedly merging the lowest-ranked pair present.
        for (size_t i = 0; i < merges.size(); i++)
        {
            merge(tokens, merges[i], 256 + i);
        }

        return tokens;
    }

    string decode(vector<uint32_t> tokens)
    {
        string res = "";
        for (auto &a : tokens)
            res += vocab[a];
        return res;
    }

private:
    int vocab_size;
    vector<string> vocab;

    vector<pair<uint32_t, uint32_t>> merges;

    void merge(vector<uint32_t> &t, pair<uint32_t, uint32_t> p, uint32_t id)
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

    // naive approach first:
    void train(string data)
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
};