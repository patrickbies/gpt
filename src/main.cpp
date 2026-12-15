#include "bpe/bpe.h"
#include "data/Dataset.h"
#include "nn/Sequential.h"
#include <cmath>
#include <filesystem>

constexpr size_t VOCAB_SIZE = 1024;
constexpr size_t EMBEDDING_DIMENSION = 768;
constexpr size_t TOK_SAMPLE_BYTES = 5 * 1e6;
constexpr double VAL_FRAC = 0.1;
const vector<string> CORPUS = {"data/shakespeare.txt"};
const string TOK_PATH = "data/tok.bin";

int main()
{
    try
    {
        Dataset data(CORPUS, VAL_FRAC);

        BPETokenizer tokenizer;
        if (filesystem::exists(TOK_PATH))
            tokenizer.load(TOK_PATH);
        if (tokenizer.vocab_size() != VOCAB_SIZE)
        {
            tokenizer.train(data.tokenizer_sample(TOK_SAMPLE_BYTES), VOCAB_SIZE);
            tokenizer.save(TOK_PATH);
        }

    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
