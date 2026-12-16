#include "bpe/bpe.h"
#include "data/Dataset.h"
#include "nn/GPT.h"
#include "optim/AdamW.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numbers>

constexpr size_t VOCAB_SIZE = 1024;
constexpr size_t EMBEDDING_DIMENSION = 128;
constexpr size_t NUM_HEADS = 4;
constexpr size_t TRANSFORMER_BLOCKS = 4;
constexpr size_t HIDDEN = 384;

constexpr size_t BATCH_SIZE = 16;
constexpr size_t BLOCK_SIZE = 128;
constexpr size_t MAX_STEPS = 2000;
constexpr size_t WARMUP = 100;
constexpr float LR_MAX = 3e-4f;
constexpr float LR_MIN = 3e-5f;
static_assert(WARMUP + 1 < MAX_STEPS); // leaves at least two steps for the decay

constexpr size_t TOK_SAMPLE_BYTES = 5 * 1e6;
constexpr double VAL_FRAC = 0.1;
const vector<string> CORPUS = {"data/shakespeare.txt"};
const string TOK_PATH = "data/tok.bin";

static float lr_schedule(size_t step)
{
    if (step < WARMUP)
        return LR_MAX * float(step + 1) / float(WARMUP);

    float progress = min(1.0f, float(step - WARMUP) / float(MAX_STEPS - 1 - WARMUP));
    return LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(numbers::pi_v<float> * progress));
}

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

        data.tokenize(tokenizer);

        GPT model = GPT(VOCAB_SIZE, EMBEDDING_DIMENSION, NUM_HEADS, HIDDEN, TRANSFORMER_BLOCKS);
        AdamW opt = AdamW(model.parameters());

        for (size_t step = 0; step < MAX_STEPS; step++) {
            opt.set_lr(lr_schedule(step));

            auto [X, Y] = data.get_batch(Split::train, BATCH_SIZE, BLOCK_SIZE);
            Tensor logits = model.forward(X);
            Tensor loss = cross_entropy(logits, Y);

            model.zero_grad();
            loss.backward();

            clip_grad_norm(model.parameters(), 1.0);
            opt.step();
        }
    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
