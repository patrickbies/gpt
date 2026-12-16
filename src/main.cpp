#include "bpe/bpe.h"
#include "data/Dataset.h"
#include "math/Random.h"
#include "nn/GPT.h"
#include "nn/functional.h"
#include "optim/AdamW.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <numbers>
#include <random>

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

constexpr size_t LOG_EVERY = 50;
constexpr size_t EVAL_EVERY = 250;
constexpr size_t EVAL_BATCHES = 20;
constexpr size_t SAMPLE_TOKENS = 300;
constexpr float TEMPERATURE = 0.8f;

constexpr size_t TOK_SAMPLE_BYTES = 5 * 1e6;
constexpr double VAL_FRAC = 0.1;
const vector<string> CORPUS = {"data/shakespeare.txt"};
const string TOK_PATH = "data/tok.bin";
const string CKPT_PATH = "data/gpt.bin";

static float lr_schedule(size_t step)
{
    if (step < WARMUP)
        return LR_MAX * float(step + 1) / float(WARMUP);

    float progress = min(1.0f, float(step - WARMUP) / float(MAX_STEPS - 1 - WARMUP));
    return LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(numbers::pi_v<float> * progress));
}

// Mean loss over EVAL_BATCHES random val batches.
static float val_loss(GPT &model, const Dataset &data)
{
    NoGrad no_grad;
    float sum = 0;
    for (size_t i = 0; i < EVAL_BATCHES; i++)
    {
        auto [X, Y] = data.get_batch(Split::val, BATCH_SIZE, BLOCK_SIZE);
        sum += cross_entropy(model.forward(X), Y).item();
    }
    return sum / EVAL_BATCHES;
}

// Continues prompt by n tokens, each sampled from the model's next-token distribution at temperature
static string generate(GPT &model, BPETokenizer &tokenizer, const string &prompt, size_t n, float temperature)
{
    NoGrad no_grad;
    vector<uint32_t> ids = tokenizer.encode(prompt);
    if (ids.empty())
        throw invalid_argument("generate() needs a non-empty prompt");

    vector<double> weights(VOCAB_SIZE);
    for (size_t i = 0; i < n; i++)
    {
        size_t len = min(ids.size(), BLOCK_SIZE);
        const Tensor logits = model.forward(Tensor({1, len}, vector<float>(ids.end() - len, ids.end())));
        const float *last = logits.data() + (len - 1) * VOCAB_SIZE;

        float top = *max_element(last, last + VOCAB_SIZE);
        for (size_t v = 0; v < VOCAB_SIZE; v++)
            weights[v] = exp((last[v] - top) / temperature);
        ids.push_back(uint32_t(discrete_distribution<size_t>(weights.begin(), weights.end())(Random::engine())));
    }
    return tokenizer.decode(ids);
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

        setvbuf(stdout, nullptr, _IOLBF, 0);
    
        size_t n_params = 0;
        for (Tensor *p : model.parameters())
            n_params += p->numel();
        printf("%.2fM parameters, %zu steps of %zu tokens\n", n_params / 1e6, MAX_STEPS, BATCH_SIZE * BLOCK_SIZE);

        using Clock = chrono::steady_clock;
        auto ms_since = [](Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); };

        auto start = Clock::now();
        double train_ms = 0;
        size_t last_log = 0;
        float best_val = numeric_limits<float>::infinity();
        size_t best_step = 0;

        for (size_t step = 0; step < MAX_STEPS; step++) {
            auto step_start = Clock::now();
            opt.set_lr(lr_schedule(step));

            auto [X, Y] = data.get_batch(Split::train, BATCH_SIZE, BLOCK_SIZE);
            Tensor logits = model.forward(X);
            Tensor loss = cross_entropy(logits, Y);

            model.zero_grad();
            loss.backward();

            float norm = clip_grad_norm(model.parameters(), 1.0);
            opt.step();
            train_ms += ms_since(step_start);

            size_t done = step + 1;
            bool last = done == MAX_STEPS;

            if (step == 0 || done % LOG_EVERY == 0 || last)
            {
                printf("step %4zu/%zu | loss %.3f | grad norm %5.2f | lr %.2e | %4.0f ms/step\n", done, MAX_STEPS,
                       loss.item(), norm, lr_schedule(step), train_ms / double(done - last_log));
                train_ms = 0;
                last_log = done;
            }

            if (done % EVAL_EVERY == 0 || last)
            {
                float val = val_loss(model, data);
                printf("step %4zu/%zu | val loss %.3f", done, MAX_STEPS, val);
                if (val < best_val)
                {
                    best_val = val;
                    best_step = done;
                    model.save(CKPT_PATH);
                    printf(" | best so far, saved to %s", CKPT_PATH.c_str());
                }
                printf("\n");
            }
        }

        printf("\ntrained in %.1f min; best val loss %.3f at step %zu\n", ms_since(start) / 60000, best_val,
               best_step);

        if (best_step > 0)
            model.load(CKPT_PATH);
        printf("\n--- sample from the step %zu model, temperature %.1f ---\n%s\n", best_step ? best_step : MAX_STEPS,
               TEMPERATURE, generate(model, tokenizer, "\n", SAMPLE_TOKENS, TEMPERATURE).c_str());
    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
