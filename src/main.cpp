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

constexpr size_t VOCAB_SIZE = 2048;
constexpr size_t EMBEDDING_DIMENSION = 192;
constexpr size_t NUM_HEADS = 6;
constexpr size_t TRANSFORMER_BLOCKS = 6;
constexpr size_t HIDDEN = 512;

constexpr size_t BATCH_SIZE = 16;
constexpr size_t BLOCK_SIZE = 256;
constexpr size_t MAX_STEPS = 1e4;
constexpr size_t WARMUP = 300;
constexpr float LR_MAX = 1e-3f;
constexpr float LR_MIN = 1e-4f;
static_assert(WARMUP + 1 < MAX_STEPS); // leaves at least two steps for the decay

constexpr size_t LOG_EVERY = 50;
constexpr size_t EVAL_EVERY = 250;
constexpr size_t EVAL_WINDOWS = 800; // val windows of BLOCK_SIZE tokens, about 1100 stories
constexpr size_t SAMPLE_STORIES = 3;
constexpr size_t SAMPLE_TOKENS = 400; // the most tokens a story gets before it is cut off
constexpr float TEMPERATURE = 0.8f;

constexpr float BETA2 = 0.95f;
constexpr float WEIGHT_DECAY = 0.1f;

constexpr size_t TOK_SAMPLE_BYTES = 5 * 1e6;

// train.txt and val.txt come from scripts/prepare_tinystories.py; the rest is built from them.
const string DATA_DIR = "data/tinystories/";
const string TRAIN_TEXT = DATA_DIR + "train.txt";
const string VAL_TEXT = DATA_DIR + "val.txt";
const string TOK_PATH = DATA_DIR + "tok.bin";
const string TRAIN_BIN = DATA_DIR + "train.bin";
const string VAL_BIN = DATA_DIR + "val.bin";
const string CKPT_PATH = DATA_DIR + "gpt.bin";

static float lr_schedule(size_t step)
{
    if (step < WARMUP)
        return LR_MAX * float(step + 1) / float(WARMUP);

    float progress = min(1.0f, float(step - WARMUP) / float(MAX_STEPS - 1 - WARMUP));
    return LR_MIN + 0.5f * (LR_MAX - LR_MIN) * (1.0f + cosf(numbers::pi_v<float> * progress));
}

// Mean loss over the first EVAL_WINDOWS windows of the val split: the same tokens at every eval, so the
// numbers are comparable across steps, and across runs with the same BLOCK_SIZE.
static float val_loss(GPT &model, const Dataset &data)
{
    NoGrad no_grad;
    double sum = 0;
    for (size_t first = 0; first < EVAL_WINDOWS; first += BATCH_SIZE)
    {
        size_t count = min(BATCH_SIZE, EVAL_WINDOWS - first);
        auto [X, Y] = data.get_fixed_batch(Split::val, first, count, BLOCK_SIZE);
        sum += cross_entropy(model.forward(X), Y).item() * count;
    }
    return float(sum / EVAL_WINDOWS);
}

// Samples a new story: starts from the end-of-text token, as if a story had just ended, and samples
// each next token at temperature until the model ends the story or max_tokens are out.
static string generate_story(GPT &model, const BPETokenizer &tokenizer, size_t max_tokens, float temperature)
{
    NoGrad no_grad;
    vector<uint32_t> ids = {tokenizer.eot()};

    vector<double> weights(VOCAB_SIZE);
    while (ids.size() <= max_tokens)
    {
        size_t len = min(ids.size(), BLOCK_SIZE);
        const Tensor logits = model.forward(Tensor({1, len}, vector<float>(ids.end() - len, ids.end())));
        const float *last = logits.data() + (len - 1) * VOCAB_SIZE;

        float top = *max_element(last, last + VOCAB_SIZE);
        for (size_t v = 0; v < VOCAB_SIZE; v++)
            weights[v] = exp((last[v] - top) / temperature);
        uint32_t next = uint32_t(discrete_distribution<size_t>(weights.begin(), weights.end())(Random::engine()));
        if (next == tokenizer.eot())
            break;
        ids.push_back(next);
    }
    return tokenizer.decode(vector<uint32_t>(ids.begin() + 1, ids.end()));
}

// True if out is missing or older than any of the files it is made from.
static bool stale(const string &out, const vector<string> &inputs)
{
    if (!filesystem::exists(out))
        return true;
    auto built = filesystem::last_write_time(out);
    return any_of(inputs.begin(), inputs.end(), [&](const string &in) { return filesystem::last_write_time(in) > built; });
}

int main()
{
    try
    {
        setvbuf(stdout, nullptr, _IOLBF, 0);

        for (const string &path : {TRAIN_TEXT, VAL_TEXT})
            if (!filesystem::exists(path))
                throw runtime_error("missing " + path +
                                    ": run python3 scripts/prepare_tinystories.py <TinyStories_all_data folder> first");

        BPETokenizer tokenizer;
        if (filesystem::exists(TOK_PATH))
            tokenizer.load(TOK_PATH);
        if (tokenizer.vocab_size() != VOCAB_SIZE)
        {
            printf("training a %zu-token tokenizer on the start of %s\n", VOCAB_SIZE, TRAIN_TEXT.c_str());
            tokenizer.train(Dataset::text_sample(TRAIN_TEXT, TOK_SAMPLE_BYTES), VOCAB_SIZE);
            tokenizer.save(TOK_PATH);
        }

        // Token files are rebuilt whenever their text or the tokenizer is newer.
        for (auto [text, bin] : {pair{TRAIN_TEXT, TRAIN_BIN}, pair{VAL_TEXT, VAL_BIN}})
            if (stale(bin, {text, TOK_PATH}))
            {
                printf("tokenizing %s into %s\n", text.c_str(), bin.c_str());
                Dataset::build(text, bin, tokenizer);
            }

        Dataset data(TRAIN_BIN, VAL_BIN);
        printf("%.1fM train tokens, %.1fM val tokens\n", data.size(Split::train) / 1e6, data.size(Split::val) / 1e6);

        GPT model = GPT(VOCAB_SIZE, EMBEDDING_DIMENSION, NUM_HEADS, HIDDEN, TRANSFORMER_BLOCKS);
        AdamW adam = AdamW(model.parameters(), LR_MAX, 0.9f, BETA2, 1e-8f, WEIGHT_DECAY);

        size_t n_params = 0;
        for (Tensor *p : model.parameters())
            n_params += p->numel();
        printf("%.2fM parameters, %zu steps of %zu tokens (%.0fM in all)\n", n_params / 1e6, MAX_STEPS,
               BATCH_SIZE * BLOCK_SIZE, MAX_STEPS * BATCH_SIZE * BLOCK_SIZE / 1e6);

        using Clock = chrono::steady_clock;
        auto ms_since = [](Clock::time_point t) { return chrono::duration<double, milli>(Clock::now() - t).count(); };

        auto start = Clock::now();
        double train_ms = 0;
        size_t last_log = 0;
        float best_val = numeric_limits<float>::infinity();
        size_t best_step = 0;

        for (size_t step = 0; step < MAX_STEPS; step++) {
            auto step_start = Clock::now();
            adam.set_lr(lr_schedule(step));

            auto [X, Y] = data.get_batch(Split::train, BATCH_SIZE, BLOCK_SIZE);
            Tensor logits = model.forward(X);
            Tensor loss = cross_entropy(logits, Y);

            model.zero_grad();
            loss.backward();

            float norm = clip_grad_norm(model.parameters(), 1.0);
            adam.step();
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
        for (size_t i = 0; i < SAMPLE_STORIES; i++)
            printf("\n--- story %zu from the step %zu model, temperature %.1f ---\n%s\n", i + 1,
                   best_step ? best_step : MAX_STEPS, TEMPERATURE,
                   generate_story(model, tokenizer, SAMPLE_TOKENS, TEMPERATURE).c_str());
    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
