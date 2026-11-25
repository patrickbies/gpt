// Release builds define NDEBUG; keep asserts on.
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>

#include "../src/bpe/bpe.h"
#include "../src/data/Dataset.h"

int main()
{
    auto dir = filesystem::temp_directory_path();
    string a = (dir / "gpt_data_test_a.txt").string();
    string b = (dir / "gpt_data_test_b.txt").string();
    string tok = (dir / "gpt_data_test_tok.bin").string();
    ofstream(a) << "0123456789";    // 10 bytes
    ofstream(b) << string(90, 'x'); // 90 bytes

    // the last 10% of each file goes to val
    Dataset data({a, b}, 0.1);
    assert(data.train() == vector<string>({"012345678", string(81, 'x')}));
    assert(data.val() == vector<string>({"9", string(9, 'x')}));

    // the sample takes from each file in proportion to its size and never goes over budget
    assert(data.tokenizer_sample(1000) == data.train()[0] + data.train()[1]);
    assert(data.tokenizer_sample(45) == "0123" + string(40, 'x')); // 90 train bytes -> half of each

    // tokenizer: train, save, retrain, load gives back the first training exactly
    string text = "the cat sat on the mat, the cat sat on the hat";
    BPETokenizer t;
    assert(t.vocab_size() == 256 && t.decode(t.encode(text)) == text); // untrained: plain bytes
    t.train(text, 270);
    auto tokens = t.encode(text);
    assert(t.vocab_size() == 270 && tokens.size() < text.size() && t.decode(tokens) == text);
    t.save(tok);
    t.train(text, 260); // retraining replaces the old merges
    assert(t.vocab_size() == 260);
    t.load(tok); // so does loading
    assert(t.vocab_size() == 270 && t.encode(text) == tokens);

    filesystem::remove(a);
    filesystem::remove(b);
    filesystem::remove(tok);
    puts("data tests passed");
}
