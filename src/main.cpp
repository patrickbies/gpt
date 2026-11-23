#include "bpe/bpe.h"
#include "nn/Sequential.h"
#include "nn/layers/Activation.h"
#include "nn/layers/Linear.h"

constexpr int VOCAB_SIZE = 1024;
static_assert(VOCAB_SIZE <= 65536, "train.bin/val.bin store tokens as uint16_t");

static void write_tokens(const string &path, const uint16_t *p, size_t n)
{
    ofstream out(path, ios::binary);
    out.write(reinterpret_cast<const char *>(p), n * sizeof(uint16_t));
    out.close();
    if (!out)
        throw runtime_error("failed writing " + path);
}

// trains the tokenizer and overwrites data/tok.bin, data/train.bin, data/val.bin
static void tokenize()
{
    const string corpus = "data/shakespeare.txt";
    BPETokenizer tokenizer(VOCAB_SIZE, corpus);
    tokenizer.save("data/tok.bin");

    ifstream in(corpus, ios::binary);
    string text(istreambuf_iterator<char>(in), {});
    auto tokens = tokenizer.encode(text);

    // self-check: the saved file must reproduce the exact same token ids
    if (BPETokenizer("data/tok.bin").encode(text) != tokens)
        throw runtime_error("data/tok.bin does not reproduce the trained tokenizer");

    vector<uint16_t> t16(tokens.begin(), tokens.end());
    size_t n = t16.size() * 9 / 10;
    write_tokens("data/train.bin", t16.data(), n);
    write_tokens("data/val.bin", t16.data() + n, t16.size() - n);

    cout << "wrote data/tok.bin, data/train.bin (" << n << " tokens), data/val.bin ("
         << t16.size() - n << " tokens)\n";
}

static void roundtrip_test(BPETokenizer &tokenizer);

int main(int argc, char **argv)
{
    string cmd = argc > 1 ? argv[1] : "";
    try
    {
        if (cmd == "tokenize")
            tokenize();
        else if (cmd == "vocab")
            BPETokenizer("data/tok.bin").print_vocab();
        else if (cmd.empty())
        {
            BPETokenizer tokenizer("data/tok.bin");
            roundtrip_test(tokenizer);
        }
        else
        {
            cerr << "usage: ./build/gpt [tokenize|vocab]\n";
            return 1;
        }
    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << '\n';
        return 1;
    }

    // Test nn: 

    Sequential network({});
}

static void roundtrip_test(BPETokenizer &tokenizer)
{
    string test = R"TEST(
Hello, world! This is a test of my C++ BPE tokenizer.

To be, or not to be, that is the question.
ROMEO:
But, soft! What light through yonder window breaks?

Common words: the and for with that this would should.
Repeated patterns: aaaaaaaa abababab abcabcabc thththth
Numbers: 0123456789 1000 3.14159265 -42 1,000,000
Symbols: !@#$%^&*()_+-=[]{}|;:'",.<>/?\

Whitespace test:
    Four spaces
	One tab

Three empty lines follow:



Unicode: café naïve résumé
Emojis: 😀 🚀 🌍 ❤️
Other languages: 你好世界 Привет мир مرحبا بالعالم
Special characters: é ñ ü — “quotes” … © ™

C++ code:
int main() {
    std::cout << "Hello\nWorld!" << std::endl;
    return 0;
}

End of test.
)TEST";

    auto tokens = tokenizer.encode(test);
    string decoded = tokenizer.decode(tokens);

    cout << (test == decoded) << endl;

    cout << "Original bytes: " << test.size() << '\n';
    cout << "Encoded tokens: " << tokens.size() << '\n';
    cout << "Bytes/token: "
         << double(test.size()) / tokens.size() << '\n';
}