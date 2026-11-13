#include "bpe/bpe.h"

int main()
{
    BPETokenizer tokenizer(5069, "data/shakespeare.txt");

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