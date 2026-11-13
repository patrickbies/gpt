# gpt

```
cmake -S . -B build     # one-time setup: creates the build/ folder
cmake --build build     # compile; run this after every change
./build/gpt tokenize    # trains the tokenizer on data/shakespeare.txt, (over)writes data/tok.bin, train.bin, val.bin
./build/gpt             # tokenizer round-trip test using data/tok.bin (run from the repo root)
./build/gpt vocab       # print every token in data/tok.bin
```
