# gpt

```
cmake -S . -B build     # one-time setup: creates the build/ folder
cmake --build build     # compile; run this after every change
./build/gpt             # run from the repo root; trains data/tok.bin if missing (delete it to retrain), then runs the network
./build/tensor_test     # tensor + autograd tests
./build/data_test       # tokenizer + dataset tests
```
