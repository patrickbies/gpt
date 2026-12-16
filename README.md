# gpt

```
cmake -S . -B build     # one-time setup: creates the build/ folder
cmake --build build     # compile; run this after every change
./build/gpt             # run from the repo root: trains, keeps the best checkpoint, then writes a few stories

caffeinate -is ./build/gpt 2>&1 | tee data/tinystories/train.log
```

## Data: TinyStories

Download `TinyStories_all_data.tar.gz` from https://huggingface.co/datasets/roneneldan/TinyStories, unpack it, then:

```
python3 scripts/prepare_tinystories.py ~/Downloads/TinyStories_all_data
```

This writes `data/tinystories/val.txt` (shard 00) and `train.txt` (shards 01-20, about 196M tokens), keeping only
the stories GPT-4 wrote. On its first run `./build/gpt` trains the tokenizer (`tok.bin`) and tokenizes both files
into `train.bin` and `val.bin`, which takes about a minute and a half. A `.bin` is rebuilt whenever its text or
`tok.bin` is newer; delete `tok.bin` to retrain the tokenizer.

Stories are separated by `<|endoftext|>`, a single token that no merge spans. Training windows run straight across
story boundaries, and generation starts from that token and stops when the model produces it again.

Val loss is measured on the same 800 windows from the start of `val.bin` every time, so it can be compared across
steps, and across runs that use the same `BLOCK_SIZE`.
