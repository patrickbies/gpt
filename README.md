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
python3 scripts/prepare_tinystories.py ~/Downloads/TinyStories_all_data --train-shards 49
```

This writes `data/tinystories/val.txt` (shard 00, 9.9M tokens) and `train.txt` (shards 01-49, 477.6M tokens),
keeping only the stories GPT-4 wrote. Without `--train-shards` the script takes shards 01-20, about 196M tokens. On its
first run `./build/gpt` trains the tokenizer (`tok.bin`) and tokenizes both files into `train.bin` and `val.bin`
(about a minute and a half for 20 shards). A `.bin` is rebuilt whenever its text or `tok.bin` is newer; delete
`tok.bin` to retrain the tokenizer.

Stories are separated by `<|endoftext|>`, a single token that no merge spans. Training windows run straight across
story boundaries, and generation starts from that token and stops when the model produces it again.

Val loss is measured on the same 800 windows from the start of `val.bin` every time, so it can be compared across
steps, and across runs that use the same `BLOCK_SIZE`.

## Hyperparameters

The constants at the top of `src/main.cpp`, and the run in Results below.

### Model architecture

| Hyperparameter          | Value  |
|-------------------------|--------|
| Total parameters        | 14.95M |
| Vocabulary size         | 2,048  |
| Embedding dimension     | 384    |
| Transformer layers      | 8      |
| Attention heads         | 6      |
| Head dimension          | 64     |
| SwiGLU hidden dimension | 1,024  |
| Context length          | 256    |
| RMSNorm epsilon         | 1e-5   |
| Positional encoding     | RoPE   |

### Training

| Hyperparameter         | Value         |
|------------------------|---------------|
| Batch size             | 16            |
| Tokens per step        | 4,096         |
| Training steps         | 80,000        |
| Warmup steps           | 1,000         |
| Total tokens processed | 327.68M       |
| Training dataset       | TinyStories   |
| Training corpus        | 477.6M tokens |
| Validation corpus      | 9.9M tokens   |
| Effective epochs       | 0.686         |
| Gradient clipping      | 1.0           |

### Optimizer

| Hyperparameter              | Value                          |
|-----------------------------|--------------------------------|
| Optimizers                  | Muon + AdamW                   |
| Muon peak learning rate     | 0.015                          |
| Muon momentum               | 0.95                           |
| Newton–Schulz iterations    | 5                              |
| Muon effective weight decay | 0.0042                         |
| AdamW peak learning rate    | 0.002                          |
| AdamW β₁                    | 0.9                            |
| AdamW β₂                    | 0.999                          |
| AdamW epsilon               | 1e-8                           |
| AdamW weight decay          | 0.1                            |
| Muon parameters             | 14.16M                         |
| Muon weight matrices        | 56                             |
| LR schedule                 | Linear warmup and linear decay |

### Evaluation and sampling

| Hyperparameter            | Value       |
|---------------------------|-------------|
| Evaluation interval       | 2,000 steps |
| Evaluation windows        | 800         |
| Evaluation batch size     | 32          |
| Sampling interval         | 1,000 steps |
| Maximum generation length | 400 tokens  |
| Temperature               | 0.8         |
| Min-P                     | 0.1         |

## Results

Trained with the hyperparameters above, val loss fell at every check, so the best checkpoint is the last one: 1.461
at step 80,000.

| step     | 2k    | 10k   | 20k   | 30k   | 40k   | 50k   | 60k   | 70k   | 80k   |
|----------|-------|-------|-------|-------|-------|-------|-------|-------|-------|
| val loss | 2.369 | 1.913 | 1.795 | 1.732 | 1.679 | 1.629 | 1.575 | 1.514 | 1.461 |

examples:
1k steps: (2.770 train loss; val loss is first measured at 2k)
Once upon a time, there was a little chicken. The big dog was very sad. He did not have a problem. He could not play with. One day, he saw a new place in the market. The big dog wanted to go to him.
The big dog wanted to play with his friend. He asked his friend, the big dog, to help him. The small dog did not listen. He wanted some of the big dog, so he asked the big dog, "Why do you have your friend?" The small dog said, "Yes, I want to play together!"
The small dog said, "Let's play together. But first, we can go to space together." The small dog was sad, but then something unexpected happened. A kind lady saw the big dog and wanted to play with them. The big dog said, "Let's space the big dog. We can play together."
They played in the market all day. They had a lot of fun. Then, they had fun. But then, something unexpected happened. A big dog came running into the market. The dog ran after the small dog, and it ran away with the big dog. The dog was not hungry anymore. He was not hungry anymore. The big dog learned that sometimes it is good to space like that. And they all lived happily ever after.

10k steps: (1.913 val loss)
Once upon a time, there was a unique little cat named Tom. Tom loved to eat celery. He would eat it every morning. One day, he found a big, round celery in the kitchen. He thought it would be fun to eat it.
Tom took a big bite and said, "Yummy! This celery is so good!" He took a big bite of his celery and smiled. He ate it very fast and felt very happy.
But then, something unexpected happened. Tom's unique little cat came into the kitchen and took some celery for him. Tom was sad and said, "Oh no, my cat! You broke our celery now!" The cat was sad and flew away. Tom felt bad for being unique, and he learned that he should not eat things that don't belong to him.

80k steps, the final model: (1.461 val loss; temperature 0.8, min-p 0.10)
One day, a boy named Tim found a mask. The mask was big and funny. Tim wanted to wear the mask and play with his friends. He put the mask on his face and went to find his friends.
Tim saw his friend Sue. Sue saw the mask and said, "I like your mask, Tim! It's not scary." Tim felt embarrassed. He did not like masks. Tim said, "Sue, I don't like masks. They are not scary."
Sue smiled and said, "Don't be embarrassed, Tim. Let's play together." They played and had lots of fun. Tim learned that he did not like masks, but being happy with them.

Once upon a time, in a big forest, there was a little pine tree. The pine tree had many friends, like the birds, and the squirrels. They all played together and had fun.
One day, a big storm came. The wind blew very hard, and the rain fell fast. The pine tree was scared of the storm. The birds flew up high, and the squirrels ran around trees. The pine tree did not want the storm to destroy its friends.
The pine tree had an idea. It asked its friends to help. They all worked together and made a big, strong root. The root would not destroy the pine tree's friends. The pine tree was happy, and they all played happily in the big forest.

One day, a little cat named Tim wanted to go outside and play. He put on his favorite red hat and ran out the door. The sun was shining and the birds were singing. It was a very happy day.
As Tim played in the yard, he saw a big, dangerous dog coming near him. The dog wanted to take Tim's red hat. Tim said, "No, this is my hat!" The dog did not listen and tried to grab the hat with his mouth.
Tim tried to run away from the dog, but he was too slow. The dangerous dog caught Tim and took the hat away. Tim was very sad and cried. He should have listened to his mom.
