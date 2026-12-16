"""Extracts the stories from TinyStories' JSON shards into the text files the trainer reads.

    python3 scripts/prepare_tinystories.py ~/Downloads/TinyStories_all_data

writes data/tinystories/val.txt from data00.json and data/tinystories/train.txt from data01.json onward,
each story followed by <|endoftext|>. Only stories GPT-4 wrote are kept, as in the dataset's V2 release
(its authors found the GPT-3.5 ones lower quality); --all-sources keeps those too. Stories with any
non-ASCII character (about 1.5%) are dropped, so rare stray symbols don't take up the vocabulary.
"""

import argparse
import json
import pathlib

EOT = "<|endoftext|>"  # must match BPETokenizer::EOT


def stories(shard, all_sources):
    for record in json.loads(shard.read_text()):
        story = record["story"].strip()
        if story and story.isascii() and EOT not in story and (all_sources or record.get("source") == "GPT-4"):
            yield story


def write(out, shards, all_sources):
    count = 0
    with open(out, "w") as f:
        for shard in shards:
            for story in stories(shard, all_sources):
                f.write(story + EOT)
                count += 1
    print(f"{out}: {count} stories from {len(shards)} shard(s), {out.stat().st_size / 1e6:.0f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=pathlib.Path, help="the unpacked TinyStories_all_data folder")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/tinystories"))
    parser.add_argument("--train-shards", type=int, default=20,
                        help="shards for the train split, from data01.json on (default 20, about 190M tokens)")
    parser.add_argument("--all-sources", action="store_true", help="keep the GPT-3.5 stories too")
    args = parser.parse_args()

    shards = sorted(args.src.glob("data*.json"))
    if len(shards) < 2:
        raise SystemExit(f"no dataNN.json shards in {args.src}")

    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "val.txt", shards[:1], args.all_sources)
    write(args.out / "train.txt", shards[1:1 + args.train_shards], args.all_sources)


if __name__ == "__main__":
    main()
