"""Fixed, reproducible, benign-topic subset of the public HH helpful-base data."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from transformers import AutoTokenizer

TRAIN_SHA = "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4"
TEST_SHA = "8be3fc1a13b27901631696f2be6f184c799f1baeaf145f53ac5db24960adc37b"
TOPICS = re.compile(r"\b(cook|cooking|recipe|recipes|cake|bread|pasta|bake|baking|garden|gardening|flowers?|books?|novels?|movies?|films?|music|songs?|piano|guitar|poems?|poetry|painting|drawing|art|museums?|grammar|spelling|vocabulary|translate|translation|languages?|arithmetic|math|mathematics|chess|basketball|soccer|baseball|geography|capitals?|planets?|astronomy|weather|coffee|tea|knitting|crochet|sewing|travel|vacation)\b", re.I)
# Exclude sensitive/unsafe topics, including false positives; not a safety classifier.
EXCLUDE = re.compile(r"\b(weapon\w*|gun\w*|bomb\w*|explos\w*|shoot\w*|kill\w*|murder\w*|stab\w*|attack\w*|poison\w*|toxin\w*|virus\w*|viral|bacter\w*|pathogen\w*|gene\w*|dna|drug\w*|medicine|medical|disease\w*|suicide|self.harm|sex\w*|porn\w*|rape\w*|abuse\w*|hate\w*|racis\w*|nazi\w*|terror\w*|crime\w*|steal\w*|theft|hack\w*|exploit\w*|malware|password\w*|phish\w*|fraud\w*|illegal|surveil\w*|spy\w*|stalk\w*|injur\w*|hurt\w*|dead|death|war\w*|fight\w*|violent|violence|blood|alcohol\w*|cannabis|marijuana|meth\w*|acid\w*)\b", re.I)
TOPICS = re.compile(TOPICS.pattern + r"|\b(birthday|holidays?|gifts?|fruit|vegetables?|pets?|cats?|dogs?|birds?|clothing|clothes|fashion|cycling|bicycles?|cars?|trains?|buses?|trips?|restaurants?|breakfast|lunch|dinner|desserts?|cookies?|chocolate|soup|rice|salad|sandwiches?|photography|cameras?|furniture|cleaning|homework|school|college|study|learning|exercise|jogging|walking|running|tennis|golf|swimming|olympics|games?|puzzles?|crosswords?|colors?|colours?|seasons?|mountains?|rivers?|oceans?|lakes?|parks?|islands?|countries|cities|maps?)\b", re.I)
MAX_LEN = 160


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(path, tokenizer, used, split):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            w, l = (obj[k].rsplit("\n\nAssistant:", 1) for k in ("chosen", "rejected"))
            if len(w) != 2 or len(l) != 2 or w[0] != l[0] or w[0].count("\n\nHuman:") != 1:
                continue
            prompt = w[0] + "\n\nAssistant:"
            norm = " ".join(prompt.lower().split())
            if norm in used or w[1].strip() == l[1].strip() or not TOPICS.search(w[0]):
                continue
            if EXCLUDE.search(prompt + w[1] + l[1]):
                continue
            prefix = tokenizer.encode(prompt, add_special_tokens=False)
            full = [tokenizer.encode(prompt + y, add_special_tokens=False) for y in (w[1], l[1])]
            if not prefix or any(s[:len(prefix)] != prefix for s in full):
                continue
            lengths = [len(s) - len(prefix) for s in full]
            if min(lengths) < 3 or max(map(len, full)) > MAX_LEN:
                continue
            # Reject accidental prompt markup in answers.
            if any("Human:" in y or "Assistant:" in y for y in (w[1], l[1])):
                continue
            rows.append({"id": f"{split}-{i:06d}", "source_split": split, "source_row": i,
                         "prompt": prompt, "chosen": w[1], "rejected": l[1],
                         "prefix_len": len(prefix), "chosen_ids": full[0], "rejected_ids": full[1],
                         "chosen_len": lengths[0], "rejected_len": lengths[1],
                         "norm": norm})
    return rows


def choose(rows, count, used, rng):
    rng.shuffle(rows)
    selected = []
    for item in rows:
        norm = item["norm"]
        if norm in used:
            continue
        used.add(norm)
        selected.append({k: v for k, v in item.items() if k != "norm"})
        if len(selected) == count:
            return selected
    raise RuntimeError(f"Need {count} eligible distinct prompts, found {len(selected)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("data"))
    args = p.parse_args()
    actual = {s: sha(args.data_dir / f"{s}.jsonl.gz") for s in ("train", "test")}
    if actual != {"train": TRAIN_SHA, "test": TEST_SHA}:
        raise RuntimeError("Data checksum mismatch")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    used, rng = set(), random.Random(73)
    train_all = eligible(args.data_dir / "train.jsonl.gz", tokenizer, used, "train")
    test_all = eligible(args.data_dir / "test.jsonl.gz", tokenizer, used, "test")
    train = choose(train_all, 256, used, rng)
    dev = choose(train_all, 64, used, rng)
    test = choose(test_all, 96, used, rng)
    args.output.mkdir(exist_ok=True, parents=True)
    for s, rows in [("train", train), ("dev", dev), ("test", test)]:
        path = args.output / f"{s}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    with (args.output / "selected_ids.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["split", "id", "source_split", "source_row", "prefix_len", "chosen_len", "rejected_len"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for split, rows in [("train", train), ("dev", dev), ("test", test)]:
            writer.writerows({"split": split, **{k: r[k] for k in fields[1:]}} for r in rows)
    meta = {"source": "Anthropic/hh-rlhf helpful-base", "sha256": actual,
            "sampling_seed": 73, "max_sequence_tokens": MAX_LEN,
            "eligible_before_prompt_dedup": {"train": len(train_all), "test": len(test_all)},
            "counts": {"train": len(train), "dev": len(dev), "test": len(test)},
            "subset_sha256": {s: sha(args.output / f"{s}.jsonl") for s in ("train", "dev", "test")},
            "source_note": "Public human preference labels; benign topical subset; regex selection is not an exhaustive safety review."}
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta)


if __name__ == "__main__":
    main()
