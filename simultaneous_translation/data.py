import argparse
from collections import Counter
import json
from pathlib import Path
import random

DATASET = "Helsinki-NLP/opus-100"
REVISION = "805090dc28bf78897da9641cdf08b61287580df9"
SPLITS = ("test", "validation", "train")  # reserve held-out sources first


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def save_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    tmp.replace(path)


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


def sample(corpus, sizes, seed, skip_test=0):
    reserved, audit, selected = {}, {}, {}
    for split in SPLITS:
        unique, counts = {}, Counter()
        for i, item in enumerate(corpus[split]):
            pair = item["translation"]
            source = " ".join(pair["en"].split())
            key = source.casefold()
            if not source or not pair["es"].strip():
                counts["empty"] += 1
            elif key in reserved:
                counts["overlap_" + reserved[key]] += 1
            elif key in unique:
                counts["within_split"] += 1
            else:
                unique[key] = i
        if split != "train":
            reserved.update(dict.fromkeys(unique, split))
        audit[split] = dict(official=len(corpus[split]), eligible=len(unique), **counts)
        indices = list(unique.values())
        random.Random(seed).shuffle(indices)
        if split == "test":
            if skip_test < 0:
                raise ValueError("--skip-test must be nonnegative")
            indices = indices[skip_test:]
        if not 0 < sizes[split] <= len(indices):
            raise ValueError(f"Invalid size for {split}, available {len(indices)}")
        rows = []
        for i in indices[:sizes[split]]:
            pair = corpus[split][i]["translation"]
            rows.append(dict(id=f"{split}-{i}", source=" ".join(pair["en"].split()),
                             reference=pair["es"]))
        selected[split] = rows
    return selected, audit


def statistics(rows, field):
    from nltk import bigrams
    uni, bi = Counter(), Counter()
    for row in rows:
        tokens = row[field].split()
        uni.update(tokens)
        bi.update(" ".join(pair) for pair in bigrams(tokens))
    return dict(sentences=len(rows), mean_words=sum(uni.values()) / len(rows),
                vocabulary=len(uni), unigrams=uni.most_common(10), bigrams=bi.most_common(10))


def main():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/dev"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-test", type=int, default=0, help="Reserve the first N pilot test rows")
    for split in SPLITS:
        p.add_argument("--" + split, type=int, default=100)
    a = p.parse_args()
    sizes = {s: vars(a)[s] for s in SPLITS}
    config = dict(dataset=DATASET, revision=REVISION, sizes=sizes, seed=a.seed)

    if a.skip_test:
        config["skip_test"] = a.skip_test
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "config.json"

    if manifest.exists() and load(manifest) != config:
        p.error("Choose a new --out for a different sample.")
    files = {s: hf_hub_download(DATASET, f"en-es/{s}-00000-of-00001.parquet", repo_type="dataset", revision=REVISION) for s in SPLITS}
    rows, audit = sample(load_dataset("parquet", data_files=files), sizes, a.seed, a.skip_test)
    stats = {}

    for split, pairs in rows.items():
        save_rows(a.out / f"{split}.jsonl", pairs)
        stats[split] = {k: statistics(pairs, k) for k in ("source", "reference")}
    save(manifest, config)
    save(a.out / "stats.json", dict(audit=audit, samples=stats))
    print(audit, sizes)


if __name__ == "__main__":
    main()
