import argparse
from collections import Counter
from pathlib import Path
import torch

from data import load, read_rows, save, save_rows
from translator import Translator, State, greedy, stream, LIMIT


def oracle(teacher):
    def decide(state, predict):
        token = predict().token
        return state.written < len(teacher) and token == teacher[state.written]
    return decide


def rollout(mt, source, limit=LIMIT):
    teacher = greedy(mt, source, limit)
    result = stream(mt, source, oracle(teacher), limit)
    if result["tokens"] != teacher:
        raise AssertionError("Oracle diverged from full-source greedy target")
    return result


@torch.inference_mode()
def teachers(mt, sources):
    x = mt.tok(sources, padding=True, return_tensors="pt").to(mt.device)
    if x.input_ids.size(1) > mt.model.config.max_position_embeddings:
        raise ValueError("Source exceeds Marian's position limit")
    output = mt.model.generate(**x, num_beams=1, do_sample=False, max_new_tokens=LIMIT,
                               forced_eos_token_id=None)
    for seq in output[:, 1:].tolist():
        yield tuple(seq[:seq.index(mt.eos)] if mt.eos in seq else seq)


def decisions(mt, row, teacher):
    words = row["source"].split()
    decide = oracle(teacher)
    i, j = 1, 0
    while i < len(words) and j < LIMIT:
        ids = teacher[:j]
        s = State(" ".join(words[:i]), ids, mt.decode(ids), i, j, False)
        pred = mt.predict(s.source, ids)
        write = decide(s, lambda: pred)
        yield dict(id=row["id"], **vars(s), **vars(pred), action="WRITE" if write else "READ")
        if write:
            j += 1
        else:
            i += 1


def labels(mt, rows, batch):
    for i in range(0, len(rows), batch):
        part = rows[i:i+batch]
        for row, teacher in zip(part, teachers(mt, [r["source"] for r in part])):
            yield from decisions(mt, row, teacher)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/dev"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--splits", nargs="+", choices=["train", "validation", "test"],
                   default=["validation", "train", "test"])
    a = p.parse_args()
    mt = Translator(a.device)
    counts = load(a.out / 'classes.json') if (a.out / 'classes.json').exists() else {}
    for split in a.splits:
        path = a.out / f"{split}_states.jsonl"
        if not path.exists():
            rows = read_rows(a.out / f"{split}.jsonl")
            save_rows(path, labels(mt, rows, a.batch))
        counts[split] = Counter(r["action"] for r in read_rows(path))
        print(split, counts[split], flush=True)
    save(a.out / "classes.json", counts)


if __name__ == "__main__":
    main()
