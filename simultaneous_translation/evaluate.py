import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import torch
from sacrebleu.metrics import BLEU, CHRF
from simuleval.evaluator.scorers.latency_scorer import ALScorer

from data import load, read_rows, save, save_rows
from oracle import oracle, rollout
from policies import confidence, learned, wait_all, wait_k
from translator import Translator, stream

FIXED = {f"wait-{k}": wait_k(k) for k in (1, 3, 5, 7)}


def lagging(n, delays):
    if delays:
        return ALScorer(use_ref_len=False).compute(SimpleNamespace(delays=delays, source_length=n))


def clock(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return perf_counter()


def evaluate(mt, rows, name, policy, directory, teachers=None):
    hypotheses, references, al, first, seconds = [], [], [], [], []
    statuses, targets = [], []
    def runs():
        for row in rows:
            source = row["source"]
            teacher = teachers[len(targets)] if teachers is not None else None
            decide = oracle(teacher) if teacher is not None else policy
            mt.cached_source = None
            start = clock(mt.device)
            result = stream(mt, source, decide)
            elapsed = clock(mt.device) - start
            if teacher is not None and result["tokens"] != teacher:
                raise AssertionError(f"Teacher mismatch for {row['id']}")
            targets.append(result["tokens"])
            delays = result["delays"]
            lag = lagging(len(source.split()), delays)
            
            if delays:
                al.append(lag)
                first.append(delays[0])
            seconds.append(elapsed)
            statuses.append(result["status"])
            hypotheses.append(result["output"])
            references.append(row["reference"])
            yield dict(**row, **result, seconds=elapsed, al=lag)

    save_rows(directory / f"{name}.jsonl", runs())
    n = len(rows)
    metrics = dict(n=n, bleu=BLEU().corpus_score(hypotheses, [references]).score,
                   chrf=CHRF().corpus_score(hypotheses, [references]).score,
                   al=mean(al) if al else None, first=mean(first) if first else None,
                   latency_n=len(al), seconds_per_sentence=mean(seconds),
                   complete=sum(s == "complete" and bool(h.strip())
                                for s, h in zip(statuses, hypotheses)) / n,
                   truncated=statuses.count("truncated") / n)
    
    print(name, metrics, flush=True)


    return metrics, targets


def feasibility(mt, out, n):
    rows = read_rows(out / "validation.jsonl")[:n]
    dest = out / "feasibility"
    dest.mkdir(exist_ok=True)
    baseline, teachers = evaluate(mt, rows, "wait-all", wait_all, dest)
    privileged, _ = evaluate(mt, rows, "oracle", None, dest, teachers)
    save(dest / "metrics.json", {"wait-all": baseline, "oracle": privileged,"teacher_matches": len(rows), "device": mt.device})


def select_fixed(metrics):
    best = max(m["bleu"] for m in metrics.values())
    eligible = [k for k, m in metrics.items() if m["bleu"] >= best - 1]

    return min(eligible, key=lambda k: (metrics[k]["al"], -metrics[k]["bleu"]))


def fixed(mt, out):
    rows = read_rows(out / "validation.jsonl")
    dest = out / "fixed"
    dest.mkdir(exist_ok=True)
    scores = {k: evaluate(mt, rows, k, f, dest)[0] for k, f in FIXED.items()}
    save(dest / "metrics.json", dict(scores=scores, selected=select_fixed(scores)))


def compare(scores, baseline):
    ref = scores[baseline]
    results = {}
    for name in ("length", "logistic", "context", "hybrid"):
        point = scores[name]
        delta = point["bleu"] - ref["bleu"]
        valid = all(m["latency_n"] == m["n"] for m in (point, ref)) and ref["al"] > 0
        gain = 1 - point["al"]/ref["al"] if valid else None
        results[name] = dict(bleu_delta=delta, al_reduction=gain,
                             meets_target=valid and gain >= .20 - 1e-12 and delta >= -1)
    return dict(fixed=baseline, comparisons=results)


def plot(scores, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    points = sorted((m["al"], -m["bleu"]) for k, m in scores.items()
                    if k != "oracle" and m["al"] is not None)
    frontier = []
    for lag, neg_bleu in points:
        if not frontier or -neg_bleu > frontier[-1][1]:
            frontier.append((lag, -neg_bleu))
    if frontier:
        ax.plot(*zip(*frontier), color="#79959a", ls="--", lw=1.4, zorder=1)
    for (name, m), marker in zip(scores.items(), "os^DvXP*<>h"):
        if m["al"] is not None:
            label = f"{name:11} {m['al']:5.2f}  {m['bleu']:5.2f}"
            ax.scatter(m["al"], m["bleu"], marker=marker, s=90, edgecolor="#23344b",
                       linewidth=.65, label=label, zorder=2)
    ax.set(xlabel="Average Lagging (source words)", ylabel="Corpus BLEU")
    ax.text(0, -.19, "Dashed line  /  Pareto frontier excluding the privileged oracle",
            transform=ax.transAxes, color="#506774", fontsize=9)
    ax.set_title(f"English to Spanish   /   {scores['wait-all']['n']} test sentences",
                 loc="left", pad=15, weight="bold")
    ax.grid(alpha=.16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), frameon=False,
              title="Policy          AL    BLEU", title_fontproperties={"family": "monospace"},
              prop={"family": "monospace"})
    fig.savefig(path, dpi=160)
    plt.close(fig)


def challenges(mt, policy, name, dest):
    pairs = load(Path(__file__).with_name("challenge.json"))
    def runs():
        for category, *pair in pairs:
            for i, source in enumerate(pair):
                result = rollout(mt, source) if name == "oracle" else stream(mt, source, policy)
                yield dict(id=f"{category}-{i}", source=source, **result)
    save_rows(dest / f"{name}.jsonl", runs())


def final(mt, out, batch):
    from train import LINEAR, NEURAL, classification, scorer, targets
    rows, states = [read_rows(out / f) for f in ("test.jsonl", "test_states.jsonl")]
    dest, challenge = out / "evaluation", out / "challenge"
    for directory in (dest, challenge):
        directory.mkdir(exist_ok=True)
    selected = load(out / "fixed/metrics.json")["selected"]
    scores, classes = {}, {}
    scores["wait-all"], teachers = evaluate(mt, rows, "wait-all", wait_all, dest)
    scores["oracle"], _ = evaluate(mt, rows, "oracle", None, dest, teachers)
    challenges(mt, wait_all, "wait-all", challenge)
    challenges(mt, None, "oracle", challenge)
    for name in (*FIXED, "confidence", *LINEAR, *NEURAL):
        if name in FIXED:
            policy = FIXED[name]
        else:
            threshold = load(out / f"{name}.json")["threshold"]
            score = scorer(out, name, mt.device, batch)
            classes[name] = classification(targets(states), score(states) >= threshold)
            policy = confidence(threshold) if name == "confidence" else learned(
                score, threshold, name == "hybrid")
        scores[name], _ = evaluate(mt, rows, name, policy, dest)
        challenges(mt, policy, name, challenge)
    save(dest / "classification.json", classes)
    save(dest / "translation.json", scores)
    save(dest / "objective.json", compare(scores, selected))
    plot(scores, dest / "pareto.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["feasibility", "fixed", "final"])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/dev"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    mt = Translator(a.device)
    mt.predict("Warm up.", ())
    if a.stage == "feasibility":
        feasibility(mt, a.out, a.limit)
    elif a.stage == "fixed":
        fixed(mt, a.out)
    else:
        final(mt, a.out, a.batch)


if __name__ == "__main__":
    main()
