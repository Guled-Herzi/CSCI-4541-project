import argparse
from pathlib import Path
import joblib
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import load, read_rows, save
from policies import features

BERT = "distilbert/distilbert-base-multilingual-cased"
REVISION = "45c032ab32cc946ad88a166f7cb282f58c753c2e"
LINEAR = ("length", "logistic")
NEURAL = ("context", "hybrid")
NUMERIC = ("confidence", "entropy", "margin", "read", "written")


def targets(rows):
    return np.array([int(r["action"] == "WRITE") for r in rows])


def classification(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)

    return dict(accuracy=accuracy_score(y, pred), precision=p.mean(), recall=r.mean(),
                macro_f1=f.mean(), write_precision=p[1], write_recall=r[1],
                confusion=confusion_matrix(y, pred, labels=[0, 1]).tolist())


def tune(y, probabilities):
    options = []
    for t in range(5, 100, 5):
        scores = classification(y, probabilities >= t/100)
        options.append(dict(threshold=t/100, **scores))

    return max(options, key=lambda x: (x["macro_f1"], -abs(x["threshold"] - .5)))


def linear(rows, name):
    model = make_pipeline(DictVectorizer(), StandardScaler(with_mean=False),
                          LogisticRegression(max_iter=1000, random_state=42))
    return model.fit([features(r, name == "length") for r in rows], targets(rows))


def numbers(rows):
    return torch.tensor([[r[k] for k in NUMERIC] for r in rows], dtype=torch.float32)


class Classifier(nn.Module):
    def __init__(self, hybrid, length):
        super().__init__()
        from transformers import AutoTokenizer, DistilBertModel
        self.tokenizer = AutoTokenizer.from_pretrained(BERT, revision=REVISION,
                                                       truncation_side="left")
        self.encoder = DistilBertModel.from_pretrained(BERT, revision=REVISION)
        self.length, self.hybrid = length, hybrid
        self.register_buffer("center", torch.zeros(5))
        self.register_buffer("scale", torch.ones(5))
        dim = self.encoder.config.dim + (5 if hybrid else 0)
        self.head = nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(.1), nn.Linear(128, 2))

    def forward(self, rows):
        device = self.center.device

        x = self.tokenizer([r["source"] for r in rows], [r["target"] for r in rows],
                           truncation=True, max_length=self.length, padding=True,
                           return_tensors="pt").to(device)
        h = self.encoder(**x).last_hidden_state[:, 0]

        if self.hybrid:
            z = (numbers(rows).to(device) - self.center) / self.scale
            h = torch.cat((h, z), dim=1)

        return self.head(h)


@torch.no_grad()
def probabilities(model, rows, batch):
    model.eval()

    return torch.cat([model(rows[i:i+batch]).softmax(-1)[:, 1]
                      for i in range(0, len(rows), batch)]).cpu().numpy()


def weighted_loss(logits, labels, write_weight=1.0, reduction="mean"):
    
    if not np.isfinite(write_weight) or write_weight <= 0:
        raise ValueError("WRITE weight must be finite and positive")
    
    weights = logits.new_tensor([1.0, write_weight])
    losses = nn.functional.cross_entropy(logits, labels, weight=weights, reduction="none")
    return losses if reduction == "none" else losses.mean()


def fit_neural(a, name, train, valid):
    torch.manual_seed(42)
    model = Classifier(name == "hybrid", a.length)
    if model.hybrid:
        x = numbers(train)
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0, unbiased=False).clamp_min(1e-6))
    model.to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr)
    amp = a.device.startswith("cuda") and not a.fp32
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    best = None

    for epoch in range(1, a.epochs+1):
        model.train()

        for rows in torch.utils.data.DataLoader(train, batch_size=a.batch, shuffle=True,
                                                collate_fn=list):
            optimizer.zero_grad(set_to_none=True)
            y = torch.as_tensor(targets(rows), dtype=torch.long, device=a.device)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = weighted_loss(model(rows), y, a.write_weight)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        stats = tune(targets(valid), probabilities(model, valid, a.batch))
        print(name, epoch, stats, flush=True)

        if getattr(a, "final_epoch", False) or best is None or stats["macro_f1"] > best["macro_f1"]:
            best = dict(**stats, epoch=epoch, length=a.length, lr=a.lr, batch=a.batch,
                        epochs=a.epochs, amp=amp, write_weight=a.write_weight)
            torch.save(model.state_dict(), a.out / f"{name}.pt")
    return best


def scorer(out, name, device, batch):
    if name == "confidence":
        return lambda rows: np.array([r["confidence"] for r in rows])
    if name in LINEAR:
        clf = joblib.load(out / f"{name}.joblib")
        def score(rows):
            return clf.predict_proba([features(r, name == "length") for r in rows])[:, 1]
        return score
    length = load(out / f"{name}.json")["length"]
    clf = Classifier(name == "hybrid", length)
    clf.load_state_dict(torch.load(out / f"{name}.pt", map_location="cpu", weights_only=True))
    clf.to(device)

    return lambda rows: probabilities(clf, rows, batch)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["linear", *NEURAL])
    p.add_argument("--out", type=Path, default=Path("results/dev"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--write-weight", type=float, default=1.0)
    a = p.parse_args()

    if not np.isfinite(a.write_weight) or a.write_weight <= 0:
        p.error("--write-weight must be finite and positive")
    train, valid = [read_rows(a.out / f"{s}_states.jsonl") for s in ("train", "validation")]

    if a.write_weight != 1.0:
        a.out = a.out / f"write-{a.write_weight:g}"
        a.out.mkdir(exist_ok=True)

    if a.model == "linear":
        for name in ("confidence", *LINEAR):
            if name in LINEAR:
                joblib.dump(linear(train, name), a.out / f"{name}.joblib")
            scores = tune(targets(valid), scorer(a.out, name, a.device, a.batch)(valid))
            save(a.out / f"{name}.json", scores)
            print(name, scores)
    else:
        save(a.out / f"{a.model}.json", fit_neural(a, a.model, train, valid))


if __name__ == "__main__":
    main()
