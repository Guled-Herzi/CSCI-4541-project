from collections import Counter
from nltk import bigrams, wordpunct_tokenize


def wait_all(s, predict):
    return False  # simulator flushes at end of source


def wait_k(k):
    return lambda s, predict: s.read >= k + s.written


def confidence(threshold):
    return lambda s, predict: predict().confidence >= threshold


def features(row, length_only=False):
    x = Counter(read=row["read"], written=row["written"])
    if not length_only:
        for side in ("source", "target"):
            tokens = wordpunct_tokenize(row[side].casefold())
            x.update(f"{side}:{t}" for t in tokens)
            x.update(f"{side}:{a} {b}" for a, b in bigrams(tokens))
            x[side + "_punct"] = sum(not any(c.isalnum() for c in t) for t in tokens)
        x["last=" + row["source"].split()[-1].casefold()] = 1
    return dict(x)


def learned(score, threshold, hybrid):
    def decide(s, predict):
        row = dict(vars(s))
        if hybrid:
            row.update(vars(predict()))
        return score([row])[0] >= threshold
    return decide
