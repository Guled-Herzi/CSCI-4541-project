from dataclasses import asdict, dataclass
import torch

MODEL = "Helsinki-NLP/opus-mt-en-es"
REVISION = "5bc4493d463cf000c1f0b50f8d56886a392ed4ab"
LIMIT = 128  # non-EOS target pieces


@dataclass(frozen=True)
class Prediction:
    token: int
    confidence: float
    entropy: float
    margin: float


def distribution(logits):
    p = logits.float().softmax(-1)
    values, indices = p.topk(2)
    entropy = -torch.special.xlogy(p, p).sum()
    return Prediction(int(indices[0]), float(values[0]), float(entropy), float(values[0]-values[1]))


class Translator:
    def __init__(self, device):
        from transformers import MarianMTModel, MarianTokenizer
        self.tok = MarianTokenizer.from_pretrained(MODEL, revision=REVISION)
        self.model = MarianMTModel.from_pretrained(MODEL, revision=REVISION)
        self.model.requires_grad_(False).eval().to(device)
        self.device = device
        self.eos = self.model.config.eos_token_id
        self.start = self.model.config.decoder_start_token_id
        self.cached_source = None

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False,
                               clean_up_tokenization_spaces=False) if ids else ""

    @torch.inference_mode()
    def predict(self, source, ids):
        if source != self.cached_source:
            x = self.tok(source, return_tensors="pt").to(self.device)
            if x.input_ids.size(1) > self.model.config.max_position_embeddings:
                raise ValueError("Source exceeds Marian's position limit")
            self.encoder = self.model.get_encoder()(**x)
            self.cached_source = source
        # Recompute decoder attention after READ, conditioning on exactly the committed IDs.
        prefix = torch.tensor([[self.start, *ids]], device=self.device)
        hidden = self.model.get_decoder()(input_ids=prefix, use_cache=False,
                                         encoder_hidden_states=self.encoder.last_hidden_state)
        logits = self.model.lm_head(hidden.last_hidden_state[:, -1]) + self.model.final_logits_bias
        logits[0, self.model.config.pad_token_id] = -torch.inf
        return distribution(logits[0])


def greedy(mt, source, limit=LIMIT):
    source = " ".join(source.split())
    ids = ()
    while source and len(ids) < limit:
        token = mt.predict(source, ids).token
        if token == mt.eos:
            break
        ids += (token,)
    return ids


@dataclass(frozen=True)
class State:
    source: str
    ids: tuple
    target: str
    read: int
    written: int
    finished: bool


def lazy_prediction(mt, state):
    result = []
    def predict():
        if not result:
            result.append(mt.predict(state.source, state.ids))
        return result[0]
    return predict, result


def stream(mt, source, policy, limit=LIMIT):
    words = source.split()
    ids, trace, delays = (), [], []
    i, target = 0, ""
    status = "empty" if not words else "truncated"
    while words and len(ids) < limit:
        s = State(" ".join(words[:i]), ids, target, i, len(ids), i == len(words))
        predict, cache = lazy_prediction(mt, s)

        # Forced transitions are recorded but excluded from classifier training.
        write = s.finished or (i > 0 and policy(s, predict))
        reason = "end" if s.finished else ("initial" if not i else None)
        if write and predict().token == mt.eos and not s.finished:
            write, reason = False, "early_eos"
        pred = cache[0] if cache else None
        trace.append(dict(**asdict(s), action="WRITE" if write else "READ", forced=reason,
                          **(asdict(pred) if pred is not None else {})))
        if not write:
            i += 1
        elif pred.token == mt.eos:
            status = "complete"
            break
        else:
            ids += (pred.token,)

            decoded = mt.decode(ids)
            count = len(decoded.split())
            if count > len(delays):
                delays.extend([i] * (count - len(delays)))
            elif count and decoded.strip() != target.strip():
                delays[-1] = i
            target = decoded
    if len(delays) != len(target.split()):
        raise ValueError("Non-monotone target word segmentation")
    return dict(output=target, tokens=ids, status=status, delays=delays, trace=trace)
