import hashlib, random, torch
from torch.nn import functional as F
MODEL_ID = "Qwen/Qwen3-0.6B-Base"
DATA_ID = "nyu-mll/multi_nli"
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CHOICES = (" A", " B", " C")
LABELS = ("entailment", "neutral", "contradiction")
PROMPT_START = (
    "Decide how the hypothesis relates to the premise. "
    "A = entailment, B = neutral, C = contradiction.\nPremise: "
)
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def hadamard(size, device):
    matrix = torch.ones(1, 1, device=device)
    while matrix.shape[0] < size:
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom), dim=0)
    return matrix / size**0.5


def simulate_weight(weight, bits, rotation=None):
    """Use exact Hadamard signs and a power-of-two inverse scale for stable reconstruction."""
    groups = weight.double().reshape(-1, 128)
    if rotation is not None:
        # Scaling a group and its quantization step by the same constant gives the same codes.
        # Signed entries avoid the floating-point approximation of 1/sqrt(128).
        signs = rotation.sign().double()
        groups = groups @ signs
    if bits is not None:
        bound = (1 << (bits - 1)) - 1
        scale = groups.abs().amax(dim=-1, keepdim=True) / bound
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        groups = (groups / scale).round().clamp(-bound, bound) * scale
    if rotation is not None:
        groups = (groups @ signs.T) / signs.shape[0]
    return groups.reshape_as(weight).to(weight.dtype)


def encode_example(tokenizer, premise, hypothesis, max_length=256):
    prompt = PROMPT_START + premise + "\nHypothesis: " + hypothesis + "\nAnswer:"
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    excess = len(ids) - max_length
    if excess <= 0:
        return ids, False
    end_of_premise = len(PROMPT_START) + len(premise)
    indices = [i for i, (start, end) in enumerate(encoded["offset_mapping"])
               if start >= len(PROMPT_START) and end <= end_of_premise]
    if len(indices) < excess:
        return None, False
    removed = set(indices[-excess:])
    return [token for i, token in enumerate(ids) if i not in removed], True


def choice_ids(tokenizer):
    prompt = PROMPT_START + "A door is open.\nHypothesis: The door is closed.\nAnswer:"
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    result = []
    for choice in CHOICES:
        combined = tokenizer.encode(prompt + choice, add_special_tokens=False)
        if combined[:-1] != prefix:
            raise ValueError(f"{choice!r} does not append exactly one token")
        result.append(combined[-1])
    if len(set(result)) != len(CHOICES):
        raise ValueError("Choice tokens must be distinct")
    return result


def prepare_data(dataset, tokenizer, train_size, dev_size, seed):
    train, dev = [], []
    mapping = [LABELS.index(name) for name in dataset.features["label"].names]
    for row in dataset.shuffle(seed=seed):
        if row["label"] < 0:
            continue
        premise = " ".join(row["premise"].split())
        key = hashlib.sha256(premise.encode()).hexdigest()
        is_dev = int(key[:8], 16) % 5 == 0
        target, size = (dev, dev_size) if is_dev else (train, train_size)
        if len(target) >= size:
            continue
        tokens, truncated = encode_example(tokenizer, row["premise"], row["hypothesis"])
        if tokens is None:
            continue
        target.append((tokens, mapping[row["label"]], str(row["pairID"]), key, truncated))
        if len(train) == train_size and len(dev) == dev_size:
            return train, dev
    raise ValueError("Training partition did not supply both requested samples")


def next_token_logits(model, examples, pad_id, device):
    length = max(len(row[0]) for row in examples)
    tokens = torch.full((len(examples), length), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for i, (ids, *_) in enumerate(examples):
        tokens[i, -len(ids):] = torch.tensor(ids, device=device)
        mask[i, -len(ids):] = 1
    positions = (mask.cumsum(-1) - 1).clamp(min=0)
    return model(input_ids=tokens, attention_mask=mask, position_ids=positions,
                 use_cache=False, logits_to_keep=1).logits[:, -1].float()


def fit(model, train, choices, pad_id, batch_size, device):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    adapter = get_peft_model(model, config)
    adapter.train()
    optimizer = torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad),
                                  lr=2e-4, weight_decay=0.0)
    for start in range(0, len(train), batch_size):
        batch = train[start:start + batch_size]
        logits = next_token_logits(adapter, batch, pad_id, device)
        answers = torch.tensor([choices[row[1]] for row in batch], device=device)
        loss = F.cross_entropy(logits, answers)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return adapter.eval()


def projection_modules(model):
    return {name: layer for name, layer in model.named_modules()
            if name.rsplit(".", 1)[-1] in PROJECTIONS and isinstance(layer, torch.nn.Linear)}
