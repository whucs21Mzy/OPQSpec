"""CPU models and collectives for pipeline state tests."""

import threading
from types import SimpleNamespace
import torch


def oracle(prefix, vocabulary=3):
    return (
        len(prefix) + sum(((position + 1) * (token + 1) for (position, token) in enumerate(prefix)))
    ) % vocabulary


def continuation(prompt, count, model=oracle):
    sequence = list(prompt)
    for _ in range(count):
        sequence.append(model(tuple(sequence)))
    return sequence


class TokenCache:
    """Stores toy causal states as token IDs; crop mirrors DynamicCache.crop."""

    def __init__(self):
        self.tokens = []
        self.crops = []

    def get_seq_length(self):
        return len(self.tokens)

    def crop(self, length):
        if length < 0 or length > len(self.tokens):
            raise AssertionError("Invalid target cache crop")
        self.crops.append({"before": len(self.tokens), "after": length})
        self.tokens = self.tokens[:length]


class DraftCache:

    def __init__(self):
        self.current_seq_len = 0
        self.tokens = []


def next_logits(prefixes, model, vocabulary=3):
    logits = torch.full((1, len(prefixes), vocabulary), -20.0)
    for index, prefix in enumerate(prefixes):
        logits[0, index, model(tuple(prefix))] = 20.0
    return logits


class ToyDraft:

    def __init__(self, model):
        self.function = model
        self.modules = [SimpleNamespace(embedding=SimpleNamespace(weight=torch.empty(0)))]
        self.forward_calls = 0

    def forward(self, token_ids, cache, preprocess_only=False, last_id_only=False):
        position = cache.current_seq_len
        if position > len(cache.tokens):
            raise AssertionError("Draft cache advanced without computing states")
        context = cache.tokens[:position]
        prefixes = []
        for token in token_ids[0].tolist():
            context.append(token)
            prefixes.append(list(context))
        cache.tokens = list(context)
        cache.current_seq_len = len(context)
        self.forward_calls += 1
        if preprocess_only:
            return None
        logits = next_logits(prefixes, self.function)
        return logits[:, -1:, :] if last_id_only else logits


class ToyTarget:
    device = torch.device("cpu")

    def __init__(self, model=oracle):
        self.function = model
        self.caches = []

    def __call__(self, token_ids, use_cache=True, past_key_values=None):
        cache = TokenCache() if past_key_values is None else past_key_values
        if cache not in self.caches:
            self.caches.append(cache)
        context = list(cache.tokens)
        prefixes = []
        for token in token_ids[0].tolist():
            context.append(token)
            prefixes.append(list(context))
        cache.tokens = context
        return SimpleNamespace(logits=next_logits(prefixes, self.function), past_key_values=cache)


class Collectives:

    def __init__(self):
        self.barrier = threading.Barrier(2, timeout=5)
        self.slots = [None, None]
        self.gathers = 0

    def gather(self, rank, tensor):
        self.slots[rank] = tensor.clone()
        self.barrier.wait()
        output = torch.cat(self.slots, dim=0)
        if rank == 0:
            self.gathers += 1
        self.barrier.wait()
        return output


class Accelerator:

    def __init__(self, rank, collective):
        self.process_index = rank
        self.device = torch.device("cpu")
        self.is_main_process = rank == 0
        self.collective = collective

    def wait_for_everyone(self):
        self.collective.barrier.wait()

    def gather(self, tensor):
        return self.collective.gather(self.process_index, tensor)


class TorchFacade:

    def __init__(self, synchronize):
        self.cuda = SimpleNamespace(synchronize=synchronize)

    def __getattr__(self, name):
        return getattr(torch, name)
