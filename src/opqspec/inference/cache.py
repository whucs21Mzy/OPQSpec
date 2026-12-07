"""Target KV states and greedy predictions for ordered verification."""

import torch
from transformers.cache_utils import DynamicCache


class KVCacheModel:

    def __init__(self, model, vocab_size):
        self._model = model
        self._past_key_values = None
        self._predictions = None
        self.vocab_size = vocab_size

    def _forward_with_kvcache(self, input_ids):
        input_ids = input_ids.to(self._model.device)
        if self._past_key_values is not None:
            cached_len = self._past_key_values.get_seq_length()
            input_ids = input_ids[:, cached_len:]
        if input_ids.shape[1] == 0:
            return self._predictions
        outputs = self._model(input_ids, past_key_values=self._past_key_values, use_cache=True)
        cache = outputs.past_key_values
        self._past_key_values = (
            cache if isinstance(cache, DynamicCache) else DynamicCache.from_legacy_cache(cache)
        )
        predictions = outputs.logits[:, :, : self.vocab_size].argmax(-1)
        self._predictions = (
            predictions
            if self._predictions is None
            else torch.cat([self._predictions, predictions], dim=1)
        )
        return self._predictions

    @torch.no_grad()
    def matrix_verify(self, full_input_ids, n_to_verify):
        prefix_len = full_input_ids.shape[1] - n_to_verify
        self.rollback(prefix_len)
        return self._forward_with_kvcache(full_input_ids)

    @torch.no_grad()
    def rollback(self, end_pos):
        """Crop cached states and predictions to end_pos."""
        if self._past_key_values is not None:
            if self._past_key_values.get_seq_length() > end_pos:
                if hasattr(self._past_key_values, "crop"):
                    self._past_key_values.crop(end_pos)
                else:
                    for i in range(len(self._past_key_values.key_cache)):
                        self._past_key_values.key_cache[i] = self._past_key_values.key_cache[i][
                            :, :, :end_pos, :
                        ]
                        self._past_key_values.value_cache[i] = self._past_key_values.value_cache[i][
                            :, :, :end_pos, :
                        ]
        if self._predictions is not None:
            self._predictions = self._predictions[:, :end_pos]
