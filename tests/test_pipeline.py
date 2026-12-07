import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from opqspec.inference import cache, pipeline
from opqspec.inference.pipeline import Pipeline
from pipeline_fixtures import (
    Accelerator,
    Collectives,
    DraftCache,
    TokenCache,
    TorchFacade,
    ToyDraft,
    ToyTarget,
    continuation,
    oracle,
)


def run_case(gamma, pv, pattern):
    prompt = [0, 2]
    snapshots, errors, outputs = [], [], [None, None]
    collective = Collectives()

    def observe_prefix():
        frame = sys._getframe(1)
        if frame.f_code.co_name != "generate":
            raise AssertionError("Unexpected observation point")
        tokens = frame.f_locals["prefix"][0].tolist()
        if tokens != continuation(prompt, len(tokens) - len(prompt)):
            raise AssertionError("An unverified token entered the committed prefix")
        snapshots.append(tokens)

    def draft_next(prefix):
        position, correct = len(prefix) - len(prompt), oracle(prefix)
        rejected = {
            "all_accept": False,
            "all_reject": True,
            "after_pre": position % (gamma + 3) == min(max(pv, 1), gamma - 1),
            "late_post": position % (2 * gamma + 3) == gamma - 1,
            "alternating": position % 2 == 1,
        }[pattern]
        return (correct + rejected) % 3

    args = SimpleNamespace(max_tokens=25, gamma=gamma, pre_verify_steps=pv)
    engines = [Pipeline(args, Accelerator(rank, collective)) for rank in range(2)]
    engines[0].draft_model = ToyDraft(draft_next)
    engines[0].draft_cache = DraftCache()
    target = ToyTarget()
    engines[1].target_model = target
    engines[1].target_in_dev = torch.device("cpu")
    engines[1].vocab_size = 3

    def worker(rank):
        try:
            outputs[rank] = engines[rank].generate(torch.tensor([prompt]))
        except BaseException as error:
            errors.append(error)
            collective.barrier.abort()

    threads = [threading.Thread(target=worker, args=(rank,), daemon=True) for rank in (0, 1)]
    with patch.object(pipeline, "torch", TorchFacade(observe_prefix)), patch.object(
        cache, "DynamicCache", TokenCache
    ):
        try:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10)
            if any(t.is_alive() for t in threads):
                raise TimeoutError("Pipeline workers did not finish")
            if errors:
                raise next(
                    (e for e in errors if not isinstance(e, threading.BrokenBarrierError)),
                    errors[0],
                )
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
            actual = outputs[0][0].tolist()
            if actual != continuation(prompt, len(actual) - len(prompt)):
                raise AssertionError("Output differs from target autoregression")
            return snapshots, sum(len(c.crops) for c in target.caches)
        finally:
            collective.barrier.abort()
            for thread in threads:
                thread.join(timeout=1)


class PipelineTests(unittest.TestCase):
    def test_ar_uses_incremental_target_cache(self):
        from opqspec.inference.benchmark import autoregressive

        target = ToyTarget()
        runner = SimpleNamespace(
            target_model=target, target_in_dev=torch.device("cpu"), vocab_size=3
        )
        actual = autoregressive(runner, torch.tensor([[0, 2]]), 17)
        self.assertEqual(actual[0].tolist(), continuation([0, 2], 17))
        self.assertEqual(len(target.caches), 1)
        self.assertEqual(target.caches[0].get_seq_length(), 18)

    def test_committed_tokens_match_ar_across_windows_and_rejections(self):
        cases = 0
        for gamma in (2, 3, 6):
            for pv in sorted({0, 1, 2, gamma - 1, gamma, gamma + 2}):
                for pattern in (
                    "all_accept",
                    "all_reject",
                    "after_pre",
                    "late_post",
                    "alternating",
                ):
                    with self.subTest(gamma=gamma, pv=pv, pattern=pattern):
                        snapshots, crops = run_case(gamma, pv, pattern)
                        self.assertTrue(snapshots)
                        if pattern == "all_reject":
                            self.assertGreater(crops, 0)
                        cases += 1
        self.assertEqual(cases, 75)

    def test_target_cache_crop_matches_fresh_forward(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(7)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=2,
            )
        ).eval()
        target = cache.KVCacheModel(model, 16)
        first = torch.tensor([[1, 3, 4, 6, 5, 2]])
        second = torch.tensor([[1, 3, 4, 6, 7, 1]])
        with torch.no_grad():
            torch.testing.assert_close(
                target.matrix_verify(first, 3), model(first).logits.argmax(-1)
            )
            target.rollback(4)
            self.assertEqual(target._past_key_values.get_seq_length(), 4)
            torch.testing.assert_close(
                target.matrix_verify(second, 2), model(second).logits.argmax(-1)
            )
        self.assertEqual(target._predictions.shape, second.shape)
        self.assertEqual(target._predictions.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()
