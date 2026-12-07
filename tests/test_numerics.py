"""Numerical and export regression tests."""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from opqspec.artifacts import (
    TensorStore,
    group_indices,
    read_json,
    sha256_file,
    verify_export,
    write_json,
)
from opqspec.alignment import (
    NativeScaleFunction,
    build_student,
    export_model,
    kd_loss,
    native_parity,
)
from opqspec.data import load_calibration, prepare_data
from opqspec.quantize import fixed_tokenizer_adapter
from opqspec.scoring import hybrid_score


def make_export(root):
    root.mkdir()
    config = {
        "model_type": "llama",
        "vocab_size": 32,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "tie_word_embeddings": False,
    }
    write_json(root / "config.json", config)
    (root / "tokenizer.json").write_text('{"example":"test"}')
    prefix = "model.layers.0.self_attn.q_proj."
    tensors = {
        prefix + "q_weight": torch.arange(192, dtype=torch.int32).view(6, 32),
        prefix + "q_groups": torch.tensor([2, 0, 4, 2], dtype=torch.int16),
        prefix + "q_invperm": torch.arange(63, -1, -1, dtype=torch.int32),
        prefix + "q_scale": torch.zeros(2, 4, dtype=torch.int32),
        prefix + "q_scale_max": torch.tensor([1.0, 2.0], dtype=torch.float16),
        "model.embed_tokens.weight": torch.zeros(32, 64, dtype=torch.float16),
        "model.norm.weight": torch.ones(64, dtype=torch.float16),
    }
    save_file(tensors, str(root / "output.safetensors"), metadata={"format": "pt"})
    save_file({"hidden_states": torch.zeros(2, 3)}, str(root / "hidden_states.safetensors"))
    return tensors


class FakeLayer:

    def __init__(self, weight, groups, bias=None):
        self.weight = weight
        self.input_groups = groups
        self.bias = bias

    def set_scales(self, log_scale):
        self.gain = log_scale.detach().exp()

    def reconstruct(self):
        return self.weight * self.gain[self.input_groups, None]


class NumericalTests(unittest.TestCase):

    def test_native_parity_uses_actual_cpu_embedding_device(self):
        logits = torch.randn(1, 3, 32).half()

        class FakeConfig:

            def __init__(self, directory):
                self.vocab_size = 32

            def prepare(self):
                pass

        class FakeModel:

            def __init__(self, cfg):
                self.modules = [
                    SimpleNamespace(embedding=SimpleNamespace(weight=torch.empty(32, 8)))
                ]

            def load(self):
                pass

            def forward(self, ids, last_id_only):
                if ids.device != self.modules[0].embedding.weight.device:
                    raise AssertionError("Token IDs must follow the embedding placement")
                return logits

            def unload(self):
                pass

        fake = types.ModuleType("exllamav2")
        (fake.ExLlamaV2Config, fake.ExLlamaV2) = (FakeConfig, FakeModel)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(
                {"input_ids": torch.tensor([[1, 2, 3]]), "logits": logits},
                str(root / "probe.safetensors"),
            )
            with patch.dict(sys.modules, {"exllamav2": fake}), patch(
                "opqspec.alignment.require_cuda", return_value=torch.device("cuda:0")
            ):
                report = native_parity(root, root / "probe.safetensors", root / "parity.json")
            self.assertTrue(report["valid"])
            self.assertEqual(report["top1_agreement"], 1.0)

    def test_transformers_bridge_meta_loading_and_checkpointed_backward(self):
        from transformers import AutoModelForCausalLM, LlamaConfig

        torch.manual_seed(3)
        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            max_position_embeddings=32,
        )
        cfg._attn_implementation = "sdpa"
        original = AutoModelForCausalLM.from_config(
            cfg, torch_dtype=torch.float16, attn_implementation="sdpa"
        ).eval()
        (known_weights, tensors) = ({}, {})
        for name, module in original.named_modules():
            if isinstance(module, torch.nn.Linear):
                (n_in, n_out) = (module.in_features, module.out_features)
                groups = n_in // 32
                known_weights[name] = module.weight.detach().T.clone()
                tensors.update(
                    {
                        name + ".q_weight": torch.zeros(n_in // 8, n_out, dtype=torch.int32),
                        name
                        + ".q_groups": torch.tensor(
                            [[4, i * 4] for i in range(groups)], dtype=torch.int16
                        ).flatten(),
                        name + ".q_invperm": torch.arange(n_in, dtype=torch.int32),
                        name + ".q_scale": torch.zeros(groups, n_out // 8, dtype=torch.int32),
                        name + ".q_scale_max": torch.ones(groups, dtype=torch.float16),
                    }
                )
        for name, p in original.named_parameters():
            if name.rsplit(".", 1)[0] not in known_weights:
                tensors[name] = p.detach().clone()

        class FakeConfig:

            def __init__(self, directory):
                (self.logit_scale, self.norm_head) = (1, False)

            def prepare(self, no_tensors=False):
                pass

        class FakeNative:

            def __init__(self, owner, name, n_in, n_out, has_bias):
                self.name = name

            def set_device_idx(self, index):
                pass

            def load(self, tensors, device_context=False):
                self.groups = group_indices(
                    tensors["q_groups"], tensors["q_invperm"], tensors["q_weight"].shape[0]
                )
                self.q_tensors = tensors
                self.q_tensors["q_scale_max"].div_(256)

            def get_weight_tensor_dq(self):
                gain = (self.q_tensors["q_scale_max"] * 256)[self.groups]
                return known_weights[self.name] * gain[:, None]

        fake = types.ModuleType("exllamav2")
        fake.ExLlamaV2Config = FakeConfig
        linear = types.ModuleType("exllamav2.linear")
        linear.ExLlamaV2Linear = FakeNative
        with tempfile.TemporaryDirectory() as directory:
            cfg.to_json_file(str(Path(directory) / "config.json"))
            save_file(tensors, str(Path(directory) / "output.safetensors"))
            with patch.dict(sys.modules, {"exllamav2": fake, "exllamav2.linear": linear}):
                student, scaled, _ = build_student(directory, torch.device("cpu"))
            ids = torch.tensor([[1, 3, 7, 2]])
            with torch.no_grad():
                expected = original(ids).logits
                actual = student.eval()(ids).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(
                all(
                    (
                        p.requires_grad == name.endswith(".log_scale")
                        for (name, p) in student.named_parameters()
                    )
                )
            )
            student.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            student.train()
            student(ids, use_cache=False).logits.float().square().mean().backward()
            self.assertTrue(
                all((torch.isfinite(layer.log_scale.grad).all() for layer in scaled.values()))
            )

    def test_opqspec_score_preserves_identity_and_penalizes_error(self):
        q = read_json(Path(__file__).resolve().parents[1] / "configs/v1.json")["quantization"]
        ref = torch.tensor([[0.1, -0.2, 1.0, 4.0], [0.5, 1.0, -2.0, 0.1]])
        self.assertAlmostEqual(hybrid_score(ref, ref, q).item(), 1.0, places=6)
        self.assertLess(hybrid_score(ref, -ref, q).item(), 0.8)

    def test_mixed_bits_and_nontrivial_activation_order(self):
        inv = torch.randperm(64, generator=torch.Generator().manual_seed(7))
        actual = group_indices(torch.tensor([2, 0, 4, 2]), inv, 6)
        expected = torch.cat((torch.zeros(32), torch.ones(32))).long()[inv]
        torch.testing.assert_close(actual, expected)

    def test_invalid_group_maps_fail(self):
        for groups, inv, rows in (
            ([2, 1, 4, 2], torch.arange(64), 6),
            ([2, 0, 4, 2], torch.zeros(64), 6),
            ([2, 0, 4, 2], torch.arange(96), 6),
        ):
            with self.assertRaises(ValueError):
                group_indices(torch.tensor(groups), inv, rows)

    def test_scale_and_input_gradients_match_dense_reference(self):
        torch.manual_seed(19)
        groups = torch.tensor([1, 0, 2, 1, 2, 0])
        (weight, bias) = (torch.randn(6, 5), torch.randn(5))
        x = torch.randn(2, 3, 6, requires_grad=True)
        scales = torch.tensor([0.1, -0.2, 0.05], requires_grad=True)
        layer = FakeLayer(weight, groups, bias)
        out = NativeScaleFunction.apply(x, scales, layer)
        out.square().mean().backward()
        (actual_x, actual_scale) = (x.grad.clone(), scales.grad.clone())
        xr = x.detach().clone().requires_grad_()
        sr = scales.detach().clone().requires_grad_()
        reference = xr @ (weight * sr.exp()[groups, None]) + bias
        reference.square().mean().backward()
        torch.testing.assert_close(out, reference)
        torch.testing.assert_close(actual_x, xr.grad, atol=2e-06, rtol=2e-06)
        torch.testing.assert_close(actual_scale, sr.grad, atol=2e-06, rtol=2e-06)
        self.assertFalse(weight.requires_grad)

    def test_scale_gradient_when_input_frozen(self):
        layer = FakeLayer(torch.ones(4, 2), torch.tensor([0, 1, 0, 1]))
        log_scale = torch.zeros(2, requires_grad=True)
        NativeScaleFunction.apply(torch.ones(3, 4), log_scale, layer).sum().backward()
        torch.testing.assert_close(log_scale.grad, torch.tensor([12.0, 12.0]))

    def test_sparse_teacher_cross_entropy(self):
        logits = torch.tensor([[3.0, 1.0, -1.0], [0.0, 2.0, 1.0]], requires_grad=True)
        values = torch.tensor([[-0.1, -2.0], [-0.8, -1.0]])
        indices = torch.tensor([[0, 1], [1, 2]])
        ce = -(values.softmax(-1) * logits.log_softmax(-1).gather(-1, indices)).sum(-1)
        torch.testing.assert_close(kd_loss(logits, values, indices), ce.mean())
        loss = kd_loss(logits, values, indices)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


class ArtifactTests(unittest.TestCase):

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.tensors = make_export(self.source)

    def tearDown(self):
        self.temporary.cleanup()

    def test_workspace_tensors_are_excluded_and_budget_is_measured(self):
        store = TensorStore(self.source)
        self.assertEqual([f.name for f in store.files], ["output.safetensors"])
        self.assertEqual(store.quantization_stats()["weight_bpw"], 3.0)

    def test_export_changes_only_allowed_existing_tensors(self):
        before = sha256_file(self.source / "output.safetensors")
        name = "model.layers.0.self_attn.q_proj"
        scales = {name: SimpleNamespace(stored_scale=lambda: torch.tensor([1.1, 1.9]).half())}
        destination = self.root / "export"
        report = export_model(TensorStore(self.source), destination, scales)
        self.assertTrue(report["valid"])
        self.assertEqual(report["changed_tensors"], [name + ".q_scale_max"])
        self.assertFalse((destination / "hidden_states.safetensors").exists())
        self.assertEqual(before, sha256_file(self.source / "output.safetensors"))
        tensors = load_file(str(destination / "output.safetensors"))
        tensors[name + ".q_weight"][0, 0] += 1
        save_file(tensors, str(destination / "output.safetensors"))
        with self.assertRaisesRegex(ValueError, "frozen"):
            verify_export(self.source, destination)

    def test_export_rejects_norm_changes(self):
        output = self.root / "export"
        export_model(TensorStore(self.source), output, {})
        tensors = load_file(str(output / "output.safetensors"))
        tensors["model.norm.weight"].fill_(1.1)
        save_file(tensors, str(output / "output.safetensors"))
        with self.assertRaisesRegex(ValueError, "frozen"):
            verify_export(self.source, output)

    def test_invalid_fp16_scale_is_rejected(self):
        output = self.root / "export"
        name = "model.layers.0.self_attn.q_proj"
        with self.assertRaisesRegex(ValueError, "Invalid calibrated"):
            export_model(
                TensorStore(self.source),
                output,
                {
                    name: SimpleNamespace(
                        stored_scale=lambda: torch.tensor([float("nan"), 1.0]).half()
                    )
                },
            )

    def test_preparation_is_deterministic_disjoint_and_fingerprinted(self):
        supplied = self.root / "ids.safetensors"
        pool = torch.arange(32).view(8, 4)
        save_file({"input_ids": torch.cat((pool, pool))}, str(supplied))
        config = {
            "fp16_draft": str(self.source),
            "calibration": {
                "input_ids": str(supplied),
                "text_source": None,
                "rows": 6,
                "length": 4,
                "val_rows": 2,
                "seed": 1234,
            },
        }
        (first, second) = (self.root / "first.safetensors", self.root / "second.safetensors")
        with patch("opqspec.data.tokenizer_fingerprint", return_value="tokenizer"):
            prepare_data(config, first)
            prepare_data(config, second)
        (ids, meta) = load_calibration(first)
        torch.testing.assert_close(ids, load_file(str(second))["input_ids"])
        train = {tuple(ids[r].tolist()) for r in meta["train_rows"]}
        val = {tuple(ids[r].tolist()) for r in meta["val_rows"]}
        self.assertFalse(train & val)
        save_file({"input_ids": ids + 1}, str(first))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            load_calibration(first)

    def test_quantizers_receive_identical_rows_without_validation_or_noise(self):
        ids = torch.arange(24).reshape(6, 4)
        adapter = fixed_tokenizer_adapter(ids, {"train_rows": [0, 2, 4, 5], "val_rows": [1, 3]}, 2)
        job = {"out_dir": str(self.root), "measurement_length": 4, "length": 4}
        calls = []
        adapter.tokenize(job, lambda: calls.append(True), None, measure=True, noise_rows=[999, 999])
        torch.testing.assert_close(
            load_file(str(self.root / "cal_data.safetensors"))["input_ids"], ids[[0, 2]]
        )
        adapter.tokenize(
            job, lambda: calls.append(True), None, measure=False, noise_rows=[999, 999]
        )
        torch.testing.assert_close(
            load_file(str(self.root / "cal_data.safetensors"))["input_ids"], ids[[0, 2, 4, 5]]
        )
        self.assertEqual(len(calls), 2)
