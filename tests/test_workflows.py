import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from opqspec.config import load_config, stages, validate
from opqspec.metrics import accepted_prefix, summarize, window_from_counts


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_versions_use_distinct_preparation_stages(self):
        v1 = load_config(ROOT / "configs/v1.json")
        v2 = load_config(ROOT / "configs/v2.json")
        self.assertEqual(stages(v1), ["prepare", "quantize"])
        self.assertEqual(stages(v2), ["prepare", "teacher", "align", "verify"])
        self.assertEqual(v2["source_quantized"], str(Path(v1["run_dir"]) / "model"))

    def test_v1_rejects_alignment_before_creating_output(self):
        config = load_config(ROOT / "configs/v1.json")
        with tempfile.TemporaryDirectory() as tmp:
            config["run_dir"] = str(Path(tmp) / "output")
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config))
            process = subprocess.run(
                [sys.executable, "-m", "opqspec", "run", "--config", str(path), "--stage", "align"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(process.returncode, 0)
            self.assertFalse(Path(config["run_dir"]).exists())

    def test_prepare_command_runs_with_local_tokenizer_and_resumes(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        import torch
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(
                    WordLevel({str(i): i for i in range(32)}, unk_token="0")
                ),
                unk_token="0",
            )
            tokenizer.save_pretrained(model)
            (model / "config.json").write_text(
                json.dumps({"model_type": "llama", "vocab_size": 32})
            )
            ids = root / "ids.safetensors"
            save_file({"input_ids": torch.arange(32).view(8, 4)}, str(ids))
            config = load_config(ROOT / "configs/v1.json")
            config.update(fp16_draft=str(model), run_dir=str(root / "run"))
            config["quantization"]["measurement_rows"] = 2
            config["calibration"].update(
                text_source=None, input_ids=str(ids), rows=8, val_rows=2, length=4
            )
            path = root / "config.json"
            path.write_text(json.dumps(config))
            cmd = [
                sys.executable,
                "-m",
                "opqspec",
                "run",
                "--config",
                str(path),
                "--stage",
                "prepare",
            ]
            for _ in range(2):
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("prepare: complete", result.stdout)
            (root / "run/calibration.json").write_text("{}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)

    def test_config_prevents_output_over_model_and_invalid_scores(self):
        config = load_config(ROOT / "configs/v1.json")
        invalid = copy.deepcopy(config)
        invalid["run_dir"] = invalid["fp16_draft"]
        with self.assertRaises(ValueError):
            validate(invalid)
        for weights in ([1, -1, 1], [0.6, 0.1, 0.2], [float("nan"), 0, 0]):
            invalid = copy.deepcopy(config)
            invalid["quantization"]["opq_weights"] = weights
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_window_rounds_down_and_clamps(self):
        self.assertEqual(window_from_counts([4] * 58 + [5] * 42, 19)["PV"], 4)
        self.assertEqual(window_from_counts([0, 0], 6)["PV"], 1)
        self.assertEqual(window_from_counts([6, 6], 6)["PV"], 5)
        with self.assertRaises(ValueError):
            window_from_counts([7], 6)

    def test_full_acceptance_uses_the_next_target_prediction(self):
        self.assertEqual(accepted_prefix([2, 4, 6], [2, 4, 6, 9]), (3, [2, 4, 6, 9]))
        self.assertEqual(accepted_prefix([2, 4, 6], [2, 5, 1, 9]), (1, [2, 5]))

    def test_throughput_and_mat_pool_counts(self):
        result = summarize(
            [
                {
                    "seconds": 1,
                    "output_tokens": 10,
                    "accepted_tokens": 6,
                    "cycles": 2,
                    "target_calls": 3,
                },
                {
                    "seconds": 9,
                    "output_tokens": 10,
                    "accepted_tokens": 4,
                    "cycles": 3,
                    "target_calls": 4,
                },
            ]
        )
        self.assertEqual(result["tokens_per_second"], 2)
        self.assertEqual(result["MAT"], 2)
        self.assertEqual(result["target_calls"], 7)

    def test_target_layer_map_covers_only_target_gpus(self):
        from opqspec.inference.benchmark import layer_map

        mapping = layer_map(40, [20, 20])
        self.assertEqual(mapping["model.layers.19"], 1)
        self.assertEqual(mapping["model.layers.20"], 2)
        self.assertEqual(set(mapping.values()), {1, 2})
        with self.assertRaises(ValueError):
            layer_map(40, [20, 19])


if __name__ == "__main__":
    unittest.main()
