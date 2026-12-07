import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from opqspec.artifacts import tensor_digest
from opqspec.quantize import quantize
from test_numerics import make_export


class ConverterTests(unittest.TestCase):
    def test_both_scores_use_the_same_tokens_budget_and_allocator(self):
        settings = json.loads((Path(__file__).resolve().parents[1] / "configs/v1.json").read_text())
        for method in ("exl2", "opqspec"):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                settings["run_dir"] = tmp
                settings["quantization"]["method"] = method
                settings["quantization"]["measurement_rows"] = 1
                ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
                save_file({"input_ids": ids}, str(root / "calibration.safetensors"))
                (root / "calibration.json").write_text(
                    json.dumps(
                        {
                            "input_ids_sha256": tensor_digest(ids),
                            "train_rows": [0, 1],
                            "val_rows": [2],
                        }
                    )
                )
                conversion = types.ModuleType("exllamav2.conversion")
                measure = types.ModuleType("exllamav2.conversion.measure")
                optimize = types.ModuleType("exllamav2.conversion.optimize")
                allocator = types.ModuleType("opqspec.allocator")

                def original(*args):
                    return 0.5

                measure.test_error = original
                allocator.optimize = lambda *args: None
                conversion.measure, conversion.optimize = measure, optimize

                def convert(module, run_name):
                    self.assertEqual(module, "exllamav2.conversion.convert_exl2")
                    self.assertIs(optimize.optimize, allocator.optimize)
                    self.assertEqual(measure.test_error is original, method == "exl2")
                    self.assertEqual(sys.argv[sys.argv.index("-b") + 1], "3.0")
                    self.assertEqual(sys.argv[sys.argv.index("-hb") + 1], "6")
                    work = root / "quantization"
                    work.mkdir()
                    job = {"out_dir": str(work), "measurement_length": 4, "length": 4}
                    adapter = sys.modules["exllamav2.conversion.tokenize"]
                    adapter.tokenize(job, lambda: None, None, measure=True)
                    torch.testing.assert_close(load_file(job["cal_filename"])["input_ids"], ids[:1])
                    adapter.tokenize(job, lambda: None, None)
                    torch.testing.assert_close(load_file(job["cal_filename"])["input_ids"], ids[:2])
                    make_export(root / "model")

                modules = {"exllamav2.conversion": conversion, "opqspec.allocator": allocator}
                with patch.dict(sys.modules, modules), patch(
                    "torch.cuda.is_available", return_value=True
                ), patch("opqspec.quantize.runpy.run_module", side_effect=convert), patch.object(
                    sys, "argv", []
                ):
                    quantize(settings)
                report = json.loads((root / "quantization.json").read_text())
                self.assertEqual(report["storage"]["weight_bpw"], 3.0)
                self.assertEqual(report["train_rows"], [0, 1])


if __name__ == "__main__":
    unittest.main()
