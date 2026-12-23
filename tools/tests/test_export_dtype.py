import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.export import Float32Reads, load_dtype


class LoadDtypeTests(unittest.TestCase):
    def dtype(self, files, shards=()):
        with tempfile.TemporaryDirectory() as tmp:
            for name, tensors in files.items():
                (Path(tmp) / name).parent.mkdir(exist_ok=True)
                save_file(tensors, Path(tmp) / name)
            if shards:
                index = {"weight_map": {f"w{i}": name for i, name in enumerate(shards)}}
                (Path(tmp) / "model.safetensors.index.json").write_text(json.dumps(index))
            return load_dtype(Path(tmp))

    def test_bf16_only_when_no_weight_would_be_rounded(self):
        bf16 = torch.ones(2, dtype=torch.bfloat16)
        self.assertEqual(self.dtype({"model.safetensors": {"w": bf16, "batches": torch.tensor(3)}}), torch.bfloat16)
        self.assertEqual(self.dtype({"model.safetensors": {"w": bf16, "w2": bf16.to(torch.float16)}}), torch.float32)
        self.assertEqual(self.dtype({}), torch.float32)

    def test_only_the_files_of_the_model_count(self):
        bf16, fp32 = {"w": torch.ones(2, dtype=torch.bfloat16)}, {"w": torch.ones(2)}
        self.assertEqual(self.dtype({"model.safetensors": bf16, "fp8_scales.safetensors": fp32}), torch.bfloat16)
        shards = {"model-1.safetensors": bf16, "more/model-2.safetensors": bf16}
        self.assertEqual(self.dtype({**shards, "fp8_scales.safetensors": fp32}, shards), torch.bfloat16)
        self.assertEqual(self.dtype({**shards, "more/model-2.safetensors": fp32}, shards), torch.float32)
        self.assertEqual(self.dtype({"model-1.safetensors": bf16}, shards), torch.float32)

    def test_reads_are_exact_fp32(self):
        weight = torch.randn(100, dtype=torch.bfloat16)
        read = Float32Reads(w=weight)["w"]
        self.assertEqual(read.dtype, torch.float32)
        self.assertTrue(torch.equal(read.to(torch.bfloat16), weight))
