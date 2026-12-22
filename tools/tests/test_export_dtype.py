import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.export import Float32Reads, load_dtype


class LoadDtypeTests(unittest.TestCase):
    def dtype(self, *files):
        with tempfile.TemporaryDirectory() as tmp:
            for i, tensors in enumerate(files):
                save_file(tensors, Path(tmp) / f"model-{i}.safetensors")
            return load_dtype(Path(tmp))

    def test_bf16_only_when_no_weight_would_be_rounded(self):
        bf16, fp32 = torch.ones(2, dtype=torch.bfloat16), torch.ones(2)
        self.assertEqual(self.dtype({"w": bf16, "batches": torch.tensor(3)}), torch.bfloat16)
        self.assertEqual(self.dtype({"w": bf16}, {"w2": fp32}), torch.float32)
        self.assertEqual(self.dtype({"w": bf16, "w2": bf16.to(torch.float16)}), torch.float32)
        self.assertEqual(self.dtype(), torch.float32)

    def test_reads_are_exact_fp32(self):
        weight = torch.randn(100, dtype=torch.bfloat16)
        read = Float32Reads(w=weight)["w"]
        self.assertEqual(read.dtype, torch.float32)
        self.assertTrue(torch.equal(read.to(torch.bfloat16), weight))
