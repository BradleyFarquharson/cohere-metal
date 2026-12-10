import unittest

from tools.export import should_export_alignment


class ExportAlignmentPolicyTests(unittest.TestCase):
    def test_nano_exports_alignment_unless_skipped(self):
        self.assertTrue(should_export_alignment("nano", "fp16", "fp16"))
        self.assertTrue(should_export_alignment("nano", "q8", "q4"))
        self.assertFalse(should_export_alignment("nano", "fp16", "fp16", skip_alignment=True))

    def test_full_2b_omits_alignment_only_for_unquantized_fp16_default(self):
        self.assertFalse(should_export_alignment("full", "fp16", "fp16"))
        self.assertTrue(should_export_alignment("full", "fp16", "fp16", include_alignment=True))
        self.assertTrue(should_export_alignment("full", "q8", "fp16"))
        self.assertTrue(should_export_alignment("full", "q8", "q4"))
        self.assertTrue(should_export_alignment("full", "fp16", "q4"))
        self.assertTrue(should_export_alignment("full", "fp16", "mixed"))
        self.assertFalse(should_export_alignment("full", "q8", "fp16", skip_alignment=True))
