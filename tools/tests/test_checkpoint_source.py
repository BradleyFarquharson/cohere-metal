import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.export import checkpoint_snapshot


class CheckpointSourceTests(unittest.TestCase):
    def test_hub_id_and_local_snapshot_identify_the_same_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            commit = "a" * 40
            snapshot = Path(tmp).resolve() / "models--org--checkpoint" / "snapshots" / commit
            snapshot.mkdir(parents=True)
            alias = Path(tmp) / "local-model"
            alias.symlink_to(snapshot, target_is_directory=True)
            with patch("tools.export.snapshot_download", return_value=str(snapshot)) as download:
                expected = (snapshot, "org/checkpoint", commit)
                self.assertEqual(checkpoint_snapshot("org/checkpoint"), expected)
                self.assertEqual(checkpoint_snapshot(str(alias)), expected)
                download.assert_called_once()

    def test_loose_checkpoint_does_not_claim_a_hub_revision(self):
        with tempfile.TemporaryDirectory() as tmp, patch("tools.export.snapshot_download") as download:
            self.assertEqual(checkpoint_snapshot(tmp), (Path(tmp).resolve(), None, None))
            download.assert_not_called()
