import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nureasoning.nuvla.checkpoints import HUB_REVISIONS, resolve_vla_checkpoint


class CheckpointTests(unittest.TestCase):
    @patch("huggingface_hub.snapshot_download")
    def test_local_paths_and_unknown_ids_never_download(self, download):
        for path in ("./workspace/final", "workspace/epoch_3", "other/model"):
            self.assertEqual(resolve_vla_checkpoint(path), path)
        download.assert_not_called()

    @patch("huggingface_hub.snapshot_download")
    def test_release_layout_and_pinned_revision(self, download):
        with tempfile.TemporaryDirectory() as root, patch.dict("os.environ", {"NUREASONING_MODELS_DIR": root}):
            for repo_id, revision in HUB_REVISIONS.items():
                with self.subTest(repo_id=repo_id):
                    workspace = Path(root) / repo_id
                    adapter = workspace / "final" / "vlm_adapter"
                    adapter.mkdir(parents=True)
                    (workspace / "training_config.json").touch()
                    (adapter / "adapter_config.json").touch()
                    (adapter / "adapter_model.safetensors").touch()
                    download.return_value = str(workspace)
                    with self.assertRaisesRegex(FileNotFoundError, "action_expert.pt"):
                        resolve_vla_checkpoint(repo_id)

                    (workspace / "final" / "action_expert.pt").touch()
                    self.assertEqual(resolve_vla_checkpoint(repo_id), str(workspace / "final"))
                    download.assert_called_with(repo_id=repo_id, revision=revision, local_dir=workspace)
