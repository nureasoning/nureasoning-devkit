"""Resolve official nuVLA releases without treating arbitrary paths as Hub IDs."""

from pathlib import Path

from nureasoning.common.pretrained import models_dir


HUB_REVISIONS = {
    "nureasoning/nuVLA-2B": "7a773e2bf147fb7f450390b1c3e2633ba21deee3",
    "nureasoning/nuVLA-2B-QA": "93193a94049ff9cc89a9fea9e0ede27c62bb0452",
}
CHECKPOINT_HELP = "Local nuVLA checkpoint directory or Hugging Face ID: " + ", ".join(HUB_REVISIONS)
_REQUIRED_FILES = (
    "training_config.json",
    "final/action_expert.pt",
    "final/vlm_adapter/adapter_config.json",
    "final/vlm_adapter/adapter_model.safetensors",
)


def resolve_vla_checkpoint(checkpoint: str) -> str:
    """Return a local epoch/final path, downloading a pinned Hub release if requested."""
    revision = HUB_REVISIONS.get(checkpoint)
    if revision is None or Path(checkpoint).is_dir():
        return checkpoint

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        workspace = snapshot_download(
            repo_id=checkpoint,
            revision=revision,
            local_dir=Path(models_dir()) / checkpoint,
        )
    except RepositoryNotFoundError as exc:
        raise RuntimeError(
            f"Cannot access {checkpoint}. Run `hf auth login` with an account that "
            "has access to the model, or specify a local checkpoint directory."
        ) from exc
    # Offline Hub lookups can return a partially populated local directory.
    # Do not let evaluation silently fall back to untrained weights.
    for filename in _REQUIRED_FILES:
        if not (Path(workspace) / filename).is_file():
            raise FileNotFoundError(
                f"Incomplete {checkpoint} download: missing {filename} in {workspace}. "
                "Retry with Hub access enabled."
            )
    return str(Path(workspace) / "final")
