from pathlib import Path
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_config(path="config/config.yaml"):
    config_path = PROJECT_ROOT / Path(path)
    config = OmegaConf.load(config_path)
    config.evaluation.metrics = OmegaConf.to_container(config.evaluation.metrics)
    return config

def resolve_path(path: str) -> Path:
    return PROJECT_ROOT / path

def update_config(entry, tree, path="config/config.yaml"):
    config_path = PROJECT_ROOT / Path(path)
    config = OmegaConf.load(config_path)
    params = {
        key: value.item() if hasattr(value, "item") else value
        for key, value in entry.items()
    }
    OmegaConf.update(
        config,
        tree,
        OmegaConf.create(params),
        merge=False,
        force_add=True,
    )
    OmegaConf.save(config=config, f=config_path)