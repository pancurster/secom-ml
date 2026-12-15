import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_config(path="config/config.yaml"):
    config_path = PROJECT_ROOT / Path(path)

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config

def resolve_path(path: str) -> Path:
    return PROJECT_ROOT / path