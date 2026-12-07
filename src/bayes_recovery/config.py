"""Experiment and model configuration (configs/*.yaml)."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

from .utils import stable_hash

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


@lru_cache(maxsize=1)
def experiment() -> dict:
    """Settings shared by every model (budget, token caps, fault environment, salts)."""
    return yaml.safe_load((CONFIG_DIR / "experiment.yaml").read_text())


@dataclass(frozen=True)
class ModelConfig:
    name: str
    repo: str
    revision: str
    vllm_version: str
    serve_args: tuple
    chat_template_kwargs: dict | None

    @property
    def cache_namespace(self) -> str:
        """Namespace of the response cache; responses from different servers never mix."""
        return stable_hash("bayes-recovery-v1", self.repo, self.revision, self.vllm_version, list(self.serve_args))


def load_model(name: str) -> ModelConfig:
    raw = yaml.safe_load((CONFIG_DIR / "models" / f"{name}.yaml").read_text())
    return ModelConfig(name=raw["name"], repo=raw["repo"], revision=raw["revision"],
                       vllm_version=raw["vllm_version"], serve_args=tuple(raw.get("serve_args", [])),
                       chat_template_kwargs=raw.get("chat_template_kwargs"))


def available_models() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "models").glob("*.yaml"))
