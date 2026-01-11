"""Module for loading registry artifacts (prompts, pipelines, policies, datasets, rollouts)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class RegistryError(RuntimeError):
    """Exception raised for registry-related errors."""


@dataclass(frozen=True)
class RegistryPaths:
    """
    Immutable dataclass for constructing paths to registry artifacts.
    """

    root: Path

    def prompt_path(self, feature: str, version: str) -> Path:
        """Construct path to a prompt template file."""
        return self.root / "prompts" / feature / f"{version}.jinja"

    def pipeline_path(self, feature: str, version: str) -> Path:
        """Construct path to a pipeline configuration file."""
        return self.root / "pipelines" / feature / f"{version}.yaml"

    def policy_path(self, feature: str, version: str) -> Path:
        """Construct path to a policy configuration file."""
        return self.root / "policies" / feature / f"{version}.yaml"

    def dataset_path(self, feature: str, version: str) -> Path:
        """Construct path to a dataset file."""
        return self.root / "datasets" / feature / f"golden.{version}.jsonl"

    def rollout_path(self, feature: str, version: str) -> Path:
        """Construct path to a rollout configuration file."""
        return self.root / "rollouts" / feature / f"{version}.yaml"


def _read_text(path: Path) -> str:
    if not path.exists():
        raise RegistryError(f"Missing artifact: {path}")
    return path.read_text(encoding="utf-8")


def load_prompt(paths: RegistryPaths, feature: str, version: str) -> str:
    """Load prompt template content from the registry."""
    return _read_text(paths.prompt_path(feature, version))


def load_pipeline(paths: RegistryPaths, feature: str, version: str) -> dict[str, Any]:
    """Load and parse pipeline configuration from the registry."""
    raw = _read_text(paths.pipeline_path(feature, version))
    try:
        data = yaml.safe_load(raw)
    except Exception as e:
        raise RegistryError(f"Failed to parse pipeline YAML: {paths.pipeline_path(feature, version)} - {e}") from e
    if not isinstance(data, dict):
        raise RegistryError(f"Pipeline must be a YAML mapping: {paths.pipeline_path(feature, version)}")
    return data


def load_policy(paths: RegistryPaths, policy_name: str, version: str) -> dict[str, Any]:
    """Load and parse policy configuration from the registry."""
    raw = _read_text(paths.policy_path(policy_name, version))
    try:
        data = yaml.safe_load(raw)
    except Exception as e:
        raise RegistryError(f"Failed to parse policy YAML: {paths.policy_path(policy_name, version)} - {e}") from e
    if not isinstance(data, dict):
        raise RegistryError(f"Policy must be a YAML mapping: {paths.policy_path(policy_name, version)}")
    return data


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Iterate over JSON objects in a JSONL file."""
    if not path.exists():
        raise RegistryError(f"Missing artifact: {path}")
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise RegistryError(f"Invalid JSONL at {path}:{lineno} - {e}") from e
            if not isinstance(obj, dict):
                raise RegistryError(f"JSONL row must be an object at {path}:{lineno}")
            yield obj


def load_golden_dataset(paths: RegistryPaths, feature: str, dataset_version: str) -> list[dict[str, Any]]:
    """Load golden dataset as a list of JSON objects."""
    path = paths.dataset_path(feature, dataset_version)
    return list(iter_jsonl(path))


@dataclass(frozen=True)
class FeatureBundle:
    """
    Immutable bundle containing all artifacts for a feature version.
    """

    feature: str
    version: str
    prompt: str
    pipeline: dict[str, Any]
    policy_name: str
    policy_version: str
    policy: dict[str, Any]
    golden: list[dict[str, Any]]


def load_feature_bundle(
    paths: RegistryPaths,
    *,
    feature: str,
    version: str,
    policy_name: str = "default",
    policy_version: str = "v1",
    dataset_version: str | None = None,
) -> FeatureBundle:
    """Load all artifacts for a feature version into a FeatureBundle."""
    dv = dataset_version or version
    return FeatureBundle(
        feature=feature,
        version=version,
        prompt=load_prompt(paths, feature, version),
        pipeline=load_pipeline(paths, feature, version),
        policy_name=policy_name,
        policy_version=policy_version,
        policy=load_policy(paths, policy_name, policy_version),
        golden=load_golden_dataset(paths, feature, dv),
    )
