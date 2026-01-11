"""Script to inspect and display information about feature bundles from the registry."""

from pathlib import Path

from mle_registry.loader import RegistryPaths, load_feature_bundle


def main() -> None:
    """Load and display information about a feature bundle from the registry."""
    repo_root = Path(__file__).resolve().parents[1]
    registry_root = repo_root / "registry"

    paths = RegistryPaths(root=registry_root)
    bundle = load_feature_bundle(paths, feature="messaging_rewrite", version="v1")

    print("Loaded bundle:")
    print(f"  feature={bundle.feature} version={bundle.version}")
    print(f"  prompt_chars={len(bundle.prompt)}")
    print(f"  pipeline_keys={list(bundle.pipeline.keys())}")
    print(f"  policy={bundle.policy_name}/{bundle.policy_version}")
    print(f"  golden_rows={len(bundle.golden)}")


if __name__ == "__main__":
    main()
