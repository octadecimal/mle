"""Script to run a single feature invocation."""

from pathlib import Path

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import RegistryPaths, load_feature_bundle
from mle_runtime.runtime import invoke_feature


def main() -> None:
    """Load a feature bundle, run it with the first golden dataset entry, and print the response."""

    # Load the feature bundle from the registry.
    repo_root = Path(__file__).resolve().parents[1]

    # Construct the registry paths.
    paths = RegistryPaths(root=repo_root / "registry")

    # Load the feature bundle.
    bundle = load_feature_bundle(paths, feature="messaging_rewrite", version="v1")

    # Get the first golden dataset entry.
    first = bundle.golden[0]

    # Construct the feature request.
    req = FeatureRequest(**first)

    # Invoke the feature.
    resp = invoke_feature(bundle=bundle, request=req)

    # Print the response.
    print(resp.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
