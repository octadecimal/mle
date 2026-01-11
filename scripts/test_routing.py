"""Test script for rollout routing."""

from pathlib import Path

from mle_contracts.feature_request import FeatureRequest
from mle_registry.loader import RegistryPaths
from mle_runtime.runtime import invoke_active_feature


def main() -> None:
    """Test routing with real registry."""
    repo_root = Path(__file__).parent.parent
    paths = RegistryPaths(root=repo_root / "registry")

    # Test with different member IDs
    for member_id in ["u1", "u2", "u3"]:
        request = FeatureRequest(member_id=member_id, input_text="Test message")
        response = invoke_active_feature(paths=paths, feature="messaging_rewrite", request=request)

        print(f"\nMember: {member_id}")
        print(f"  Rollout mode: {response.metadata.rollout_mode}")
        print(f"  Served version: {response.metadata.served_version}")
        print(f"  Shadow version: {response.metadata.shadow_version}")
        print(f"  Output: {response.output_text[:80]}...")


if __name__ == "__main__":
    main()
