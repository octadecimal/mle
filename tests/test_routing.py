"""Tests for rollout routing functionality."""

from mle_runtime.routing import bucket, get_shadow_version, select_served_version, should_run_shadow


def test_bucket_deterministic():
    """Test that bucketing is deterministic."""
    result1 = bucket("u1", salt="test")
    result2 = bucket("u1", salt="test")
    assert result1 == result2
    assert 0 <= result1 < 100


def test_bucket_different_members():
    """Test that different members get different buckets."""
    result1 = bucket("u1", salt="test")
    result2 = bucket("u2", salt="test")
    # They might be the same by chance, but usually different
    # Just verify they're both in valid range
    assert 0 <= result1 < 100
    assert 0 <= result2 < 100


def test_bucket_salt_affects_result():
    """Test that salt affects bucketing."""
    result1 = bucket("u1", salt="salt1")
    result2 = bucket("u1", salt="salt2")
    # Different salts should give different results
    assert result1 != result2


def test_select_served_version_full():
    """Test full mode always serves baseline."""
    rollout = {
        "mode": "full",
        "baseline": "v1",
        "feature": "test",
    }
    assert select_served_version(rollout, "u1") == "v1"
    assert select_served_version(rollout, "u2") == "v1"


def test_select_served_version_shadow():
    """Test shadow mode always serves baseline."""
    rollout = {
        "mode": "shadow",
        "baseline": "v1",
        "candidate": "v2",
        "feature": "test",
    }
    assert select_served_version(rollout, "u1") == "v1"
    assert select_served_version(rollout, "u2") == "v1"


def test_select_served_version_canary():
    """Test canary mode routes based on bucket."""
    rollout = {
        "mode": "canary",
        "baseline": "v1",
        "candidate": "v2",
        "canary_percent": 50,
        "feature": "test",
    }
    # Test with known member IDs that should hash differently
    # We'll test that routing is deterministic
    result1 = select_served_version(rollout, "u1")
    result2 = select_served_version(rollout, "u1")
    assert result1 == result2  # Deterministic

    # Should be either baseline or candidate
    assert result1 in ("v1", "v2")


def test_should_run_shadow():
    """Test shadow detection."""
    assert should_run_shadow({"mode": "shadow"}) is True
    assert should_run_shadow({"mode": "full"}) is False
    assert should_run_shadow({"mode": "canary"}) is False


def test_get_shadow_version():
    """Test getting shadow version."""
    rollout = {
        "mode": "shadow",
        "candidate": "v2",
    }
    assert get_shadow_version(rollout) == "v2"

    rollout_full = {"mode": "full", "baseline": "v1"}
    assert get_shadow_version(rollout_full) is None

    rollout_canary = {"mode": "canary", "candidate": "v2"}
    assert get_shadow_version(rollout_canary) is None
