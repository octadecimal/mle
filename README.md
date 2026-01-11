# MLE Platform

A production-ready Machine Learning Engineering platform for managing LLM feature development, evaluation, and deployment with automated safety gates and rollout controls.

## Overview

The MLE platform provides a complete workflow for developing, testing, and deploying LLM features:

- **Evaluation Harness**: Offline evaluation with policy and format gates
- **Rollout Control Plane**: Deterministic routing (full/shadow/canary) with health monitoring
- **Shadow Diffing**: Online health tracking with regression detection
- **Automated Promotion**: Safe deployment workflows with guardrails
- **Developer Experience**: Scaffolding and version management tools

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv) package manager

### Installation

```bash
# Install dependencies
uv sync --all-packages

# Install dev dependencies (for testing)
uv sync --extra dev
```

## Usage

### Initialize a New Feature

```bash
./mle feature init --feature my_feature
```

This creates:

- `registry/prompts/my_feature/v1.jinja` - Prompt template
- `registry/pipelines/my_feature/v1.yaml` - Pipeline configuration
- `registry/datasets/my_feature/golden.v1.jsonl` - Test dataset
- `registry/rollouts/my_feature.yaml` - Rollout configuration

### Run Evaluation

```bash
# Evaluate a candidate version
./mle eval run --feature my_feature --candidate v1

# Compare against baseline
./mle eval run --feature my_feature --candidate v2 --baseline v1

# Limit test cases
./mle eval run --feature my_feature --candidate v2 --limit 10
```

### Manage Rollouts

```bash
# Evaluate rollout health
./mle rollout evaluate --feature my_feature --date 2026-01-11

# Advance rollout (dry-run)
./mle rollout advance --feature my_feature --to canary

# Advance rollout (apply)
./mle rollout advance --feature my_feature --to full --apply

# Rollback to baseline
./mle rollout rollback --feature my_feature --apply
```

### View Shadow Reports

```bash
# Generate shadow health report
./mle eval shadow-report --feature my_feature --date 2026-01-11
```

### Promote Features

```bash
# One-command promotion (runs eval + advance)
./mle feature promote --feature my_feature --candidate v2 --to canary --apply
```

## Example Workflow

```bash
#!/bin/bash
# Complete feature development and deployment workflow

FEATURE="messaging_rewrite"
CANDIDATE="v2"

# 1. Initialize feature (if new)
./mle feature init --feature $FEATURE

# 2. Bump version
./mle feature bump --feature $FEATURE --from v1 --to $CANDIDATE

# 3. Edit prompt/pipeline as needed
# vim registry/prompts/$FEATURE/$CANDIDATE.jinja

# 4. Run offline evaluation
./mle eval run --feature $FEATURE --candidate $CANDIDATE --baseline v1

# 5. If eval passes, promote to canary
./mle feature promote --feature $FEATURE --candidate $CANDIDATE --to canary --apply

# 6. Monitor shadow health
./mle eval shadow-report --feature $FEATURE --date $(date +%Y-%m-%d)

# 7. Evaluate rollout health
./mle rollout evaluate --feature $FEATURE --date $(date +%Y-%m-%d)

# 8. If health is good, advance to full
./mle rollout advance --feature $FEATURE --to full --apply
```

## Architecture

### Packages

- **mle-contracts**: Pydantic models for feature requests/responses
- **mle-registry**: Artifact loading (prompts, pipelines, policies, datasets, rollouts)
- **mle-runtime**: Pipeline execution engine with routing support
- **mle-eval**: Evaluation harness with gates and shadow analysis
- **mle-rollout**: Rollout control plane and promotion guards
- **mle-feature**: Feature lifecycle management (init, bump, promote)

### Key Concepts

**Evaluation Gates**: Policy and format checks that must pass before deployment

- Policy gate: Checks for banned phrases in safety flags
- Format gate: Validates max_chars, must_include, must_not_include, regex patterns

**Rollout Modes**:

- `full`: Serves baseline version to all traffic
- `shadow`: Serves baseline, executes candidate in background
- `canary`: Routes X% of traffic to candidate based on deterministic bucketing

**Shadow Diffing**: Compares baseline vs candidate outputs in shadow/canary mode, records violations and regression metrics.
