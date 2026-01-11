#!/bin/bash
if [ $# -eq 0 ]; then
    echo "Usage: mle <command> [options]"
    echo "Commands: eval, rollout, feature"
    exit 1
fi

COMMAND=$1
shift

case "$COMMAND" in
    eval)
        uv run mle-eval "$@"
        ;;
    rollout)
        uv run mle-rollout "$@"
        ;;
    feature)
        uv run mle-feature "$@"
        ;;
    *)
        echo "Unknown command: $COMMAND"
        echo "Available commands: eval, rollout, feature"
        exit 1
        ;;
esac
