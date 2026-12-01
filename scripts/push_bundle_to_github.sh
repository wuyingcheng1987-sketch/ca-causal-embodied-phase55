#!/usr/bin/env bash
set -euo pipefail

# 用法: ./scripts/push_bundle_to_github.sh <bundle文件路径> <目标分支名> [remote名，默认origin]
# 示例: ./scripts/push_bundle_to_github.sh phase55_3_rev1.bundle dev/phase55-3

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <path/to/repo.bundle> <branch-name> [remote=origin]"
  exit 1
fi

BUNDLE="$1"
BRANCH="$2"
REMOTE="${3:-origin}"

git bundle verify "$BUNDLE"
git fetch "$BUNDLE" "refs/heads/${BRANCH}:refs/heads/${BRANCH}"
git push -u "$REMOTE" "$BRANCH"
echo "Done! Branch '${BRANCH}' pushed to '${REMOTE}'. Open a PR into 'main' on GitHub."
