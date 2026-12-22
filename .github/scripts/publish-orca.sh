#!/usr/bin/env bash
set -euo pipefail

# Publish only the plugin tree at the tag root. The library stays on main.
version=$(node -p "JSON.parse(require('fs').readFileSync('integrations/orca/orca-plugin.json', 'utf8')).version")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid plugin version" >&2; exit 1; }
tag="v$version"
tree=$(git rev-parse HEAD:integrations/orca)

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "Release $tag from plugin tree $tree"
  exit 0
fi

if git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null 2>&1; then
  git fetch origin "refs/tags/$tag:refs/tags/$tag"
  existing=$(git rev-parse "$tag^{tree}")
  [[ "$existing" == "$tree" ]] || { echo "Tag $tag exists with different content. Bump the plugin version." >&2; exit 1; }
  echo "Release $tag already exists with the same content."
  exit 0
fi

snapshot=$(printf 'Orca Harness Advisor %s\n' "$version" | git commit-tree "$tree" -p HEAD)
git tag "$tag" "$snapshot"
git push origin "refs/tags/$tag"
echo "Published $tag at $snapshot"
