#!/usr/bin/env bash
set -euo pipefail

# The catalog pins a monorepo commit containing integrations/orca.
version=$(node -p "JSON.parse(require('fs').readFileSync('integrations/orca/orca-plugin.json', 'utf8')).version")
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Invalid plugin version" >&2; exit 1; }
tag="orca-advisor-v$version"
pin=$(node -p "JSON.parse(require('fs').readFileSync('orca-catalog.json', 'utf8')).plugins[0].releases[0].commit")
ref=$(node -p "JSON.parse(require('fs').readFileSync('orca-catalog.json', 'utf8')).plugins[0].source.ref")
catalog_version=$(node -p "JSON.parse(require('fs').readFileSync('orca-catalog.json', 'utf8')).plugins[0].releases[0].version")
[[ "$ref" == "$tag" && "$catalog_version" == "$version" ]] || { echo "Catalog version or ref mismatch" >&2; exit 1; }
tree=$(git rev-parse HEAD:integrations/orca)
pinned_tree=$(git rev-parse "$pin:integrations/orca")
[[ "$tree" == "$pinned_tree" ]] || { echo "Catalog pin has different plugin content" >&2; exit 1; }

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "Release $tag at $pin with plugin tree $tree"
  exit 0
fi

if git ls-remote --exit-code --tags origin "refs/tags/$tag" >/dev/null 2>&1; then
  existing=$(git ls-remote --tags origin "refs/tags/$tag" | cut -f1)
  [[ "$existing" == "$pin" ]] || { echo "Tag $tag already points elsewhere" >&2; exit 1; }
  echo "Release $tag already exists."
  exit 0
fi
git tag "$tag" "$pin"
git push origin "refs/tags/$tag"
echo "Published $tag at $pin"
