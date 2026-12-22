# Coordinated releases

The Python package and Orca plugin share a semantic version. Python releases
use `vX.Y.Z`. Orca catalog releases use `orca-advisor-vX.Y.Z` so the two
tags can refer to different trees.

For a release, update `pyproject.toml`, `claimeval/__init__.py`, and
`integrations/orca/orca-plugin.json`. Refresh the plugin checksum manifest.
Commit the plugin changes first. Pin `orca-catalog.json` to that commit,
set the source ref to the namespaced tag and compute the plugin tree hash
using Orca's release-entry command. The catalog source path remains
`integrations/orca`.

The Orca workflow validates the tree against the catalog pin and publishes
the namespaced tag after merge. Preserve the pinned commit in main's
history by merging with a merge commit. Tags are immutable.

After the merge, a change to `pyproject.toml` creates the Python tag and
runs the PyPI publishing workflow. The publishing environment may require
approval. Verify both releases.
The namespaced catalog tag supports custom catalog installation. Community
marketplace indexing and migration remain subject to Orca's indexer and
maintainer support.
