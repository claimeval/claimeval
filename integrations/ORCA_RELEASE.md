# Orca releases

The self-contained plugin lives in `integrations/orca`. The root
`orca-catalog.json` points to a pinned commit in this repository.

After changing the plugin, bump its manifest version and update
`package-checksums.json` for the changed files. Validate the plugin and run its
tests. Create a release snapshot commit containing the plugin and publish an
immutable tag for that commit. Generate the catalog entry from that snapshot
with `orca plugin release-entry integrations/orca --json`. Set the catalog
source ref to the release tag and retain the generated commit and content hash.
Validate `orca-catalog.json` and verify the tagged plugin tree matches the
plugin tree in the proposed change. Keep published tags immutable.

GitHub Actions validates the plugin on pull requests. After a change lands on
main, the Orca workflow publishes a plugin-only snapshot tagged `v<version>`.
Bump the manifest version and refresh checksums when plugin files change.
The community directory discovers public repositories with the `orca-plugin`
topic and a matching version tag. The repository topic is set once by a
maintainer. The workflow refuses to overwrite a version tag with different
content. Python releases use their own tagged commits containing
`pyproject.toml`.

The custom catalog remains available separately and uses its pinned release
tag and hash as described above.

Existing installations tied to the former repository require reinstalling
from this catalog. Orca does not automatically move an installed plugin
between catalogs.
