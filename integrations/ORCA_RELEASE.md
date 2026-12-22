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

Existing installations tied to the former repository require reinstalling
from this catalog. Orca does not automatically move an installed plugin
between catalogs.
