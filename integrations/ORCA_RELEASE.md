# Orca releases

The self-contained plugin lives in `integrations/orca`. The root
`orca-catalog.json` points to a pinned commit in this repository.

After changing the plugin, bump its manifest version and update
`package-checksums.json` for the changed files. Validate the plugin and run its
tests. Commit the plugin changes first, then run

```sh
orca plugin release-entry integrations/orca --json
```

Copy the generated entry into the beginning of the catalog's releases array.
Validate `orca-catalog.json`, commit the catalog and push both commits to main.
The catalog's release commit must be reachable in the public repository.

Existing installations tied to the former repository require reinstalling
from this catalog. Orca does not automatically move an installed plugin
between catalogs.
