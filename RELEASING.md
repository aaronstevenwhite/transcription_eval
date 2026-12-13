# Releasing the workspace

The first release records two independently versioned packages and one
workspace at the same Git commit. The root workspace manifest lists the
members, and each member's `qvr.toml` gives its package version.

## Check the source

The pull request and main jobs run on Linux and macOS. Both install the
Quivers commit in `.github/quivers-runtime` and check for the workspace
publication commands. To check the packages before their registry
records exist, the source job rewrites the registry dependency to its
local counterpart in a temporary copy. It builds the copied workspace
offline, runs the literate tests, and checks the raw score of a
synthetic transcription pair. The private sesscv data are absent from
this check.

```sh
python .github/qvr-ci.py source
```

## Release a version tag

1. Update each changed member's version and changelog, check the minimum
   package versions in the member manifests, and set the workspace
   version in `.github/qvr-ci.toml`. For the first release, all three
   versions are `0.1.0`. The setting `exact_members = true` requires both
   package records to use the tagged commit.
2. Merge the reviewed changes into `main` and wait for both source jobs
   to pass on the commit you intend to tag. The repository identified in
   `.github/qvr-ci.toml` must be public so consumers can fetch the source.
3. Add a dedicated app password for `aaronstevenwhite.io` as the
   `QVR_ATPROTO_APP_PASSWORD` secret in the GitHub environment
   `package-index`. The environment accepts release tags, and the workflow
   checks the exact stable version before requesting that secret.
4. Push a new stable version tag that matches the workspace version,
   such as `v0.1.0`. The planning job checks the tag and the main
   source results, then saves a publication plan and its SHA-256 digest.
5. The publish job verifies the digest and publishes the evaluation
   package before the simulation package that depends on it. It installs
   both into a fresh consumer and builds it offline before publishing
   the workspace record. The final job reads the public records back and
   checks their pins.

## Rerun a release

Rerun the failed jobs if a run stops after publishing a member. The
workflow reuses a record with the expected version, modules,
dependencies, and source. To reuse an unchanged member in a later
release, set `exact_members = false` and keep that member's directory
tree identical to its published tree. A conflict at an immutable
version requires a new version.

[Quivers package guide](https://quivers.dev/reference/qvr/packages/)
