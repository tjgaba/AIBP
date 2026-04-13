# Releasing

How an AIBP OSS release is cut.

## 1. Tag

```bash
git tag vX.Y.Z <commit>
git push origin vX.Y.Z
```

Pushing the tag triggers two workflows:

- **`docker-image.yml`** builds and publishes
  `ghcr.io/api7/aibp:X.Y.Z` (plus `:latest` and `:sha-<short>`; a version
  tag is published in full only, with no `:X.Y` or `:X` abbreviation),
  mirrors the release tag to `docker.io/api7/aibp` for private/offline
  deployments, signs the images with cosign, and stamps the version into the
  binary so a running gateway self-reports `X.Y.Z` (`--version`, `Server`
  header) and `X.Y.Z+sha-<short>` in its managed-mode heartbeat. Every tag
  is a `linux/amd64` + `linux/arm64` manifest list: one native runner per
  architecture, assembled and signed by the workflow's `merge` job, which
  fails if a published tag is missing either platform.
- **`release-draft.yml`** creates a **draft** GitHub Release for the tag. The
  draft already leads with a version-stamped **Get started + Download** header
  (from [`.github/release-notes-header.md`](.github/release-notes-header.md):
  docs, gateway quickstart, and the `docker pull` command), then a commented
  curated-notes scaffold to fill in, then GitHub's auto-generated **What's
  Changed** list as a starting skeleton.

### PGO applies to the stable release tag only — and it is fail-closed there

The `vX.Y.Z` image is profile-guided-optimized (#967): the image build
(`scripts/build-image-binary.sh pgo`, run natively on each architecture's
runner) compiles an instrumented gateway, drives the committed training matrix
(`bench/pgo-training/`) against it, and rebuilds with the merged profile.
Any phase failing — instrumented build, training, profile merge, optimized
build — fails the image build; there is no fallback to a plain build. After
the push, the workflow asserts the `pgo-verified.json` proof marker inside
the image (shape count, profile size) before signing. If a release build
fails in a PGO phase, fix the cause; never ship around it. Each architecture
trains and asserts its own profile on its own native runner — an instrumented
binary cannot self-train under emulation, which is why the workflow builds
natively rather than under QEMU. To inspect a shipped image's marker (the
command runs the image, so read the other architecture's from a host of that
architecture):

```bash
docker run --rm --entrypoint cat ghcr.io/api7/aibp:X.Y.Z \
  /usr/local/share/aibp/pgo-verified.json
```

**`-rc.N` and `:dev` images are NOT PGO'd** — PGO cost ~20 min on every
one of the ~40 main pushes per cycle and none of those images are what a
customer runs. `-rc.N` builds the same `release` profile (fat LTO) as the
stable tag; `:dev` builds the `release-thin` profile (thin LTO). Two things
follow, and both belong to the release flow:

- **The QA'd candidate is not bit-identical to the shipped image.** PGO
  changes code layout, inlining and block ordering — never semantics; the
  workspace contains no `unsafe`, so there is no undefined behaviour for a
  different inlining decision to expose. The functional QA result therefore
  still describes the shipped build. What it does *not* describe is the
  released image's performance: any perf number must come from a `vX.Y.Z`
  image or a local `scripts/build-image-binary.sh pgo` build, never from
  `:dev` or an rc.
- **The release tag is the first build to run the PGO pipeline on that
