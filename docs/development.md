# Development

## Tests

`cargo test` decodes the small videos and images in `tests/data`, and damaged versions of them. The
videos show pictures that FFmpeg generates, and the images show one that the tests calculate.
`cargo test -- --ignored` encodes more videos and compares every
pixel with dav1d. It needs an `ffmpeg` with libdav1d, libaom and SVT-AV1. Both also check that our
own encoder and the decoders get the same frames. GitHub runs all of them on x86-64 and on ARM,
because both have vector instructions of their own.

`cargo test --no-default-features --test suite` tests the decoder without the feature `video`. It leaves
out the tests that need it.

## Versions

The number and the codename are in `Cargo.toml`. The library and all programs share them. Programs show
them with `--version`, and `av1enc` and `ppm2avif` also in their first line, together with the commit.
So builds between two versions can be told apart too.

- **Most changes do not touch it.** If people who use the library or the programs would notice a
  change, it gets a line under "Unreleased" in [CHANGELOG.md](../CHANGELOG.md).
- **The middle number** (0.2.0 to 0.3.0) goes up with new features, and if something that worked
  before needs a change: a removed or renamed option, function or field, or another meaning of one.
  The changelog says what to change.
- **The last number** (0.2.0 to 0.2.1) goes up if there are only fixes, more speed, or smaller files.
  Encoded files can differ between any two versions.

**Each version has a new codename**, also if only the last number goes up.

A new version is a commit of its own. It changes the number in `Cargo.toml` and `Cargo.lock` and the
codename in `Cargo.toml`, and puts a title such as `## 1.2.3 "Moonforge" (2030-01-31)` above the lines
under "Unreleased". A test checks that they belong together, and that no codename comes twice. There is
a new version when enough has changed to be worth it, not on a schedule.

### Downloads

Each version comes with the programs for Windows, Linux and macOS. To make them, start "Release" by hand
on the Actions page of GitHub. It builds and tests everything, and makes a draft of a release with the
files, the codename and the lines of the changelog. Publishing the draft also makes the tag. If GitHub
has no Mac free, the draft comes without the file for macOS.

There are extra files for processors with AVX-512, which encode 1 to 4 % faster. There are none for
`x86-64-v3` (AVX2), because they are not faster: the usual ones choose vector instructions by
themselves. `.github/build-release.sh` has the settings, and makes one file on your own computer.

### Version 1.0.0

It comes when

- the options of the programs and the public parts of the library have stayed the same for a while,
  with no change planned that would break something,
- other programs have used both for real videos and photos without serious errors, and
- the list of what is not supported has nothing that most people would miss.

After that, only the first number goes up if something that worked before needs a change.
