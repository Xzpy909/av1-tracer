# Development

## Tests

`cargo test` decodes the small videos and images in `tests/data`, and damaged versions of them. The
videos show pictures that FFmpeg generates, and the images show one that the tests calculate.
`cargo test -- --ignored` encodes more videos and compares every
pixel with dav1d. It needs an `ffmpeg` with libdav1d, libaom and SVT-AV1. Both also check that our
own encoder and the decoders get the same frames.

## Versions

The number is in `Cargo.toml`. The library and all programs share it, and programs show it with
`--version`, together with the commit. So builds between two versions can be told apart too.

- **Most changes do not touch it.** If people who use the library or the programs would notice a
  change, it gets a line under "Unreleased" in [CHANGELOG.md](../CHANGELOG.md).
- **The middle number** (0.2.0 to 0.3.0) goes up with new features, and if something that worked
  before needs a change: a removed or renamed option, function or field, or another meaning of one.
  The changelog says what to change.
- **The last number** (0.2.0 to 0.2.1) goes up if there are only fixes, more speed, or smaller files.
  Encoded files can differ between any two versions.

A new version is a commit of its own. It changes the number in `Cargo.toml` and `Cargo.lock`, and
puts the number and the date above the lines under "Unreleased". There is one when enough has
changed to be worth it, not on a schedule.

Version 1.0.0 comes when

- the options of the programs and the public parts of the library have stayed the same for a while,
  with no change planned that would break something,
- other programs have used both for real videos and photos without serious errors, and
- the list of what is not supported has nothing that most people would miss.

After that, only the first number goes up if something that worked before needs a change.
