# Development

## Tests

`cargo test` decodes the small videos and images in `tests/data`, and damaged versions of them. The
videos show pictures that FFmpeg generates, and the images show one that the tests calculate.
`cargo test -- --ignored` encodes more videos and compares every
pixel with dav1d. It needs an `ffmpeg` with libdav1d, libaom and SVT-AV1. Both also check that our
own encoder and the decoders get the same frames.
