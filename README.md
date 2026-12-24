<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av1-tracer-logo-dark.svg">
    <img src="assets/av1-tracer-logo-light.svg" alt="av1-tracer" width="480">
  </picture>
</p>

# av1-tracer

An AV1 video decoder in pure Rust, with no dependencies and no unsafe code.

## Status

In development. What works:

- Reading IVF, OBU and Annex B files
- Decoding key frames and inter frames with 8, 10 or 12 bits, in all chroma layouts
- Deblocking, CDEF, super-resolution, loop restoration and film grain
- Videos with layers for several sizes or frame rates

Every pixel is the same as with dav1d in 125 test videos from the libaom project, and in 139 more
streams made for this project. Damaged videos give errors, and never a panic.

What comes next:

- Make it faster. It uses a single thread so far.
- AVIF stills

Large scale tile decoding, a special mode for light field pictures, is not supported.

## Use

```rust
use av1_tracer::{Decoder, StreamReader};

let mut decoder = Decoder::new();
for packet in StreamReader::new(&file)? {
    for frame in decoder.decode(&packet?)? {
        for plane in frame.planes() {
            for row in plane.rows() {
                // The samples of a row, as `u16` for all bit depths
            }
        }
    }
}
```

`StreamReader` reads files that hold nothing but AV1: IVF, OBU and Annex B. For MP4, Matroska and
WebM, a demuxer gives the packets.

There are two examples. The first writes the decoded frames as raw samples, one plane after the
other, and the second shows the size and format of a video:

```
cargo run --release --example av1dec -- input.ivf output.yuv
cargo run --release --example av1info -- input.ivf
```

## Tests

`cargo test` decodes the small videos in `tests/data`, and damaged versions of them. The videos show
pictures that FFmpeg generates. `cargo test -- --ignored` encodes more videos and compares every
pixel with dav1d. It needs an `ffmpeg` with libdav1d, libaom and SVT-AV1.

## Origin

The decoder is written from the [AV1 specification](https://aomediacodec.github.io/av1-spec/). The
tables in `src/tables` are taken from it.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
