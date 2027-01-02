<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av1-tracer-logo-dark.svg">
    <img src="assets/av1-tracer-logo-light.svg" alt="av1-tracer" width="480">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/Xzpy909/av1-tracer/releases/latest"><img src="assets/buttons/download.svg" alt="Download" height="44"></a>
  <a href="https://xzpy909.github.io/av1-tracer/"><img src="assets/buttons/website.svg" alt="Visit website" height="44"></a>
</p>

# av1-tracer

An AV1 video and AVIF image decoder and encoder in pure Rust, with no dependencies. Unsafe code is
only used for vector instructions, in `src/simd`, in two places for threads, and for one loop of the
decoder that is in assembly.

It is still in development.

- **Videos:** decodes IVF, OBU and Annex B files with 8, 10 or 12 bits, in all chroma layouts, with
  film grain. Every pixel is the same as with dav1d in 264 test videos. It encodes with 8, 10 and
  12 bits too, with a constant quality or in two passes for a bitrate. HDR videos can have HDR10,
  HDR10+ and Dolby Vision metadata.
- **Images:** decodes and encodes AVIF images with transparency, ICC profile, Exif and XMP, also
  without any loss, and with gain maps for HDR screens. It decodes animated ones too. JPEG photos
  keep their gain map (Ultra HDR, iPhone) and metadata when they become AVIF files.
- **Damaged files** give errors, and never a panic.

[What works, and what is not supported](docs/status.md)

## Use

```rust
use av1_tracer::avif::{self, EncodeOptions, Image};
use av1_tracer::{Decoder, StreamReader};

// Decode a video
let mut decoder = Decoder::new();
for packet in StreamReader::new(&file)? {
    for frame in decoder.decode(&packet?)? {
        // The samples are in `frame.planes()`
    }
}

// Decode an AVIF image
let image = avif::decode(&file)?;

// Encode one
let image = Image::srgb(width, height, 4, samples);
let file = avif::encode(&image, &EncodeOptions::default())?;
```

Or try the example programs:

```
cargo run --release --example av1dec -- input.ivf output.yuv
cargo run --release --example avif2ppm -- input.avif output.ppm
cargo run --release --example ppm2avif -- --quality 70 input.ppm output.avif
cargo run --release --example av1enc -- --quantizer 60 --speed 4 input.y4m output.ivf
```

[How to use it](docs/usage.md) explains the rest: encoding videos, all options, speed levels,
threads, and build settings that make it a bit faster.

## Speed and size

**Decoder:** On four threads, av1-tracer is slightly faster than dav1d with its default settings. On
one thread, dav1d is 1.1 times as fast. libaom and libgav1 are slower than both. All of them give the
same samples.
[All measurements of the decoder](docs/decoder-benchmarks.md)

**Encoder:** If all encoders get about the same time, videos with the same SSIMULACRA2 score are 9
to 27 % smaller than those from SVT-AV1 and libaom, photos are 5 to 11 % smaller than those from
libaom with `tune=iq`, and screenshots 18 to 26 %. Videos with the same PSNR are often larger, and
SVT-AV1 has presets that need less time than our fastest speed.
[All measurements of the encoder](docs/encoder-benchmarks.md)

## Development

[How to run the tests, and what the version numbers mean](docs/development.md)

[What changed](CHANGELOG.md)

## Origin

The code is written from the [AV1 specification](https://aomediacodec.github.io/av1-spec/). The
tables in `src/tables` are taken from it. The part for images follows the
[AVIF specification](https://aomediacodec.github.io/av1-avif/).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

If you pass on av1-tracer or a program that contains it, please give credit: keep the copyright line and
the text of the license that you chose. With the Apache License, [NOTICE](NOTICE) belongs to it too.
