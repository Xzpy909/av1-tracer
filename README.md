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

- Reading `.ivf` and `.obu` files
- Decoding key frames and inter frames with 8, 10 or 12 bits, in all chroma layouts
- Deblocking, CDEF, super-resolution, loop restoration and film grain
- Videos with layers for several sizes or frame rates

Every pixel is the same as with dav1d in 125 test videos from the libaom project, and in 80 more
streams made for this project.

What comes next:

- Compare super-resolution, and the filters with 4:2:2, 4:4:4 and 12 bits. They are written, but
  not checked yet.
- Test damaged files
- Add small tests, automatic checks and an example that shows information about a stream
- Make it faster. It uses a single thread so far.
- AVIF stills

## Try it

This writes the decoded frames as raw samples, one plane after the other:

```
cargo run --release --example av1dec -- input.ivf output.yuv
```

## Origin

The decoder is written from the [AV1 specification](https://aomediacodec.github.io/av1-spec/). The
tables in `src/tables` are taken from it.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
