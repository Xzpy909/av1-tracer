<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/av1-tracer-logo-dark.svg">
    <img src="assets/av1-tracer-logo-light.svg" alt="av1-tracer" width="480">
  </picture>
</p>

# av1-tracer

An AV1 video and AVIF image decoder and encoder in pure Rust, with no dependencies. Unsafe code is
only used for vector instructions, in `src/simd`, and in one place for threads.

## Status

In development. What works:

- Reading IVF, OBU and Annex B files
- Decoding key frames and inter frames with 8, 10 or 12 bits, in all chroma layouts
- Deblocking, CDEF, super-resolution, loop restoration and film grain
- Videos with layers for several sizes or frame rates
- AVIF images as RGB with 8, 10 or 12 bits, with transparency, ICC profile, Exif and XMP. They can
  consist of tiles or layers, and can be rotated, flipped and cropped.
- Animated AVIF images

Every pixel is the same as with dav1d in 125 test videos from the libaom project, and in 139 more
streams made for this project. Damaged files give errors, and never a panic.

Of the 236 sample files that come with the AVIF specification and libavif, 233 are decoded right.
They are compared with libavif, which rounds colors a bit differently, and with an exact calculation.
The other three give errors: two of them in libavif too, and the third is damaged on purpose.

Not supported:

- Large scale tile decoding, a special mode of AV1 for light field pictures
- AVIF images that are put together from others in other ways than a grid, and gain maps for HDR
  screens. If a file has a gain map, you get the normal image.
- Colors with constant luminance, which hardly any file uses

The encoder makes AVIF images and videos with 8, 10 and 12 bits, in all chroma layouts. dav1d and
libaom decode its videos to exactly the frames that it expects, and libavif reads its images with
everything in them. If all encoders get about the same time, videos with the same SSIMULACRA2 score
are 5 to 10 % smaller than those from SVT-AV1 and libaom, photos are 2 to 7 % smaller than those
from libaom with `tune=iq`, and screenshots 12 to 18 %. Videos with the same PSNR are larger, see
[Speed and size](#speed-and-size).

## Use

### Videos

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

With several threads, `decode` can return frames whose samples are still in the works. Looking at a
row waits for it. It is fastest to decode about 8 packets ahead before you look at the first frame,
because then the threads always have enough to do. The example `av1dec` does this.

`StreamReader` reads files that hold nothing but AV1: IVF, OBU and Annex B. For MP4, Matroska and
WebM, a demuxer gives the packets.

### Images

```rust
use av1_tracer::avif::{self, Animation, Pixels};

let image = avif::decode(&file)?;
match image.pixels {
    Pixels::U8(samples) => {
        // `image.channels` samples for each pixel: red, green, blue, and alpha if there is some
    }
    Pixels::U16(samples) => {
        // The same for images with 10 or 12 bits, see `image.bit_depth`
    }
}

for frame in Animation::open(&file)?.frames() {
    let frame = frame?;
    // Show `frame.image` for `frame.duration`.
}
```

`avif::read_info` gives the size and format without decoding, and `avif::read_exif` and
`avif::read_xmp` give the metadata. The colors stay as they are in the file. `image.color` and
`image.icc_profile` tell what they mean.

### Encoding

An image needs its pixels as red, green and blue, with or without alpha, or as gray:

```rust
use av1_tracer::avif::{self, EncodeOptions, Image};

let image = Image::srgb(width, height, 4, samples);
let mut options = EncodeOptions::default();
options.quality = 70; // From 0 to 100, which loses nothing
options.exif = exif;
let file = avif::encode(&image, &options)?;
```

For other colors and for more than 8 bits, fill in the fields of `Image` yourself. The options also
have XMP, the size of the color planes, and the number of bits to store. With 10 bits, photos are
about 5 % smaller at the same quality if this library decodes them, even if the image has only 8.
Many other programs round such colors down, and lose most of that again.

With a quality of 100, decoders get exactly the same pixels, and the same transparency. This was
checked with libavif, dav1d and Chrome. The file has planes for green, blue and red then. Such photos
are about twice as large as with a quality of 99, so 99 is the better choice if tiny errors are fine.
If the image has more than 12 bits, or if the options ask for smaller color planes or fewer bits,
something still gets lost. `options.lossless` gives an error instead.

A video needs frames that consist of planes:

```rust
use av1_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame, IvfWriter};

let mut settings = EncoderSettings::default();
settings.quantizer = 60; // From 1 to 255. Smaller numbers look better and need more data.
let mut encoder = Encoder::new(settings)?;
let mut writer = IvfWriter::new(file, 1920, 1080, (24, 1))?;
for [y, u, v] in pictures {
    let layout = ChromaLayout::Yuv420;
    let frame = Frame::new(1920, 1080, 8, layout, ColorInfo::default(), &[&y, &u, &v])?;
    for packet in encoder.encode(&frame)? {
        writer.write(&packet.data)?;
    }
}
for packet in encoder.finish()? {
    writer.write(&packet.data)?;
}
writer.finish()?;
```

`packet.frame` is the frame that a decoder gets from the packet. Most packets come some frames later,
because the encoder looks at what follows. `encoder.progress()` counts the frames that are ready, and
`packet.contents` tells how much data each of them needs. There is a key frame at the start of each new scene, and
at least every `settings.key_distance` frames.

Videos have at least 10 bits per sample. This makes them about 5 % smaller at the same quality, even
if the frames have only 8 bits, because less is lost by rounding. If a player needs 8 bits, set
`settings.bit_depth`. `Frame::with_bit_depth` converts single frames.

Screen recordings use the same tools as screenshots: palettes, and copies of repeated parts in key
frames. The encoder checks each frame for text and other sharp shapes, so there is nothing to set.
This makes them 1 to 21 % smaller at the same quality. If the check is ever wrong, set
`settings.screen_content`.

Noise needs a lot of data, so most of it gets lost. With `settings.film_grain`, the encoder measures
it, and decoders add new noise that looks alike. This brings back the look of dark scenes and old
films for about 1 KB in 12 seconds. The number is how much comes back, in percent, and 0 by default.
Measures like SSIMULACRA2 compare single samples, so they get worse with it.

### Speed

`EncoderSettings::speed` and `avif::EncodeOptions::speed` are numbers from 0 to 9. With 0, files get
as small as possible. Each step needs less time, and a bit more data for the same quality. The default
is 2. The last tables in [Speed and size](#speed-and-size) show the difference.

### Threads

By default, there is one thread per CPU core. `Decoder::set_threads`, `avif::Options::threads`,
`EncoderSettings::threads` and `avif::EncodeOptions::threads` change that. The result does not depend
on it. Use 1 if your program already works on several files at once.

The encoder works on several frames of a video at the same time, and on several rows of blocks in
each of them. So it can make use of many cores. With many threads, up to 64 frames are in work at
once, which needs more memory.

### Build settings

Link-time optimization makes the decoder and the encoder 1 to 4 % faster. The examples have it
already. Cargo takes such settings only from the program that it builds, so if you use the library,
add them to your own `Cargo.toml`:

```toml
[profile.release]
codegen-units = 1
lto = "fat"
```

Optimizing with a profile of test runs (PGO) brings only another 1 to 3 %. `target-cpu=native` does
not help, because the library chooses between vector instructions by itself.

### Examples

The first one writes the frames of a video as raw samples, one plane after the other. The second
shows the size and format of a video, and the third turns an AVIF image into a PPM file, or a PAM
file if it has transparency. The last two encode: one turns a PPM, PGM or PAM file into an AVIF image,
and the other makes a video from a `.y4m` file, which holds raw frames.

```
cargo run --release --example av1dec -- input.ivf output.yuv
cargo run --release --example av1info -- input.ivf
cargo run --release --example avif2ppm -- input.avif output.ppm
cargo run --release --example ppm2avif -- --quality 70 input.ppm output.avif
cargo run --release --example av1enc -- --quantizer 60 --speed 4 input.y4m output.ivf
```

The programs that encode show how far they are, and how large the result is. With `--quiet`, there is
only one line at the end, and `--help` explains all options. Without a terminal, there are no colors and
no line that changes. A program that can show both gets them if it sets `AV1_TRACER_TERMINAL=1`.

## Speed and size

Decoding 1920x1080 videos on a desktop computer, in frames per second:

| Video | 1 thread | 4 threads | All cores |
| --- | ---: | ---: | ---: |
| SVT-AV1, 8 bits | 137 | 302 | 565 |
| SVT-AV1, 10 bits, film grain | 61 | 148 | 466 |
| libaom, 8 bits, a lot of noise | 116 | 253 | 441 |
| libaom, 10 bits, tiles | 167 | 336 | 518 |

dav1d, which has a lot of hand-written assembly, decodes the same videos with 250 to 650 frames per
second on one thread, and 680 to 1040 on all cores.

An AVIF photo with 12 megapixels takes about 0.1 seconds. Reading the data of an image or a frame
takes one thread, and the others work on the samples. Images that consist of tiles are read with
several threads.

On x86-64, the decoder and the encoder use SSE4.1, AVX2 or AVX-512 for most of their work. They find
out which of these the processor has while they run, so this needs no special build. On other
processors, the compiler has to find vector instructions by itself. The results are always the same.

At the default speed, encoding takes about 1 second per megapixel for photos on one thread, 2 for
videos, and 3 for screenshots. Flat drawings and photos of the stars take about 3 times as long as
other photos, because they can have palettes. The table compares the encoder with others, which also
have one thread. Each row has the speed level that takes about as long, or less, and shows how much
smaller the files are with the same score. It is for 14 photos and drawings, 4 screenshots and 9
clips that were not used while the encoder was developed. The clips have 65 frames with about
640x270 pixels, and all encoders store them with 10 bits per sample. Images have 8.

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photos and drawings (4:4:4): libaom, speed 6 | 5 | 0.79 times | -6.2 % | -11.3 % | -7.6 % |
| Photos and drawings (4:4:4): libaom, speed 5 | 1 | 1.0 times | -5.5 % | -11.5 % | -8.3 % |
| Photos and drawings (4:4:4): libaom, speed 3 | 0 | 0.71 times | -2.4 % | -8.9 % | -3.5 % |
| Photos and drawings (4:4:4): libaom, speed 0 | 0 | 0.21 times | -1.5 % | -7.8 % | -2.0 % |
| Photos and drawings (4:2:0): libaom, speed 6 | 5 | 0.78 times | -7.0 % | -10.8 % | -8.8 % |
| Photos and drawings (4:2:0): libaom, speed 5 | 1 | 1.1 times | -6.3 % | -10.8 % | -8.5 % |
| Photos and drawings (4:2:0): libaom, speed 3 | 0 | 0.80 times | -3.6 % | -7.6 % | -5.2 % |
| Screenshots (4:4:4): libaom, speed 6 | 7 | 0.90 times | -15.3 % | -13.3 % | -17.3 % |
| Screenshots (4:4:4): libaom, speed 5 | 2 | 0.97 times | -18.4 % | -21.6 % | -19.2 % |
| Screenshots (4:4:4): libaom, speed 3 | 0 | 0.57 times | -12.3 % | -11.9 % | -10.5 % |
| Videos: libaom, speed 4 | 2 | 0.93 times | -10.0 % | -8.8 % | +7.4 % |
| Videos: libaom, speed 3 | 2 | 0.63 times | -7.6 % | -7.6 % | +11.2 % |
| Videos: libaom, speed 2 | 1 | 0.54 times | -7.5 % | -7.8 % | +12.8 % |
| Videos: SVT-AV1, preset 2 | 4 | 1.0 times | -4.8 % | -9.0 % | +13.1 % |
| Videos: SVT-AV1, preset 0 | 1 | 0.86 times | -5.1 % | -9.2 % | +13.7 % |

These are libaom 3.15.3 and SVT-AV1 4.3.0. For images, libaom has the options `--allintra` and
`--tune=iq`, which make it much better there. With `--tune=ssimulacra2`, its photos are another 3 %
smaller at the same SSIMULACRA2 score, and about the same at the same Butteraugli score. For videos,
both have their usual settings. Other tunings bring them at most 1 % at the same SSIMULACRA2 score
and 3 % at the same Butteraugli score.

SSIMULACRA2 and Butteraugli (3-norm) measure how different pictures look to people, and PSNR measures
the mean squared error. People see errors in smooth areas better than in texture, so the encoder
spends more bits there, although this makes the squared error larger. The numbers are averages over a
range of qualities (BD-rate). Screenshots, comics and other images with text or repeated patterns gain
the most, because their blocks can have a palette, or be copied from another place in the image.

Other measures judge the videos differently. At the default speed, they are 3 % smaller than those
from libaom at speed 4 with the same PSNR-HVS, 4 % with the same CIEDE2000, and as large with the
same MS-SSIM, but 10 % larger with the same VMAF. Compared with libaom at speed 3, which needs more
time, they are 2 % larger with the same MS-SSIM and 16 % with the same VMAF.

Larger videos gain about as much. With the same speed levels as in the table, four clips with
1280x534 to 1920x800 pixels are 11 % smaller than those from libaom at speed 4, and 6 % smaller than
those from SVT-AV1 at preset 2, if they have the same SSIMULACRA2 score. This takes about three
quarters of the time. With the same PSNR, they are 13 and 16 % larger. Smaller versions of three of
these clips were used while the encoder was developed.

Speeds 8 and 9 are for videos that have to be ready soon. For 8 clips with 33 frames and 0.1 to 0.23
megapixels, speed 8 takes 1.1 times as long as SVT-AV1 at preset 6. The files are 21 % smaller with
the same SSIMULACRA2 score and 26 % with the same Butteraugli score, but 4 % larger with the same
PSNR. Speed 9 takes 1.4 times as long as preset 8. Its files are 23 and 25 % smaller, and 1 % larger
with the same PSNR. These clips were used while the encoder was developed.

Most photos were a JPEG file before. The encoder recognizes this, because most coefficients are zero
in their squares of 8x8 samples, and it keeps as many of these zeros as possible. 9 photos that had
been saved as a JPEG with quality 75 to 92 are smaller than those from libaom at speed 5, and take
0.29 times as long at the default speed. They need 4 % less with the same SSIMULACRA2 score, 6 % with
the same Butteraugli score and 5 % with the same PSNR. At speed 5, it is 6, 10 and 5 % less than from
libaom at speed 6, in half the time. The qualities were from 60 to 98, and the photos were not used
while the encoder was developed.

Compared with the default speed, the other levels need this much time on one thread, and make files
with this size at the same quality:

| Speed | Photos | | Screenshots | | Videos | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 5.0 times | -2.8 % | 1.5 times | -1.0 % | 3.9 times | -3.5 % |
| 1 | 2.2 times | -1.7 % | 1.2 times | -1.0 % | 2.0 times | -2.1 % |
| 2 | 1 | | 1 | | 1 | |
| 3 | 0.60 times | +1.3 % | 0.81 times | +0.6 % | 0.66 times | +2.0 % |
| 4 | 0.50 times | +1.9 % | 0.62 times | +1.9 % | 0.47 times | +4.0 % |
| 5 | 0.31 times | +4.0 % | 0.41 times | +4.1 % | 0.35 times | +6.1 % |
| 6 | 0.25 times | +6.1 % | 0.28 times | +9.7 % | 0.25 times | +9.0 % |
| 7 | 0.23 times | +7.4 % | 0.21 times | +11.0 % | 0.20 times | +12.4 % |
| 8 | 0.18 times | +10.0 % | 0.21 times | +12.4 % | 0.13 times | +15.4 % |
| 9 | 0.16 times | +10.4 % | 0.20 times | +12.4 % | 0.10 times | +20.7 % |

The sizes are averages for the three scores from above. The images are 9 other photos with 0.25 to
0.4 megapixels, at qualities from 60 to 90, and 12 other screenshots, at qualities from 40 to 90. The
videos are 13 other clips with 10 to 33 frames and 0.1 to 0.23 megapixels, at quantizers 60 and 130.
These numbers are newer than those in the first table. Since then, the encoder has become faster,
and the files are about as large as before at the same quality. The default speed needs 0.78 times as
long for videos, 0.89 times for screenshots, and 0.90, 0.61 and 0.32 times for photos with a quality
of 60, 80 and 100.

The higher the quality is, the more there is to encode. For the same 9 photos, one thread of a server
needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.82 | 0.27 | 0.19 | 0.12 |
| 60 | 1.19 | 0.36 | 0.24 | 0.16 |
| 80 | 1.25 | 0.43 | 0.30 | 0.21 |
| 90 | 1.27 | 0.47 | 0.34 | 0.28 |
| 96 | 1.35 | 0.50 | 0.40 | 0.34 |
| 100 | 1.45 | 0.66 | 0.64 | 0.50 |

Nothing gets lost with a quality of 100. This was measured later than the others, on 7 of the
photos, as a ratio to an earlier version of the encoder. At the default speed, these photos are 2 %
smaller then than those from libaom at speed 6 without any loss, and 16 % smaller than PNG files. It
takes 1.16 times as long as libaom. 8 screenshots are 7 % smaller than those from libaom, and take
0.88 times as long. Lossless WebP is better at this: its files are 14 % smaller for the photos, and
less than half as large for the screenshots. Some of these images were used while the encoder was
developed.

## Tests

`cargo test` decodes the small videos and images in `tests/data`, and damaged versions of them. The
videos show pictures that FFmpeg generates, and the images show one that the tests calculate.
`cargo test -- --ignored` encodes more videos and compares every
pixel with dav1d. It needs an `ffmpeg` with libdav1d, libaom and SVT-AV1. Both also check that our
own encoder and the decoders get the same frames.

## Origin

The code is written from the [AV1 specification](https://aomediacodec.github.io/av1-spec/). The
tables in `src/tables` are taken from it. The part for images follows the
[AVIF specification](https://aomediacodec.github.io/av1-avif/).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.
