# How to use av1-tracer

## Videos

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

Samples with 8 bits are bytes in the decoder. `rows_of_bytes` gives them as they are, without the copy
that `rows` needs for them.

`StreamReader` reads files that hold nothing but AV1: IVF, OBU and Annex B. For MP4, Matroska and
WebM, a demuxer gives the packets.

## Images

```rust
use av1_tracer::avif::{self, Animation, Pixels};

let image = avif::decode(&file)?;
match image.pixels {
    Pixels::U8(samples) => {
        // `image.channels` samples for each pixel. 1 is gray, 2 are gray and alpha, 3 are red,
        // green and blue, and 4 are these and alpha.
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

`avif::decode_with` takes `Options`. `max_pixels` is the largest size to accept. Larger images give
`DecodeError::TooLarge`, so that programs can tell them from files that are damaged or not supported.

Programs that show images most often need red, green, blue and alpha for each pixel. With `rgba`, all
images are like this:

```rust
use av1_tracer::avif::{self, Options};

let mut options = Options::default();
options.rgba = true;
let image = avif::decode_with(&file, &options)?;
```

This hardly takes longer than an image with three channels. To convert one later, a program has to go
through all of its memory again. For large photos, that takes almost as long as decoding them on four
threads.

Programs that open many images should use one `ImageDecoder` for all of them. It keeps its threads and
its memory for the next image, and new ones take time, above all on Windows:

```rust
use av1_tracer::avif::{ImageDecoder, Options};

let mut decoder = ImageDecoder::new(Options::default());
for file in &files {
    let image = decoder.decode(file)?;
    show(&image);
    decoder.reuse(image);
}
```

`reuse` gives back an image that nobody needs any longer, so that the next one can have its memory.
Without it, everything works as well, but large photos gain less.

## Encoding

An image needs its pixels as red, green and blue, with or without alpha, or as gray:

```rust
use av1_tracer::avif::{self, EncodeOptions, Image};

let image = Image::srgb(width, height, 4, samples);
let mut options = EncodeOptions::default();
options.quality = 70; // From 0 to 100, which loses nothing
options.exif = exif;
let file = avif::encode(&image, &options)?;
```

For other colors and for more than 8 bits, fill in the fields of `Image` yourself. The encoder uses
`color` too, because errors are easy to see in other places in HDR images (PQ and HLG). The options
also have XMP, the size of the color planes, and the number of bits to store. With 10 bits, photos
are about 5 % smaller at the same quality if this library decodes them, even if the image has only
8. Many other programs round such colors down, and lose most of that again.

With a quality of 100, decoders get exactly the same pixels, and the same transparency. This was
checked with libavif, dav1d, libaom, Chrome and Firefox. The file has planes for green, blue and red
then. Such photos are about twice as large as with a quality of 99, so 99 is the better choice if tiny
errors are fine.
If the image has more than 12 bits, or if the options ask for smaller color planes or fewer bits,
something still gets lost. `options.lossless` gives an error instead.

Noise needs a lot of data, so most of it gets lost with lower qualities. With `options.film_grain`,
the encoder measures it, and decoders add new noise that looks alike. With 100, it is about as strong
as in the image, and with 50 half as strong. This keeps skies, walls and skin from looking too
smooth, for about 150 bytes. Measures like SSIMULACRA2 compare single pixels, so they get worse with
it. That is why the default is 0.

### Gain maps for HDR screens

A file can hold a picture for normal screens and one for HDR screens. It stores the first one, and a
small map that tells how much brighter each place is in the other. Programs that do not know gain
maps show the normal picture. To make such a file, you need both versions with the same size:

```rust
use av1_tracer::avif::{self, EncodeOptions, GainMap, GainMapOptions, Image, Pixels};
use av1_tracer::ColorInfo;

let normal = Image::srgb(width, height, 3, samples);
let hdr = Image {
    bit_depth: 10,
    pixels: Pixels::U16(hdr_samples),
    color: ColorInfo::HDR, // BT.2020 with PQ
    ..normal.clone()
};
let mut options = EncodeOptions::default();
options.gain_map = Some(GainMap::new(&normal, &hdr, &GainMapOptions::default())?);
let file = avif::encode(&normal, &options)?;
```

The map has half the width and height, which adds about 5 to 20 % to the size of a photo.
`GainMapOptions` can change that. If you have a gain map from another file, fill in the fields of
`GainMap` yourself.

To show a file on an HDR screen, make the version for it:

```rust
let mut image = avif::decode(&file)?;
if let Some(gain_map) = avif::decode_gain_map(&file)? {
    // How much brighter than normal white the screen can be, as a power of two
    image = gain_map.apply(&image, 2.0)?;
}
```

Both versions can have an ICC profile, such as that of a camera. The result can have one too, so use
its `icc_profile` if there is one, and its `color` otherwise.

This was checked with libavif 1.4.2, which gives the same colors except for rounding, and with Chrome
159. Chrome showed the HDR version if the normal picture had 8 bits. If it had 10 bits, Chrome ignored
the map, also in files from libavif. So do not set `options.bit_depth` for such files, and use the
picture for normal screens as the base.

### JPEG photos

Photos from Android phones and iPhones often have a gain map already. `avif::jpeg` reads them with
everything that belongs to them:

```rust
use av1_tracer::avif::{self, jpeg, EncodeOptions, Options, Upsampling};

let info = jpeg::read_info(&photo)?;
let mut options = EncodeOptions::default();
options.layout = Some(info.layout);
options.gain_map = jpeg::decode_gain_map(&photo)?;
options.exif = jpeg::read_exif(&photo)?;
options.xmp = jpeg::read_xmp(&photo)?;
let mut settings = Options::default();
settings.upsampling = Upsampling::Nearest; // Keeps the color samples as they are
let file = avif::encode(&jpeg::decode_with(&photo, &settings)?, &options)?;
```

With a quality of 100, leave out the layout and the settings, because smaller color planes lose something.

The map keeps its size and its numbers. Only those from iPhones are changed, because they mean something
else there. The pixels are the same as with libjpeg, and already turned as the Exif data says. The Exif
data can hold the place where the photo was taken, so leave it out if nobody should know.

### Encoding videos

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

`packet.frame` is the frame that a decoder gets from the packet. Packets come at least 33 frames
later, because the encoder looks at what follows. `encoder.progress()` counts the frames that are
ready, and `packet.contents` tells how much data each of them needs. There is a key frame at the start
of each new scene, and at least every `settings.key_distance` frames.

Videos have at least 10 bits per sample. This makes them about 5 % smaller at the same quality, even
if the frames have only 8 bits, because less is lost by rounding. If a player needs 8 bits, set
`settings.bit_depth`. `Frame::with_bit_depth` converts single frames.

Screen recordings use the same tools as screenshots: palettes, and copies of repeated parts in key
frames. The encoder checks each frame for text and other sharp shapes, so there is nothing to set.
This makes them 1 to 21 % smaller at the same quality. If the check is ever wrong, set
`settings.screen_content`.

Cartoons and anime often show a drawing two or three times. Such frames are only stored once if they
look the same, and things that stay on the screen for longer get more data when they are new. Weak
lines get more data too, because they are easy to lose in dark areas. This works for all videos, so
there is nothing to set for it.

Noise needs a lot of data, so most of it gets lost. With `settings.film_grain`, the encoder measures
it, and decoders add new noise that looks alike. This brings back the look of dark scenes and old
films for about 1 KB in 12 seconds. The number is how much comes back, in percent, and 0 by default.
Measures like SSIMULACRA2 compare single samples, so they get worse with it.

### A bitrate

If the file should have a certain size, the encoder goes through the video twice. The first pass finds
out how much data the video needs, and the second one uses that:

```rust
use av1_tracer::{Encoder, FirstPass};

// 2000 kb/s at 24 frames per second
let mut first_pass = FirstPass::new(settings.clone(), 2_000_000, (24, 1))?;
for frame in read_frames() {
    first_pass.add(&frame)?;
}
let analysis = first_pass.finish()?;
let mut encoder = Encoder::with_analysis(settings, &analysis)?;
// Now encode the same frames again, as above.
```

The whole video gets about the same quality, so scenes with much detail and motion get more data than
others. `analysis.to_string()` and `parse` store the analysis in a file, and the second pass can have
another speed. How close it gets, and how long the first pass takes, is in
[Speed and size of the encoder](encoder-benchmarks.md).

With `av1enc`, this is `--bitrate`:

```text
av1enc --bitrate 2000 input.y4m output.ivf
```

A pipe can only be read once, so it needs two calls. `--stats` is a file for what the first one finds
out:

```text
ffmpeg -v error -i input.mp4 -strict -1 -f yuv4mpegpipe - | av1enc --pass 1 --bitrate 2000 --stats video.txt -
ffmpeg -v error -i input.mp4 -strict -1 -f yuv4mpegpipe - | av1enc --pass 2 --stats video.txt - output.ivf
```

### Zones

Parts of a video can look better or worse than the rest, for example the credits:

```rust
use av1_tracer::{Zone, ZoneQuality};

settings.zones = vec![
    Zone { first: 0, last: 239, quality: ZoneQuality::Percent(150) },
    Zone { first: 5000, last: 5999, quality: ZoneQuality::Quantizer(160) },
];
```

Both frames belong to the zone, and the first one of the video has the number 0. `Percent` is about how
much data the zone gets compared with what it would get otherwise. With a bitrate, the rest of the video
makes up for zones. If zones overlap, the last one counts. `av1enc` has the same syntax as x264, with
factors in place of percents:

```text
av1enc --zones 0,239,b=1.5/5000,5999,q=160 input.y4m output.ivf
```

### HDR videos

A video says with a few numbers what its colors mean. `Frame::new` gets them as a `ColorInfo`. Facts
about the screen that the video was made on, HDR10+ and Dolby Vision are in the settings:

```rust
use av1_tracer::{ChromaPosition, ColorInfo, ContentLight, DolbyVision, Hdr10Plus};

let color = ColorInfo {
    full_range: false,
    chroma_position: ChromaPosition::Colocated,
    ..ColorInfo::HDR // BT.2020 with PQ
};
let display = "G(0.265,0.69)B(0.15,0.06)R(0.68,0.32)WP(0.3127,0.329)L(1000,0.0001)";
settings.mastering_display = Some(display.parse()?);
settings.content_light = Some(ContentLight { max_pixel: 1000, max_frame_average: 400 });
settings.hdr10_plus = Some(Hdr10Plus::from_json(&json)?);
settings.dolby_vision = Some(DolbyVision::from_rpu(&rpu)?);
```

`hdr10plus_tool extract` and `dovi_tool extract-rpu` make the two files from another video. They have
an entry for each frame. If the new video is longer, the last entry counts for the rest. Nothing in
the Dolby Vision metadata is changed. AV1 has no second layer, so metadata with profile 7, which most
discs have, should become profile 8.1 first: `dovi_tool -m 2 extract-rpu`.

With `av1enc`:

```text
av1enc --primaries bt2020 --transfer pq --matrix bt2020nc --chroma topleft
       --master-display "G(0.265,0.69)B(0.15,0.06)R(0.68,0.32)WP(0.3127,0.329)L(1000,0.0001)"
       --max-cll 1000,400 --hdr10plus video.json --dolby-vision video.rpu input.y4m output.ivf
```

Always set the colors, because `.y4m` files do not have them. The names are those of FFmpeg, and the
numbers of ITU-T H.273 work too. The encoder needs them as well: with PQ and HLG, bright areas get
more data than otherwise, dark areas less, and color as much as people see of it there. Without the
right colors, films are about 45 % larger for the same quality, and other videos 10 to 15 %.

The metadata counts for `--bitrate`, and it stays with its frame if there are zones or two passes.
`mkvmerge` 79 or later turns the file into a Matroska file that says that it has Dolby Vision.

This was checked with FFmpeg and dav1d, which find the right metadata at each frame, but not on a TV.

## Speed

`EncoderSettings::speed` and `avif::EncodeOptions::speed` are numbers from 0 to 10. With 0, files get
as small as possible. Each step needs less time, and a bit more data for the same quality. The default
is 2. [Speed and size of the encoder](encoder-benchmarks.md#speed-levels) shows the difference.

## Threads

By default, there is one thread per CPU core. `Decoder::set_threads`, `avif::Options::threads`,
`EncoderSettings::threads` and `avif::EncodeOptions::threads` change that. The result does not depend
on it. Use 1 if your program already works on several files at once.

The decoder reads the data of one frame after the other, which limits how much the threads can do. It
can also read some packets ahead:

```rust
let mut decoder = Decoder::new();
decoder.set_delay(4);
for packet in StreamReader::new(&file)? {
    // These are the frames of the fourth packet before this one.
    show(decoder.decode(&packet?)?);
}
for frames in decoder.finish() {
    show(frames?);
}
```

The frames stay the same, but they come later, and so do errors. This also needs up to twice as much
memory, so it is off by default. About as many packets as there are threads are enough.
[On four threads](decoder-benchmarks.md#several-frames-at-once), most videos are decoded 1.1 to 1.4
times as fast, and up to 2.3 times at a high bitrate. Videos with tiles gain nothing. For `av1dec`, the
option is `--delay 4`.

The encoder works on several frames of a video at the same time, and on several rows of blocks in
each of them. So it can make use of many cores. With many threads, up to 64 frames are in work at
once, which needs more memory.

## Build settings

Link-time optimization makes the decoder and the encoder 1 to 4 % faster. The examples have it
already. Cargo takes such settings only from the program that it builds, so if you use the library,
add them to your own `Cargo.toml`:

```toml
[profile.release]
codegen-units = 1
lto = "fat"
```

Optimizing with a profile of test runs (PGO) brings only another 1 to 3 %. `target-cpu=native` makes
encoding 1 to 4 % faster with AVX-512, and does not help otherwise, because the library chooses between
vector instructions by itself.

Windows takes back a large block of memory as soon as nobody uses it, and the encoder needs many of
them again for the next frame. `av1enc` keeps them with the allocator in `examples/shared/memory.rs`,
which you can copy into your own program. At speed 9, this saves 6 % of the time if Linux is made to
handle memory like Windows. It was not measured on Windows itself.

## Smaller programs

Programs that only read pictures can leave out the code that predicts frames from others:

```toml
[dependencies]
av1-tracer = { git = "https://github.com/Xzpy909/av1-tracer", default-features = false }
```

Without the feature `video`, the library still reads AVIF images and key frames, and it encodes as
before. Frames that need others give `DecodeError::Unsupported`. They are in videos and animations,
and in the few AVIF images that have several layers.

On x86-64, most of the code is there four times: for AVX-512, AVX2, SSE4.1, and for processors with
none of them. If your program only has to run on newer processors, tell the compiler, and it leaves out
what is for older ones. This is a setting in `.cargo/config.toml` of your project:

```toml
[build]
rustflags = ["-C", "target-cpu=x86-64-v2"]
```

This is how much room the library takes in a program that only calls `avif::decode`:

| Settings | Processors | Size |
| --- | --- | ---: |
| The usual ones | All with 64 bits | 4.4 MB |
| Without `video` | All with 64 bits | 3.3 MB |
| Without `video`, `x86-64-v2` | With SSE4.1, from about 2011 on | 2.7 MB |
| Without `video`, `x86-64-v3` | With AVX2, most from 2015 on | 2.1 MB |

## Examples

The first one writes the frames of a video as raw samples, one plane after the other. The second
shows the size and format of a video, and the third turns an AVIF image into a PPM file, or a PAM
file if it has transparency. The last two encode: one turns a JPEG, PPM, PGM or PAM file into an AVIF image,
and the other makes a video from a `.y4m` file, which holds raw frames.

```
cargo run --release --example av1dec -- input.ivf output.yuv
cargo run --release --example av1info -- input.ivf
cargo run --release --example avif2ppm -- input.avif output.ppm
cargo run --release --example ppm2avif -- --quality 70 input.ppm output.avif
cargo run --release --example ppm2avif -- photo.jpg output.avif
cargo run --release --example ppm2avif -- --hdr hdr.ppm input.ppm output.avif
cargo run --release --example avif2ppm -- --headroom 2 input.avif hdr.ppm
cargo run --release --example av1enc -- --quantizer 60 --speed 4 input.y4m output.ivf
```

JPEG photos keep their gain map, unless there is `--no-gain-map`. With `--hdr`, the file gets a gain map
from a version for HDR screens, and `--headroom` uses one.

The programs that encode show how far they are, and how large the result is. With `--quiet`, there is
only one line at the end, and `--help` explains all options. Without a terminal, there are no colors and
no line that changes. A program that can show both gets them if it sets `AV1_TRACER_TERMINAL=1`.

All programs show their version with `--version`.
