# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

- Breaking: gray AVIF images have one channel after decoding, or two with transparency. Before, they
  had the same value for red, green and blue. `Image::channels` tells which it is
- Breaking: images and frames that are larger than allowed give `DecodeError::TooLarge`, no longer
  `DecodeError::Unsupported`
- AVIF images are decoded 1.3 to 1.6 times as fast on one thread. On four threads, light pages of
  comics are up to 2.8 times as fast. Photos with 24 to 50 megapixels are about 1.5 times as fast
  there, or 1.9 times if they are rotated, and twice as fast if they are a grid of smaller images.
  They need 35 to 60 % less memory
- Programs that open many images can use one `avif::ImageDecoder` for all of them, which keeps its
  threads and its memory. On Windows with four threads, light pages of comics take 17 % less time with
  it, and large photos 5 %
- With `avif::Options::rgba`, all images have four channels: red, green, blue and alpha. Graphics cards
  need them like this. To convert a large photo later takes almost as long as decoding it on four
  threads
- Videos are decoded up to 1.1 times as fast, and those with a very high bitrate 1.15 times
- Programs that only read pictures can leave out the feature `video`, and are
  [smaller](docs/usage.md#smaller-programs) then. With that and other changes, this library takes
  about half as much room in them
- Videos lose more of the noise that would cost data again in the next frames. Frames that others depend
  on are mixed with up to 16 frames before and after them, and with more where nothing moves. At the
  same quality, videos are about 3 % smaller, and noisy ones 5 to 18 %. Encoding them takes about 3 %
  longer, and 7 % at speeds 8 and 9
- Scenes with a fade are about 3 % smaller at the same quality
- More of the data of a video goes where many later frames can use it, and to small parts that move, like
  a mouth. At the same quality, videos are about 1 % smaller, and dark scenes of anime up to 8 %. With
  the same quantizer, files are about 5 % larger than before, and have a higher quality
- On ARM processors with 64 bits, such as those in newer Macs, decoding videos is about 1.8 times as
  fast on one thread and 1.4 times on four. Encoding them is 1.7 to 1.9 times as fast
- Large images with printed dots (screentone) are encoded about twice as fast on four threads, and 1.3
  times on one. The files stay the same
- Images with 3 megapixels or more get one tile for each 1.5 megapixels, from a quality of 50 on.
  Several threads can read them at the same time then: a photo with 6 megapixels is decoded 2.3 times
  as fast on four threads, in other programs too. At the same quality, files are up to 0.1 % larger,
  and 0.4 % at a quality of 50

## 0.4.0 "Golden" (2027-01-01)

- Videos keep more weak lines in dark areas, like the folds of a black coat. Anime gains the most
- Scenes with a fade are about 10 % smaller at the same quality, and up to 44 % if nothing moves
- Large areas of videos where not much happens can be one block of 128x128 samples. Dark and flat
  scenes gain the most. At the same quality, videos are about 5 % smaller at the default speed and 13 %
  at speeds 8 to 10. Encoding them takes about 15 % longer, and more memory
- Single frames no longer get blocks in the colors of faces, or lose thin lines, where only noise
  should be removed. This was easiest to see in dark scenes. Videos are also 2 to 3 % smaller at the
  same quality
- HDR videos from films are about 13 % smaller at the same quality, and up to 30 %, if their colors are
  set (PQ or HLG). Recorded games and other videos gain about 3 %. With the same quantizer, files are
  smaller than before and have a slightly lower quality
- Cuts between dark or blurred scenes are found too, so there are no blocks in the first frames after
  them
- Videos in which the camera moves fast are smaller at the same quality: some anime scenes by 5 %, a
  game that scrolls by 29 %. Encoding videos also takes 3 to 5 % less time
- Decoding videos is about 1.6 times as fast, on one thread and on four
- Photos are decoded about 1.5 times as fast on one thread, and 1.75 times on several. They are drawn
  while the rest is still being read
- The decoder can read several frames at once (`Decoder::set_delay`, and `--delay` in `av1dec`). On four
  threads, most videos are decoded 1.1 to 1.4 times as fast with it, and up to 2.3 times at a high
  bitrate. Frames and errors come a few packets later then, so this is off by default

## 0.3.0 "Atsuko" (2026-12-30)

- Anime is about 6 % smaller at the same quality, and up to 28 % in still scenes. Frames that repeat
  another one are only stored once, which also saves about 10 % of the time
- HDR videos and images are about 15 % smaller at the same quality, if their colors are set (PQ or HLG)
- Images can have film grain in place of lost noise too (`--grain`). With 100, it is about as strong
  as in the original
- Images keep more of the weak texture in dark parts at the same size, such as leaves in front of a
  dark wall. Videos do too, but gain less
- The colors of larger areas in images are more exact
- Speed 10, mostly for videos: at the same quality, they take about 30 % less time than with speed 9,
  and are 8 to 18 % larger
- Videos take 11 % less time at the default speed, and are about 1 % larger at the same quality. At
  speed 9, they are 3 to 6 % smaller
- Videos need about 170 MB more memory in 1080p, because the encoder looks 16 frames further ahead
- The first of two passes for a bitrate takes 10 to 15 % less time, and both come closer to the
  bitrate if a short video starts with black frames
- Photos take 4 to 17 % less time, most of all at the fast speeds, and screenshots 3 to 6 % less
- Screenshots and comics with much text are about 2 % smaller at the same quality, and photos that
  were a JPEG file before up to 1 %
- Decoding videos takes about 3 % less time on one thread, and should take 10 % less on ARM processors

## 0.2.0 "Power Creep" (2026-12-28)

The first version with a number of its own. All builds before it say 0.1.0, so only the commit tells
them apart. New since the encoder got speed levels:

- Speeds 8 and 9 for the encoder, so the range is 0 to 9
- Two passes for a bitrate (`--bitrate`, `--pass`, `--stats`), and zones (`--zones`)
- Film grain in place of lost noise (`--grain`)
- Palettes and copies for screen recordings, found automatically
- HDR10, HDR10+ and Dolby Vision metadata in videos
- Gain maps for HDR screens in AVIF images, also from JPEG photos
- AVIF images without any loss with a quality of 100. Before, that was only the best lossy quality.
- AVIF files with overlays, nested grids and other rare parts can be opened
- `av1enc` and `ppm2avif` show progress and a summary, and have `--quiet`, `--help` and `--version`
- `av1dec`, `av1info` and `avif2ppm` have `--version`
- Each version has a codename, which all programs show next to the number
- `NOTICE` says whom to give credit if you pass on av1-tracer
- Programs for Windows, Linux and macOS to download with each version
- `Plane::rows_of_bytes` gives the samples of decoded videos with 8 bits as bytes
- Faster decoding of videos, most of all with 8 bits, which also need less memory
- Faster encoding of videos and images
- Slightly smaller photos and videos that look the same
- `av1enc` and `av1dec` keep memory for the next frame, which should save 6 to 8 % of the time on Windows
