# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

- Anime is about 6 % smaller at the same quality, and up to 28 % in still scenes. Frames that repeat
  another one are only stored once, which also saves about 10 % of the time
- Videos need about 170 MB more memory in 1080p, because the encoder looks 16 frames further ahead
- Images can have film grain in place of lost noise too (`--grain`). With 100, it is about as strong
  as in the original
- Images keep more of the weak texture in dark parts at the same size, such as leaves in front of a
  dark wall. Videos do too, but gain less
- The colors of larger areas in images are more exact
- Two passes come closer to the bitrate if a short video starts with black frames
- Speed 10: videos take 30 to 40 % less time than with speed 9, and are 9 to 15 % larger
- The first of two passes for a bitrate takes 10 to 15 % less time
- Videos: 11 % less time at the default speed, 1 to 4 % smaller at the faster ones
- Screenshots and comics with much text are 1 to 2 % smaller, and look as good as before
- Photos that were a JPEG file before are 1 to 2 % smaller, and look as good as before
- Photos take 6 to 20 % less time, most of all at the fast speeds, and other images 2 to 7 % less
- HDR videos and images are about 15 % smaller at the same quality, if their colors are set (PQ or HLG)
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
