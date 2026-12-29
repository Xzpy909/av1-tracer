# Speed and size of the encoder

On x86-64, the encoder uses SSE4.1, AVX2 or AVX-512 for most of its work. It finds out which of these
the processor has while it runs, so this needs no special build. On other processors, the compiler
has to find vector instructions by itself. The results are always the same.

At the default speed, encoding takes about 1 second per megapixel for photos and videos on one
thread, and 2 for screenshots. Flat drawings and photos of the stars take about 3 times as long as
other photos, because they can have palettes.

## Compared with other encoders

Each row has our speed level that takes about as long as the other encoder, or less, and shows how
much smaller the files are with the same score. In this table, only SVT-AV1 at preset 8 is faster
than our fastest level, and only for large videos. All of them have one thread.

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photos and drawings (4:4:4): libaom, speed 6 | 4 | 0.83 times | -10.0 % | -12.8 % | -10.6 % |
| Photos and drawings (4:4:4): libaom, speed 5 | 1 | 0.85 times | -8.5 % | -12.4 % | -10.0 % |
| Photos and drawings (4:4:4): libaom, speed 3 | 0 | 0.52 times | -5.1 % | -9.3 % | -3.8 % |
| Photos and drawings (4:2:0): libaom, speed 6 | 4 | 0.83 times | -10.7 % | -11.3 % | -9.7 % |
| Photos and drawings (4:2:0): libaom, speed 5 | 1 | 0.94 times | -9.2 % | -10.3 % | -9.0 % |
| Photos and drawings (4:2:0): libaom, speed 3 | 0 | 0.59 times | -6.1 % | -6.5 % | -6.4 % |
| Former JPEG photos (4:4:4): libaom, speed 6 | 3 | 0.99 times | -9.6 % | -11.8 % | -6.3 % |
| Former JPEG photos (4:4:4): libaom, speed 5 | 2 | 0.36 times | -5.6 % | -8.2 % | -4.0 % |
| Screenshots (4:4:4): libaom, speed 6 | 6 | 0.97 times | -26.8 % | -27.2 % | -29.4 % |
| Screenshots (4:4:4): libaom, speed 5 | 2 | 0.84 times | -24.4 % | -25.2 % | -27.0 % |
| Screenshots (4:4:4): libaom, speed 3 | 0 | 0.60 times | -18.9 % | -20.0 % | -20.1 % |
| Small videos: SVT-AV1, preset 8 | 10 | 0.93 times | -11.9 % | -16.6 % | +14.3 % |
| Small videos: SVT-AV1, preset 6 | 9 | 0.86 times | -17.2 % | -20.9 % | +7.6 % |
| Small videos: SVT-AV1, preset 4 | 8 | 0.71 times | -15.0 % | -21.1 % | +9.5 % |
| Small videos: SVT-AV1, preset 2 | 3 | 0.87 times | -15.1 % | -22.4 % | +7.4 % |
| Small videos: libaom, speed 6 | 2 | 1.04 times | -25.1 % | -30.3 % | +1.0 % |
| Small videos: libaom, speed 4 | 2 | 0.44 times | -17.6 % | -22.0 % | +9.7 % |
| Large videos: SVT-AV1, preset 8 | 10 | 1.18 times | -27.3 % | -33.1 % | -7.0 % |
| Large videos: SVT-AV1, preset 6 | 9 | 1.04 times | -19.1 % | -25.4 % | +0.8 % |
| Large videos: SVT-AV1, preset 4 | 8 | 0.74 times | -14.6 % | -19.0 % | +5.7 % |

This is for 22 photos and drawings, 18 photos that were a JPEG file before and 10 screenshots, all
with 0.3 to 0.5 megapixels, 15 small videos with 65 frames and about 640x360 pixels, and 8 large
ones with 33 frames and up to 1920x1080 pixels. None of them were used while the encoder was
developed. Images have 8 bits per sample, and all encoders store the videos with 10. The times are
from a server with AVX-512. Without that, our encoder needs 3 to 4 % more. Of the videos, 6 small
and 3 large ones are scenes from films. They gain less than the others: compared with preset 6,
their files are 13 to 17 % smaller at speed 9 with the first two scores, and those of the others 19
to 31 %. For large videos that are not films, speed 9 takes 1.2 times as long as preset 6.

The others are libaom 3.15.3 and SVT-AV1 4.3.0. For images, libaom has the options `--allintra` and
`--tune=iq`, which make it much better there. With `--tune=ssimulacra2`, its photos are another 3 %
smaller at the same SSIMULACRA2 score, and about the same at the same Butteraugli score. For videos,
both have their usual settings. Their other settings for quality bring at most 2 % at the same
SSIMULACRA2 score and 3 % at the same Butteraugli score. Both have faster levels than ours. At speed
9, libaom takes half as long for photos as our speed 9 and a fifth of the time for screenshots, but
the files are 26 % larger and 3 times as large. For videos, SVT-AV1 at preset 10 takes half as long as
our speed 10, and its files are 1.5 to 2.6 times as large with the first two scores.

SSIMULACRA2 and Butteraugli (3-norm) measure how different pictures look to people, and PSNR measures
the mean squared error. People see errors in smooth areas better than in texture, so the encoder
spends more bits there, although this makes the squared error larger. The numbers are averages over a
range of qualities (BD-rate). Screenshots, comics and other images with text or repeated patterns gain
the most, because their blocks can have a palette, or be copied from another place in the image.

Other measures, which had no part in the development, judge the small videos like this:

| Compared with | Our speed | Same VMAF | Same PSNR-HVS | Same MS-SSIM | Same CIEDE2000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVT-AV1, preset 6 | 9 | +10.5 % | -9.5 % | -6.4 % | +0.8 % |
| SVT-AV1, preset 4 | 8 | +12.0 % | -8.7 % | -4.4 % | +5.9 % |
| libaom, speed 6 | 2 | -5.9 % | -16.3 % | -11.8 % | -4.7 % |

This is from every fifth frame. VMAF only counts up to 97, because it hardly changes above that.

Most photos were a JPEG file before. The encoder recognizes this, because most coefficients are zero
in their squares of 8x8 samples, and it keeps as many of these zeros as possible.

## Speed levels

Compared with the default speed, the other levels need this much time on one thread, and make files
with this size at the same quality:

| Speed | Photos and drawings | | Screenshots | | Videos | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.2 times | -2.9 % | 1.7 times | -1.6 % | 5.1 times | -3.4 % |
| 1 | 1.8 times | -2.0 % | 1.3 times | -0.8 % | 2.4 times | -2.4 % |
| 2 | 1 | | 1 | | 1 | |
| 3 | 0.59 times | +1.5 % | 0.75 times | +0.2 % | 0.74 times | +1.6 % |
| 4 | 0.40 times | +2.7 % | 0.60 times | +1.8 % | 0.59 times | +3.0 % |
| 5 | 0.27 times | +5.1 % | 0.42 times | +2.6 % | 0.46 times | +4.5 % |
| 6 | 0.21 times | +7.1 % | 0.34 times | +4.7 % | 0.34 times | +7.1 % |
| 7 | 0.18 times | +9.5 % | 0.26 times | +6.1 % | 0.28 times | +9.7 % |
| 8 | 0.13 times | +13.0 % | 0.23 times | +7.4 % | 0.18 times | +14.7 % |
| 9 | 0.12 times | +14.4 % | 0.21 times | +11.0 % | 0.14 times | +19.1 % |
| 10 | 0.11 times | +18.5 % | 0.20 times | +15.0 % | 0.10 times | +33.9 % |

The sizes are averages for the three scores from above, with the same images and the small videos.

The higher the quality is, the more there is to encode, but the less is worth trying. At the default
speed, all qualities take about the same time, except for 100. For the 20 photos, one thread of a
server needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.94 | 0.24 | 0.16 | 0.10 |
| 60 | 1.20 | 0.28 | 0.19 | 0.13 |
| 80 | 1.15 | 0.32 | 0.23 | 0.16 |
| 90 | 1.14 | 0.33 | 0.26 | 0.21 |
| 96 | 1.19 | 0.37 | 0.32 | 0.26 |
| 100 | 1.54 | 0.72 | 0.68 | 0.54 |

## Without any loss

Nothing gets lost with a quality of 100. At the default speed, the 20 photos are 5 % smaller then
than those from libaom at speed 6 without any loss, and 10 % smaller than PNG files. It takes 1.1
times as long as libaom. The 10 screenshots are 35 % smaller than those from libaom and 21 % smaller
than PNG files, and take 1.4 times as long as libaom. Lossless WebP is better at this: its files are
13 % smaller for the photos, and 54 % for the screenshots.

## HDR

PQ and HLG spread the light over the samples in another way than SDR. For the brighter half of its
light, SDR has 5 times as many values as for 1 to 2 nits. PQ has only twice as many for 500 to 1000
nits, so errors in bright areas are easier to see there. BT.2020 has room for rare colors, which
leaves fewer values for the usual ones. That is why the encoder gives bright areas and colors a
larger part of the data, and dark areas a smaller one. It goes by the transfer function, so the
colors of a video have to be set. The files are this much smaller than those of a version that treats
HDR like SDR, with the same score:

| | Same SSIMULACRA2 | Same Butteraugli | Same ColorVideoVDP | Same PSNR |
| --- | ---: | ---: | ---: | ---: |
| 18 scenes from films, PQ | -26 % | -19 % | -23 % | +9 % |
| 12 recordings of games and the desktop, PQ | -6 % | -7 % | -10 % | +9 % |
| 9 other videos, HLG | -15 % | -8 % | -16 % | +7 % |
| 16 pictures from films, PQ, 4:4:4 | -18 % | -15 % | -15 % | 0 % |
| The same pictures, 4:2:0 | -12 % | -11 % | -10 % | +1 % |

ColorVideoVDP was made for HDR. It says how different a whole clip looks on a screen with 1500 nits,
from three times its height. The first two scores get the light of each pixel. The clips have 33
frames with 640 pixels per row. They are encoded at speed 5, and the film scenes gain about as much
at speeds 2 and 9. 4 of the 39 clips need up to 6 % more data than before. 27 of them were also used
to find the right numbers. The 6 other scenes from films are 29, 25 and 35 % smaller, and the 6 other
recordings 4, 3 and 6 %. All this comes from scores, and nobody has looked at it on an HDR screen yet.

This is how the videos compare with those of other encoders. It is for the 12 clips in PQ that were
not used to find the right numbers. SVT-AV1 got the colors, and libaom also `--deltaq-mode=5`, which
is its mode for HDR:

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same ColorVideoVDP | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVT-AV1, preset 8 | 9 | 1.24 times | -27 % | -33 % | -34 % | +3 % |
| SVT-AV1, preset 6 | 9 | 0.79 times | -21 % | -25 % | -39 % | +12 % |
| SVT-AV1, preset 4 | 8 | 0.69 times | -17 % | -21 % | -37 % | +18 % |
| libaom, speed 4, for HDR | 2 | 0.41 times | -20 % | -25 % | -28 % | +17 % |

## Two passes for a bitrate

How far the video bitrate is from the wanted one, on average and at most, for 4 parts of two films with
a minute each and 12 with 10 seconds, at 640x264 or 640x272. The bitrates are 150, 400 and 1200 kb/s.

| Encoder | 1 minute | 10 seconds |
| --- | ---: | ---: |
| av1-tracer, speed 9 and 8 | 0.7 %, 2.5 % | 1.6 %, 8.0 % |
| x264, medium | 0.4 %, 1.1 % | 1.4 %, 3.8 % |
| SVT-AV1, preset 8 | 6.0 %, 14.2 % | 5.4 %, 16.1 % |

The other two ran through FFmpeg. The parts of the films were also used to develop this, and other
videos can be further off.

The first pass is the same for all speeds. On one thread, it makes speed 10 take 1.7 times as long as
with a single pass, speed 9 1.5 times, speed 8 1.4 times, speed 5 1.2 times, and speed 2 1.07 times.

All scenes get the same quantizer, so the size of a scene follows from what is in it. With 30 clips as
the scenes of a video, this was compared with larger steps for scenes that need a lot of data, like
x264 does in a similar way. The average SSIMULACRA2 score would be up to 1.9 points higher then, but the
five worst scenes would lose 5 to 9 points.
