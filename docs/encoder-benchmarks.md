# Speed and size of the encoder

On x86-64, the encoder uses SSE4.1, AVX2 or AVX-512 for most of its work. It finds out which of these
the processor has while it runs, so this needs no special build. On other processors, the compiler
has to find vector instructions by itself. The results are always the same.

At the default speed, encoding takes about 1 second per megapixel for photos on one thread, and 2
for videos and screenshots. Flat drawings and photos of the stars take about 3 times as long as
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

Speeds 8 and 9 are for videos that have to be ready soon. For 6 clips with 33 frames and 1920x1080
pixels, speed 8 takes 1.4 times as long as SVT-AV1 at preset 6. The files are 28 % smaller with the
same SSIMULACRA2 score, 29 % with the same Butteraugli score, and 11 % with the same PSNR. Speed 9
takes 2.1 times as long as preset 8, and its files are 40, 41 and 27 % smaller. For 8 clips with 0.1
to 0.23 megapixels, it is 1.1 and 1.4 times as long. The files are 21 and 23 % smaller with the same
SSIMULACRA2 score, 26 and 25 % with the same Butteraugli score, and 4 and 1 % larger with the same
PSNR. Parts of these clips were used while the encoder was developed.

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
| 0 | 6.0 times | -3.3 % | 1.9 times | -1.1 % | 4.4 times | -3.2 % |
| 1 | 2.5 times | -2.0 % | 1.6 times | -1.1 % | 2.2 times | -2.1 % |
| 2 | 1 | | 1 | | 1 | |
| 3 | 0.63 times | +1.5 % | 0.80 times | +0.6 % | 0.64 times | +2.4 % |
| 4 | 0.48 times | +2.5 % | 0.60 times | +1.9 % | 0.46 times | +4.8 % |
| 5 | 0.34 times | +4.5 % | 0.45 times | +3.9 % | 0.35 times | +6.2 % |
| 6 | 0.30 times | +6.0 % | 0.37 times | +5.4 % | 0.25 times | +8.8 % |
| 7 | 0.27 times | +6.9 % | 0.31 times | +6.5 % | 0.19 times | +12.3 % |
| 8 | 0.21 times | +9.0 % | 0.28 times | +8.0 % | 0.13 times | +15.7 % |
| 9 | 0.20 times | +9.6 % | 0.25 times | +10.3 % | 0.10 times | +20.9 % |

The sizes are averages for the three scores from above. The images are 9 other photos with 0.25 to
0.4 megapixels, at qualities from 60 to 90, and 12 other screenshots, at qualities from 40 to 90.
The videos are 13 other clips with 10 to 33 frames and 0.1 to 0.23 megapixels, at quantizers 60 and
130. These numbers are newer than those in the first table. Since then, the encoder has become
faster, and the files are about as large as before at the same quality. The default speed needs 0.78
times as long for videos, 0.73 times for screenshots, and 0.75 and 0.50 times for photos with a
quality of 60 and 80.

The higher the quality is, the more there is to encode, but the less is worth trying. At the default
speed, all qualities take about the same time, except for 100. For the same 9 photos, one thread of
a server needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.91 | 0.22 | 0.17 | 0.11 |
| 60 | 1.00 | 0.30 | 0.22 | 0.16 |
| 80 | 0.93 | 0.35 | 0.28 | 0.20 |
| 90 | 0.88 | 0.39 | 0.32 | 0.28 |
| 96 | 0.88 | 0.43 | 0.36 | 0.33 |
| 100 | 1.28 | 0.56 | 0.59 | 0.49 |

Nothing gets lost with a quality of 100. At the default speed, 7 of these photos are 2 % smaller
then than those from libaom at speed 6 without any loss, and 16 % smaller than PNG files. It takes
1.16 times as long as libaom. 8 screenshots are 29 % smaller than those from libaom and 27 % smaller
than PNG files, and take about 1.6 times as long as libaom. Lossless WebP is better at this: its files
are 14 % smaller for the photos, and 43 % for the screenshots. Some of these images were used while
the encoder was developed.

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

The first pass is the same for all speeds. On 4 threads, for 15 seconds with 1920x818 samples, it makes
speed 9 take 1.6 times as long as with a single pass, speed 8 1.5 times, and speed 5 1.2 times. With
speed 2 it is 1.06 times, measured with a small video.

All scenes get the same quantizer, so the size of a scene follows from what is in it. With 30 clips as
the scenes of a video, this was compared with larger steps for scenes that need a lot of data, like
x264 does in a similar way. The average SSIMULACRA2 score would be up to 1.9 points higher then, but the
five worst scenes would lose 5 to 9 points.
