# Speed and size of the encoder

On x86-64, the encoder uses SSE4.1, AVX2 or AVX-512 for most of its work. It finds out which of these
the processor has while it runs, so this needs no special build. On other processors, the compiler
has to find vector instructions by itself. The results are always the same.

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
