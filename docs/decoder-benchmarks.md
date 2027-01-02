# Speed of the decoder

On one thread, dav1d is 1.09 times as fast as av1-tracer. On four threads, av1-tracer is 1.05 to 1.1
times as fast as dav1d with its default settings. These are the
[latest numbers](#making-the-samples), from January 2027. On [ARM processors](#on-arm-processors),
dav1d is 1.12 times as fast on one thread, and there is hardly a difference on four. The same goes for
[large photos](#large-photos), where av1-tracer also makes RGB in that time.

The comparison of five decoders below is older than most changes to av1-tracer. In December 2026,
dav1d was 1.95 times as fast on one thread, and 1.64 times on four. rav1d, which is dav1d translated
to Rust with the same assembly, was close behind it. On one thread, av1-tracer was on average about as
fast as libaom, and a bit faster than libgav1. On four threads, it was faster than both, except for
videos with tiles. What has changed since then follows after it: for
[several threads](#several-threads-since-then), and for [every thread](#every-thread-since-then).

All five decoders give exactly the same samples for all of these videos.

## Comparison with other decoders

Frames per second on one thread:

| Video | av1-tracer | dav1d | rav1d | libaom | libgav1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseball at night, 8 bits | 55 | 124 | 115 | 62 | 80 |
| Animated graphics, 8 bits | 34 | 69 | 61 | 38 | 48 |
| Strategy game, 4 tiles, 8 bits | 51 | 95 | 91 | 55 | 68 |
| Baseball at night (av1-tracer file), 10 bits | 52 | 91 | 77 | 49 | 44 |
| HDR, 10 bits | 77 | 156 | 123 | 71 | 55 |
| Café, film grain, 10 bits | 31 | 64 | 57 | 27 | 17.2 |
| Forest floor, a lot of detail, 10 bits | 22 | 38 | 35 | 21 | 17.3 |
| Sports, 3840x2160, 10 bits | 9.4 | 16.0 | 14.0 | 8.6 | 6.6 |
| **Speed compared with av1-tracer** | **1** | **1.95 times** | **1.72 times** | **1.00 times** | **0.90 times** |

On four threads:

| Video | av1-tracer | dav1d | rav1d | libaom | libgav1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseball at night, 8 bits | 113 | 183 | 181 | 96 | 79 |
| Animated graphics, 8 bits | 66 | 110 | 103 | 61 | 47 |
| Strategy game, 4 tiles, 8 bits | 78 | 303 | 279 | 143 | 147 |
| Baseball at night (av1-tracer file), 10 bits | 120 | 143 | 146 | 83 | 80 |
| HDR, 10 bits | 175 | 232 | 238 | 106 | 101 |
| Café, film grain, 10 bits | 76 | 121 | 107 | 39 | 39 |
| Forest floor, a lot of detail, 10 bits | 32 | 42 | 44 | 30 | 21 |
| Sports, 3840x2160, 10 bits | 17.5 | 26 | 27 | 15.0 | 12.8 |
| **Speed compared with av1-tracer** | **1** | **1.64 times** | **1.61 times** | **0.84 times** | **0.73 times** |

The last row is the geometric mean over the videos. More than 1 means faster than av1-tracer.

What stands out:

- **Tiles:** The largest gap is the video with 4 tiles. On four threads, dav1d becomes 3.2 times as
  fast there, but av1-tracer only 1.5 times, because it reads the data of a frame on one thread. Even
  libaom and libgav1 are almost twice as fast as av1-tracer in this case.
- **10 bits and film grain:** av1-tracer is ahead of libaom and libgav1 in all of these videos.
- **Assembly:** More than half of dav1d's speed comes from hand-written assembly. Built without it,
  dav1d has only 0.77 times the speed of av1-tracer on one thread.
- **AVX-512:** It makes hardly any difference on this processor. If all of them use only AVX2, as on
  most desktop computers, dav1d is 1.91 times as fast on one thread, and rav1d 1.72 times.

## How this was measured

On a cloud server with 4 cores of an Intel Xeon with 2.1 GHz and AVX-512, in December 2026. Each
number is the median of 5 runs, or of 3 for those without assembly and without AVX-512. Only one
decoder ran at a time, in random order. The time is that of the whole program, including the start
and reading the file, but without writing the frames. Such servers are not quite steady: five of six
runs were within 10 % of the median, but the worst one was 68 % off. So differences of a few percent
mean nothing. libgav1 was measured right after the others, together with av1-tracer again, and its
last row compares with these runs.

| Decoder | Version | Build | Vector instructions |
| --- | --- | --- | --- |
| av1-tracer | 0.1.0, commit 67f8d64 | rustc 1.100.1, release profile of this repository | up to AVX-512, no assembly |
| dav1d | 1.5.5 | GCC 13.3, meson `--buildtype release` | assembly up to AVX-512 |
| rav1d | 1.1.0 | rustc nightly 2025-05-01, its release profile, with the program of dav1d | assembly up to AVX-512 |
| libaom | 3.15.3 | GCC 13.3, CMake `Release` | intrinsics and assembly, chosen by libaom |
| libgav1 | 0.20.0 | GCC 13.3, CMake `Release`, as C++17 | intrinsics up to AVX2 |

The commands, with 1 or 4 threads:

```
av1dec --threads 4 video.ivf
dav1d -q -i video.ivf --threads 4 --muxer null -o /dev/null
aomdec --threads=4 --row-mt=1 --noblit video.ivf
gav1_decode --threads 4 video.ivf
```

libgav1 also has `--frame_parallel`. In a short test, it made two videos at most 7 % faster and two
others 25 to 45 % slower, so it is off.

The videos are the first 120 frames of clips from the public YouTube UGC dataset, or 60 frames for
the one with 3840x2160 pixels. The others have 1920x1080. They were encoded for this test, with
SVT-AV1 1.7.0 at preset 6 or 7, libaom 3.15.3 at speed 6 and av1-tracer at speed 7. For the check, all
samples were written, with film grain, and their MD5 sums compared.

| Video | Encoder | Bits | Mbit/s |
| --- | --- | ---: | ---: |
| Baseball at night | SVT-AV1 | 8 | 3.9 |
| Animated graphics | libaom | 8 | 4.9 |
| Strategy game, 4 tiles | libaom | 8 | 11.3 |
| Baseball at night | av1-tracer | 10 | 3.8 |
| HDR | SVT-AV1 | 10 | 4.6 |
| Café, film grain | SVT-AV1 | 10 | 3.8 |
| Forest floor, a lot of detail | SVT-AV1 | 10 | 30.9 |
| Sports, 3840x2160 | SVT-AV1 | 10 | 44 |

## Several threads since then

Two changes from December 2026 make better use of several threads. The tiles of a frame are now read
at the same time. And the thread that reads the video goes on for longer before it helps the others,
so that they do not run out of work later. This is the time on four threads of the same kind of
server, as the median of 5 runs, or 9 for photos. The videos are not the ones from above.

| Video or photo | Before | After | Speed |
| --- | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 1109 ms | 848 ms | 1.31 times |
| Animated graphics, libaom, 8 bits | 1264 ms | 1150 ms | 1.10 times |
| Game, libaom, 8 bits | 451 ms | 416 ms | 1.08 times |
| Game, 4 tiles, libaom, 8 bits | 471 ms | 311 ms | 1.52 times |
| HDR, SVT-AV1, 10 bits | 505 ms | 401 ms | 1.26 times |
| Café, film grain, SVT-AV1, 10 bits | 680 ms | 637 ms | 1.07 times |
| A lot of detail, SVT-AV1, 10 bits | 2793 ms | 2416 ms | 1.16 times |
| Sports, av1-tracer, 10 bits | 1863 ms | 1535 ms | 1.21 times |
| Sports, 3840x2160, SVT-AV1, 10 bits | 3286 ms | 2553 ms | 1.29 times |
| The same with 4 tiles | 3291 ms | 1762 ms | 1.87 times |
| Photo, 4 megapixels, no tiles | 99 ms | 98 ms | 1.01 times |
| Photo, 10 megapixels, tiles | 220 ms | 137 ms | 1.61 times |
| Photo, 24 megapixels, 16 tiles | 346 ms | 154 ms | 2.25 times |

dav1d 1.6.0 needs 936 ms for the large video with 4 tiles, so it is still 1.9 times as fast there. It
was 3.5 times before.

## Every thread since then

Later changes from December 2026 make each thread faster:

- All rows of a plane are in one piece of memory, so fewer blocks have to be copied before other
  blocks can be predicted from them.
- The directional filter, loop restoration and reading coefficients use more vector instructions.
- Motion from earlier frames is looked up once for each block, not for each 8x8 samples.

These are the times before and after them, and those of dav1d 1.6.0. "Before" already has the changes
for several threads. The server is not the one from the last section, so the times differ. They are
the median of 3 runs on one thread, and of 5 runs on four.

| Video | 1 thread, before | After | dav1d | 4 threads, before | After | dav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 2116 ms | 1878 ms | 936 ms | 814 ms | 778 ms | 478 ms |
| Animated graphics, libaom, 8 bits | 3146 ms | 2780 ms | 1219 ms | 1116 ms | 1098 ms | 585 ms |
| Game, libaom, 8 bits | 751 ms | 674 ms | 309 ms | 387 ms | 368 ms | 219 ms |
| Game, 4 tiles, libaom, 8 bits | 794 ms | 730 ms | 320 ms | 257 ms | 242 ms | 121 ms |
| HDR, SVT-AV1, 10 bits | 920 ms | 802 ms | 441 ms | 369 ms | 350 ms | 234 ms |
| Café, film grain, SVT-AV1, 10 bits | 2139 ms | 1846 ms | 784 ms | 580 ms | 511 ms | 293 ms |
| A lot of detail, SVT-AV1, 10 bits | 4406 ms | 3979 ms | 2139 ms | 2362 ms | 2226 ms | 1160 ms |
| Sports, av1-tracer, 10 bits | 3107 ms | 2823 ms | 1731 ms | 1491 ms | 1413 ms | 946 ms |
| Sports, 3840x2160, SVT-AV1, 10 bits | 5437 ms | 5084 ms | 2666 ms | 2486 ms | 2354 ms | 1278 ms |
| The same with 4 tiles | 5565 ms | 5196 ms | 2687 ms | 1642 ms | 1508 ms | 831 ms |

On average, videos are 1.11 times as fast as before on one thread, and 1.06 times on four. dav1d is
still 2.0 times as fast on one thread, and 1.7 times on four. Photos became 1 to 7 % faster.

A second round came later that month. What is known about a block now takes 16 bytes instead of 28 for
each 4x4 samples, the directional filter copies samples only once, and motion from earlier frames is
followed for several places at once. Eight of the videos above (without those with 4 tiles) became 0 to
6 % faster on one thread, 3.6 % on average, and 0 to 8 % on four threads, 3 % on average. Photos became
1 to 4 % faster. In these runs, dav1d was 2.0 times as fast on one thread, and 1.6 times on four. That
is the median of 5 runs on one thread, and of 7 runs on four.

### Bytes for samples with 8 bits

Until then, all samples had 16 bits in memory. Those of videos with 8 bits are bytes now, as in dav1d,
and some filters work on bytes too. Again before and after, as the median of 6 runs on one thread, and
of 7 runs on four:

| Video | 1 thread, before | After | dav1d | 4 threads, before | After | dav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 1998 ms | 1756 ms | 968 ms | 776 ms | 769 ms | 502 ms |
| Animated graphics, libaom, 8 bits | 2946 ms | 2629 ms | 1265 ms | 1116 ms | 1094 ms | 618 ms |
| Game, libaom, 8 bits | 682 ms | 547 ms | 314 ms | 362 ms | 350 ms | 242 ms |
| Game, 4 tiles, libaom, 8 bits | | | | 258 ms | 220 ms | 132 ms |

That is 1.17 times as fast on one thread. On four threads, the videos without tiles gain only 1 to 3 %,
because the thread that reads the data is the slowest part there. The gain is about the same without
AVX-512. The decoder also needs about 40 % less memory for these videos. Photos with 8 bits became 2 to
6 % faster, and videos with 10 bits stayed as they were.

### The directional filter, and a trial with assembly

Much of dav1d's speed comes from hand-written assembly. A trial with the directional filter (CDEF)
showed what our own would bring. The version in Rust became leaner first: it filters whole rows of
blocks at once, both color planes together. Then the same steps were written in assembly for AVX2.
This is how fast both are, compared with the filter before, for nine videos on one thread:

| | The filter | Whole videos |
| --- | ---: | ---: |
| Leaner version in Rust | 1.28 times | 1.03 times |
| The same steps in assembly | 1.26 times | 1.03 times |

The compiler already needs about as few instructions as the assembly, so av1-tracer stays without it.
For videos with 8 bits, the filter is now faster than that of dav1d. With 10 bits, dav1d is still
faster, mostly because it draws right into the frame, and av1-tracer copies finished rows there. On
four threads, videos gain less than 1 %, because the thread that reads the data is the slowest part.

Processors without these vector instructions, such as those from ARM, now have their own way to find
the direction of a block. Counted in an emulator, the filter needs a third of the instructions on ARM.
Videos are 1.12 times as fast as before if a processor from Intel uses this way too, with SSE2 only.

### Reading the data

On four threads, most videos without tiles took about as long as one thread needs to read their data.
That part became 1.49 times as fast at the end of December 2026, with four changes:

- The probabilities of a symbol with four values are packed into one number, so that they change
  together with a few instructions.
- The search for motion vectors looks at the closest blocks first, and at the others only if the mode
  of the block needs them.
- Motion from earlier frames is followed when it is needed, or ahead of time on another thread.
- What is known about blocks is no longer cleared before each frame, and small areas are filled without
  decisions that the processor cannot guess.

These are the times for ten other videos, on a server with 4 cores of an Intel Xeon and AVX-512. They
are the median of 3 runs on one thread, and of 5 runs on four:

| Video, and its Mbit/s | 1 thread, before | After | dav1d | 4 threads, before | After | dav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits, 2.5 | 932 ms | 787 ms | 483 ms | 433 ms | 289 ms | 272 ms |
| Baseball, SVT-AV1, 8 bits, 5.0 | 2012 ms | 1762 ms | 1116 ms | 843 ms | 537 ms | 555 ms |
| Animated graphics, libaom, 8 bits, 6.2 | 2523 ms | 2168 ms | 1431 ms | 1246 ms | 850 ms | 708 ms |
| Game, libaom, 8 bits, 11.0 | 1498 ms | 1200 ms | 875 ms | 993 ms | 649 ms | 523 ms |
| The same with 4 tiles, 11.1 | 1541 ms | 1217 ms | 879 ms | 473 ms | 370 ms | 267 ms |
| HDR, SVT-AV1, 10 bits, 3.3 | 972 ms | 925 ms | 526 ms | 331 ms | 296 ms | 302 ms |
| Vlog, film grain, SVT-AV1, 10 bits, 11.9 | 2270 ms | 2101 ms | 1372 ms | 696 ms | 586 ms | 576 ms |
| A lot of detail, SVT-AV1, 10 bits, 79 | 6684 ms | 5245 ms | 3960 ms | 4377 ms | 2829 ms | 2268 ms |
| Sports, 3840x2160, SVT-AV1, 10 bits, 19.2 | 4463 ms | 4018 ms | 2640 ms | 1331 ms | 1141 ms | 1252 ms |
| The same with 4 tiles, 19.2 | 4480 ms | 3993 ms | 2618 ms | 1245 ms | 1115 ms | 818 ms |

On average, videos are 1.16 times as fast as before on one thread, and 1.34 times on four. dav1d 1.6.0
is still 1.51 times as fast on one thread, where it was 1.75 times before these changes. On four
threads it is 1.13 times as fast, instead of 1.50 times.

Reading is still the slowest part on four threads for the videos with 8 bits and no tiles, and for the
one with a lot of detail. The others with 10 bits now wait for the threads that work on the samples.

### Making the samples

On one thread, most of the time still went into the samples. In January 2027, these steps became
faster, and reading once more:

- **Small blocks:** Their modes and motion vectors are read with small tables and vectors instead of
  decisions, because the processor often guessed those wrong. Reading alone is 1.13 times as fast, and
  takes about as long as in dav1d now.
- **Prediction from other frames:** The filters work on several rows at once, the second prediction of
  an average is mixed right away, and the samples for the next block are loaded early.
- **Transforms:** They use 16-bit numbers where these are enough, skip the steps for coefficients that
  are not there, and add their results right to the samples.
- **Edges of blocks:** The search for them works on whole rows of blocks at once, and the filter on 16
  lines. Each of these has its own strength.
- **Overlapping blocks:** Vectors mix the edges of a block with the predictions of its neighbors.
- **Directional filter and restoration:** They work right in the picture, without memory of their own.
  The search for directions takes 8 blocks at once, and the Wiener filter needs half of the
  multiplications with 10 bits.
- **Rows of blocks:** Each one is drawn as soon as it is read, if there is more than one thread or
  only one picture. So nothing has to be kept for the whole frame.
- **Film grain:** All of it uses vectors now. This step is faster than in dav1d.

These are the times of the same videos on another server with an Intel Xeon and AVX-512, again as the
median of 3 runs on one thread, and of 5 runs on four. Version 0.3.0 has neither these changes nor
those to reading:

| Video | 1 thread, 0.3.0 | Now | dav1d | 4 threads, 0.3.0 | Now | dav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 905 ms | 529 ms | 468 ms | 431 ms | 229 ms | 253 ms |
| Baseball, SVT-AV1, 8 bits | 1984 ms | 1240 ms | 1071 ms | 833 ms | 488 ms | 556 ms |
| Animated graphics, libaom, 8 bits | 2427 ms | 1481 ms | 1371 ms | 1244 ms | 752 ms | 685 ms |
| Game, libaom, 8 bits | 1470 ms | 917 ms | 863 ms | 1001 ms | 602 ms | 537 ms |
| The same with 4 tiles | 1484 ms | 930 ms | 864 ms | 455 ms | 276 ms | 265 ms |
| HDR, SVT-AV1, 10 bits | 943 ms | 607 ms | 503 ms | 313 ms | 203 ms | 285 ms |
| Vlog, film grain, SVT-AV1, 10 bits | 2090 ms | 1209 ms | 1197 ms | 675 ms | 400 ms | 560 ms |
| A lot of detail, SVT-AV1, 10 bits | 6618 ms | 4113 ms | 3873 ms | 4359 ms | 2658 ms | 2257 ms |
| Sports, 3840x2160, SVT-AV1, 10 bits | 4292 ms | 2682 ms | 2535 ms | 1286 ms | 780 ms | 1164 ms |
| The same with 4 tiles | 4334 ms | 2639 ms | 2532 ms | 1168 ms | 724 ms | 769 ms |

On average, videos are 1.63 times as fast as with version 0.3.0 on one thread, and 1.67 times on four.
dav1d 1.6.0 is 1.09 times as fast on one thread, and av1-tracer is 1.10 times as fast as dav1d on four.
In other runs on the same server, that was 1.05 times.

If both decoders use only AVX2, as on most desktop computers, dav1d is 1.12 times as fast on one
thread. This is the average of six of these videos.

Photos with 2 to 8 megapixels, without tiles, are 1.5 times as fast as with version 0.3.0 on one
thread, and 1.75 times on four. dav1d is 1.15 times as fast on one thread. On two or more threads,
av1-tracer is 1.07 times as fast as dav1d.

### Several frames at once

Most often, one thread reads the data of a frame after the other, and cannot keep up with three others
that make the samples. With `Decoder::set_delay`, which is off by default, several threads read the
next frames at the same time. They still have to wait for each other: a frame needs the probabilities
from the end of an earlier one, and the motion that others have at the same place.

These are the times on four threads for a delay of 4 packets, as the median of 4 runs on the same
server. By default, dav1d works on 2 frames at once if it has four threads. The last column is for 4
frames (`--framedelay 4`):

| Video | Usual | Delay of 4 | dav1d | dav1d, 4 frames |
| --- | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 227 ms | 178 ms | 237 ms | 187 ms |
| Baseball, SVT-AV1, 8 bits | 486 ms | 339 ms | 522 ms | 374 ms |
| Animated graphics, libaom, 8 bits | 749 ms | 531 ms | 674 ms | 549 ms |
| Game, libaom, 8 bits | 582 ms | 413 ms | 509 ms | 426 ms |
| The same with 4 tiles | 268 ms | 267 ms | 255 ms | 238 ms |
| HDR, SVT-AV1, 10 bits | 196 ms | 192 ms | 248 ms | 178 ms |
| Vlog, film grain, SVT-AV1, 10 bits | 391 ms | 343 ms | 466 ms | 324 ms |
| A lot of detail, SVT-AV1, 10 bits | 2650 ms | 1137 ms | 2234 ms | 1465 ms |
| Sports, 3840x2160, SVT-AV1, 10 bits | 770 ms | 723 ms | 1108 ms | 770 ms |
| The same with 4 tiles | 712 ms | 722 ms | 717 ms | 722 ms |

With the delay, videos are 1.26 times as fast on average. That is 1.32 times as fast as dav1d with its
default settings, and 1.03 times as fast as dav1d with 4 frames. Videos with tiles gain nothing,
because several threads read each frame anyway. The delay needs 1.3 to 1.7 times as much memory.

### Pages as AVIF images

These are six pages like those of comics, with 1600x2400 pixels, written by Pillow with libaom at
quality 65. The light ones have flat colors, lines and text, and the others are full of detail. The
times are the best of 60 runs, in ms. Those of av1-tracer are for `avif::decode`, which also turns the
samples into RGB. dav1d 1.6.0 and rav1d 1.1.0 only decode, so a program needs a bit more time with
them.

| Page | 0.4.0 | av1-tracer | dav1d | rav1d | 0.4.0, 4 threads | av1-tracer | dav1d | rav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Light, 4:2:0 | 42.2 | 26.1 | 15.9 | 26.5 | 20.5 | 7.3 | 4.6 | 7.7 |
| Light, 4:4:4 | 43.4 | 29.8 | 18.5 | 32.4 | 23.1 | 9.1 | 5.1 | 9.9 |
| Light, gray | 25.7 | 16.1 | 11.2 | 20.2 | 10.5 | 4.7 | 3.2 | 6.1 |
| Full, 4:2:0 | 83.7 | 60.9 | 57.0 | 61.7 | 23.6 | 16.4 | 16.8 | 18.6 |
| Full, 4:4:4 | 87.3 | 67.5 | 63.1 | 68.7 | 25.9 | 18.4 | 19.1 | 21.1 |
| Full, gray | 57.6 | 43.3 | 44.8 | 48.1 | 16.6 | 11.8 | 13.0 | 14.4 |

- **Conversion to RGB:** It took 10 to 14 ms of each page with colors on one thread, and takes 3 to 4
  ms now. The samples of the color planes and the factors have 16 bits, so that vector instructions
  multiply many of them at once. Gray images have only one channel.
- **Flat colors:** Light pages mostly consist of palettes. Their colors are read with fewer decisions,
  which a processor often guesses wrong.
- **Order of the work:** Light pages copy blocks from other places on the same page, so each row of
  them needs all rows above it. Different threads took turns, and waking up the next one took longer
  than its work. Now a thread goes on with the next row itself. Each row also turns into RGB while it
  is still in the cache of the processor.

The full pages also gain from what was made for larger photos.

### Large photos

Photos with 24 and 50 megapixels have tiles, so several threads can read them. These are two photos,
written by av1-tracer at quality 80, and by Pillow with libaom at the same number. The times are in
ms, as the median of 3 runs on one thread. On four threads, they are the best of 25 runs, because
other programs on the server disturb these more. Those of av1-tracer are with the conversion to RGB
again, and the others are without it:

| Photo | 0.4.0 | av1-tracer | dav1d | rav1d | 0.4.0, 4 threads | av1-tracer | dav1d | rav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 megapixels, av1-tracer | 421 | 291 | 294 | 313 | 121 | 77 | 86 | 91 |
| 24 megapixels, libaom | 580 | 431 | 416 | 452 | 167 | 110 | 112 | 121 |
| 50 megapixels, av1-tracer | 738 | 505 | 481 | 514 | 201 | 129 | 130 | 140 |
| 50 megapixels, libaom | 1079 | 800 | 728 | 804 | 299 | 202 | 196 | 217 |

On average, these photos are 1.40 times as fast as with version 0.4.0 on one thread, and 1.53 times on
four. dav1d is 1.04 times as fast on one thread, and av1-tracer is 1.02 times as fast on four.

- **Order of the work:** A thread no longer stays with a tile until all of it is read, and tiles no
  longer wait for those above them. Each thread takes the next row of blocks from the tile that is most
  behind, so all tiles are ready at about the same time. It also draws this row right away, because
  what it has read is still in the cache of the processor then.
- **RGB right away:** Each row also turns into RGB right after it was drawn. So nothing has to be
  loaded again, and the samples of the whole frame need no memory of their own. The large photo from
  libaom takes 179 MB instead of 346.
- **Coefficients:** In such photos, nothing takes as long as reading their levels. This is the first
  part with assembly of our own, for processors with AVX2. The probabilities are also stored in an
  order that needs fewer instructions, which helps all processors. This part is 1.2 times as fast now,
  and videos with a high bitrate gain too: the one with a lot of detail is 1.12 times as fast on one
  thread, and 1.18 times on four.
- **Small blocks:** Only those samples around a block are loaded that its mode needs. The simplest
  modes take them right from the picture. Transforms of 4x4 and 8x8 samples stay in the registers of
  the processor from the first to the last step.

In some photos, a large part of the work was left to one thread. They gain more on four threads:

| Photo | 0.4.0 | av1-tracer |
| --- | ---: | ---: |
| 24 megapixels, rotated | 178 | 91 |
| 50 megapixels, rotated | 443 | 237 |
| 24 megapixels, a grid of 96 images | 160 | 77 |

- **Rotated photos:** The file can say that a photo has to be turned or mirrored. One thread did that
  at the end. Now each row goes to its place in the rotated photo right after it was drawn. So there is
  no second image in memory either: 50 megapixels take 184 MB instead of 476.
- **Grids:** Some programs divide a photo into many small images. They were decoded in groups, and each
  group waited for its slowest image. Now a thread that is done goes on with the next one. So the grid
  takes as long as the same photo in one piece.

Photos from av1-tracer with less than 9.4 megapixels had only one tile, and larger ones as few as
possible. From 3 megapixels and a quality of 50 on, they have one for each 1.5 megapixels now. A photo
with 6 megapixels takes 31 ms instead of 72 on four threads, and 32 instead of 109 with dav1d.

### Programs that open many images

`avif::decode` starts new threads for each image, and the system has to clear new memory for it. An
`ImageDecoder` keeps both, and takes back images that nobody needs any longer (`reuse`). This helps most
on Windows, where new threads and new memory take longer. These are the times in ms on a server with
Windows and 4 threads on 2 cores of an AMD EPYC 7763, as the best of 14 runs for the photos and of 62 for
the pages, together with freeing the memory. The two photos are generated. dav1d 1.6.0 starts new
threads for each image as well, and does not convert it to RGB:

| Image | `avif::decode` | `ImageDecoder` | with `reuse` | dav1d |
| --- | ---: | ---: | ---: | ---: |
| Light page, 4:2:0 | 16.1 | 14.6 | 13.4 | 9.8 |
| Full page, 4:2:0 | 33.6 | 33.1 | 31.5 | 28.9 |
| 24 megapixels | 163 | 162 | 156 | 148 |
| 50 megapixels | 358 | 349 | 338 | 311 |

On Linux, pages gain 2 to 3 %, and large photos 2 to 5 %. Rotated ones gain 11 %, because their rows are
spread over all of the new memory.

### On ARM processors

Until version 0.4.0, only x86-64 had code with vector instructions. On ARM processors, the compiler
had to find them by itself. Now the decoder and the encoder use NEON there, with the same code as on
x86-64. Newer processors can also multiply matrices of bytes (i8mm), for example the Apple M2. This
makes prediction from other frames faster for videos with 8 bits.

These are the times on a server with 4 cores of an Arm Neoverse N2, as the median of 4 runs. The
videos come from the same sources as those above, but they were encoded again there:

| Video | 1 thread, 0.4.0 | Now | dav1d | 4 threads, 0.4.0 | Now | dav1d |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sports, SVT-AV1, 8 bits | 1178 ms | 618 ms | 507 ms | 329 ms | 229 ms | 232 ms |
| Baseball, SVT-AV1, 8 bits | 3396 ms | 1565 ms | 1472 ms | 883 ms | 482 ms | 564 ms |
| Animated graphics, libaom, 8 bits | 3815 ms | 1854 ms | 1681 ms | 987 ms | 724 ms | 719 ms |
| Game, libaom, 8 bits | 1408 ms | 987 ms | 878 ms | 566 ms | 557 ms | 495 ms |
| HDR, SVT-AV1, 10 bits | 1464 ms | 765 ms | 636 ms | 404 ms | 233 ms | 262 ms |
| Vlog, film grain, SVT-AV1, 10 bits | 3430 ms | 1855 ms | 1681 ms | 912 ms | 523 ms | 612 ms |
| A lot of detail, SVT-AV1, 10 bits | 3341 ms | 2437 ms | 2334 ms | 1355 ms | 1327 ms | 1125 ms |

On average, videos are 1.79 times as fast as with version 0.4.0 on one thread, and 1.41 times on
four. dav1d 1.6.0 is 1.12 times as fast on one thread. Before, it was 2.0 times as fast. On four
threads, av1-tracer is 1.02 times as fast as dav1d.

On a server with the newer Arm Neoverse V3, videos were 1.83 and 1.43 times as fast as before. There,
dav1d was 1.10 times as fast on one thread, and av1-tracer 1.06 times as fast on four.

The encoder gains as much. At speeds 2 and 8, it is 1.84 to 1.90 times as fast on one core, and 1.71
to 1.80 times on four. The files are the same as before, and the same as on x86-64.

## Older numbers from a desktop computer

These were measured before the comparison above, with other videos in 1920x1080. They are frames per
second:

| Video | 1 thread | 4 threads | All cores |
| --- | ---: | ---: | ---: |
| SVT-AV1, 8 bits | 137 | 302 | 565 |
| SVT-AV1, 10 bits, film grain | 61 | 148 | 466 |
| libaom, 8 bits, a lot of noise | 116 | 253 | 441 |
| libaom, 10 bits, tiles | 167 | 336 | 518 |

dav1d, which has a lot of hand-written assembly, decodes the same videos with 250 to 650 frames per
second on one thread, and 680 to 1040 on all cores.

## Threads and vector instructions

An AVIF photo with 12 megapixels takes about 0.1 seconds. One thread reads
the data of an image or a frame, and the others work on the samples. If a frame has tiles, several
threads read them at the same time. Images with up to 128x128 pixels are made on one thread, because
starting others would take longer.

On x86-64, the decoder uses SSE4.1, AVX2 or AVX-512 for most of its work. It finds out which of these
the processor has while it runs, so this needs no special build. On ARM processors with 64 bits, it
uses NEON, which all of them have. On others, the compiler has to find vector instructions by itself.
The results are always the same.
