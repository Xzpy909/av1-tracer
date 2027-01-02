# Speed and size of the encoder

On x86-64, the encoder uses SSE4.1, AVX2 or AVX-512 for most of its work. It finds out which of these
the processor has while it runs, so this needs no special build. On ARM processors with 64 bits, it
uses NEON, which all of them have. On others, the compiler has to find vector instructions by itself.
The results are always the same.

At the default speed, encoding takes about 1 second per megapixel for photos and videos on one
thread, and 2 for screenshots. Flat drawings and photos of the stars take about 3 times as long as
other photos, because they can have palettes.

## Compared with other encoders

Each row has our speed level that takes about as long as the other encoder, or less, and shows how
much smaller the files are with the same score. In this table, only SVT-AV1 at preset 8 is faster
than our fastest level, and only for large videos. All of them have one thread.

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photos and drawings (4:4:4): libaom, speed 6 | 4 | 0.84 times | -10.2 % | -11.4 % | -7.1 % |
| Photos and drawings (4:4:4): libaom, speed 5 | 1 | 0.89 times | -9.1 % | -10.6 % | -6.3 % |
| Photos and drawings (4:4:4): libaom, speed 3 | 0 | 0.52 times | -6.0 % | -7.9 % | +0.1 % |
| Photos and drawings (4:2:0): libaom, speed 6 | 4 | 0.85 times | -11.2 % | -9.4 % | -6.4 % |
| Photos and drawings (4:2:0): libaom, speed 5 | 1 | 0.95 times | -10.0 % | -8.4 % | -5.8 % |
| Photos and drawings (4:2:0): libaom, speed 3 | 0 | 0.63 times | -6.8 % | -4.6 % | -2.9 % |
| Former JPEG photos (4:4:4): libaom, speed 6 | 3 | 1.04 times | -9.3 % | -10.8 % | -4.2 % |
| Former JPEG photos (4:4:4): libaom, speed 5 | 2 | 0.36 times | -5.3 % | -7.4 % | -2.1 % |
| Screenshots (4:4:4): libaom, speed 6 | 6 | 0.98 times | -25.8 % | -27.1 % | -29.1 % |
| Screenshots (4:4:4): libaom, speed 5 | 2 | 0.85 times | -25.8 % | -25.4 % | -26.7 % |
| Screenshots (4:4:4): libaom, speed 3 | 0 | 0.55 times | -18.4 % | -19.6 % | -19.8 % |
| Small videos: SVT-AV1, preset 8 | 10 | 0.94 times | -11.4 % | -16.2 % | +14.4 % |
| Small videos: SVT-AV1, preset 6 | 9 | 0.85 times | -17.7 % | -23.2 % | +7.8 % |
| Small videos: SVT-AV1, preset 4 | 8 | 0.70 times | -14.7 % | -21.9 % | +10.2 % |
| Small videos: SVT-AV1, preset 2 | 3 | 0.86 times | -14.3 % | -21.8 % | +8.7 % |
| Small videos: libaom, speed 6 | 2 | 1.04 times | -24.1 % | -29.2 % | +2.3 % |
| Small videos: libaom, speed 4 | 2 | 0.44 times | -16.5 % | -20.7 % | +11.1 % |
| Large videos: SVT-AV1, preset 8 | 10 | 1.20 times | -27.1 % | -33.3 % | -6.0 % |
| Large videos: SVT-AV1, preset 6 | 9 | 1.05 times | -19.2 % | -26.0 % | +2.3 % |
| Large videos: SVT-AV1, preset 4 | 8 | 0.75 times | -14.8 % | -22.2 % | +7.4 % |
| Anime: SVT-AV1, preset 8 | 10 | 0.98 times | -17.2 % | -21.9 % | +7.8 % |
| Anime: SVT-AV1, preset 6 | 8 | 0.88 times | -16.5 % | -23.6 % | +2.6 % |
| Anime: SVT-AV1, preset 4 | 7 | 0.79 times | -8.8 % | -15.8 % | +7.4 % |
| Anime: SVT-AV1, preset 2 | 2 | 0.65 times | -12.0 % | -14.1 % | +6.9 % |

This is for

- 22 photos and drawings, 18 photos that were a JPEG file before and 10 screenshots, all with 0.3 to
  0.5 megapixels,
- 15 small videos with 65 frames and about 640x360 pixels, and 8 large ones with 33 frames and up to
  1920x1080 pixels. 6 of the small and 3 of the large ones are scenes from films,
- 15 scenes from anime with 84 to 383 frames and 960x544 pixels. They were also used to check changes
  of the encoder. None of the others were used while it was developed.

The rows for videos are from version 0.3.0, here and in the other tables with several encoders or
speeds. Since then, videos have become smaller and take a bit longer.

Images have 8 bits per sample, and all encoders store the videos with 10. The times are from a server
with AVX-512. Without that, our encoder needs 3 to 4 % more.

Films gain less than other videos: compared with preset 6, their files are 13 to 20 % smaller at speed
9 with the first two scores, and those of the others 19 to 32 %. For large videos that are not films,
speed 9 takes 1.2 times as long as preset 6.

The others are libaom 3.15.3 and SVT-AV1 4.3.0. For images, libaom has the options `--allintra` and
`--tune=iq`, which make it much better there. With `--tune=ssimulacra2`, its photos are another 3 %
smaller at the same SSIMULACRA2 score, and about the same at the same Butteraugli score. For videos,
both have their usual settings. Their other settings for quality bring at most 2 % at the same
SSIMULACRA2 score and 3 % at the same Butteraugli score. Both have faster levels than ours. At speed
9, libaom takes half as long for photos as our speed 9 and a fifth of the time for screenshots, but
the files are 27 % larger and 3 times as large. For videos, SVT-AV1 at preset 10 takes half as long as
our speed 10, and its files are 1.5 to 2 times as large with the first two scores.

SSIMULACRA2 and Butteraugli (3-norm) measure how different pictures look to people, and PSNR measures
the mean squared error. People see errors in smooth areas better than in texture, so the encoder
spends more bits there, although this makes the squared error larger. The numbers are averages over a
range of qualities (BD-rate). Screenshots, comics and other images with text or repeated patterns gain
the most, because their blocks can have a palette, or be copied from another place in the image.

Weak texture in dark areas, such as leaves in front of a dark wall, is the first thing that gets lost,
and these two scores hardly notice it. So it gets more data than they ask for, and in videos half as
much of that as in images. This makes photos about 1 % larger at the same Butteraugli score.
ColorVideoVDP does notice it: with this score and 10 bits, our photos at speed 4 are 9 to 12 % smaller
than those from libaom at speed 6. At a quality of 60, 20 % of this texture gets lost, and 25 % in files
of the same size from libaom.

Other measures, which had no part in the development, judge the small videos like this:

| Compared with | Our speed | Same VMAF | Same PSNR-HVS | Same MS-SSIM | Same CIEDE2000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SVT-AV1, preset 6 | 9 | +10.4 % | -9.7 % | -7.2 % | +1.2 % |
| SVT-AV1, preset 4 | 8 | +11.5 % | -8.6 % | -5.2 % | +6.7 % |
| libaom, speed 6 | 2 | -5.6 % | -16.0 % | -12.2 % | -3.7 % |

This is from every fifth frame. VMAF only counts up to 97, because it hardly changes above that.

Most photos were a JPEG file before. The encoder recognizes this, because most coefficients are zero
in their squares of 8x8 samples, and it keeps as many of these zeros as possible.

## Speed levels

Compared with the default speed, the other levels need this much time on one thread, and make files
with this size at the same quality:

| Speed | Photos and drawings | | Screenshots | | Videos | |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3.4 times | -3.1 % | 1.5 times | -0.6 % | 4.9 times | -3.9 % |
| 1 | 1.9 times | -1.9 % | 1.3 times | -0.9 % | 2.3 times | -3.1 % |
| 2 | 1 | | 1 | | 1 | |
| 3 | 0.62 times | +1.4 % | 0.76 times | +0.7 % | 0.73 times | +1.3 % |
| 4 | 0.43 times | +2.8 % | 0.60 times | +1.7 % | 0.59 times | +2.6 % |
| 5 | 0.28 times | +5.4 % | 0.43 times | +3.1 % | 0.45 times | +4.2 % |
| 6 | 0.22 times | +6.9 % | 0.33 times | +5.9 % | 0.34 times | +6.6 % |
| 7 | 0.19 times | +8.8 % | 0.28 times | +7.1 % | 0.28 times | +8.3 % |
| 8 | 0.13 times | +12.3 % | 0.24 times | +8.3 % | 0.18 times | +13.3 % |
| 9 | 0.13 times | +14.1 % | 0.20 times | +11.5 % | 0.14 times | +16.7 % |
| 10 | 0.11 times | +17.7 % | 0.19 times | +16.0 % | 0.10 times | +33.0 % |

The sizes are averages for the three scores from above, with the same images and the small videos.

The higher the quality is, the more there is to encode, but the less is worth trying. At the default
speed, all qualities take about the same time, except for 100. For the 20 photos, one thread of a
server needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.88 | 0.23 | 0.16 | 0.10 |
| 60 | 1.13 | 0.28 | 0.19 | 0.13 |
| 80 | 1.12 | 0.30 | 0.23 | 0.16 |
| 90 | 1.12 | 0.33 | 0.25 | 0.20 |
| 96 | 1.12 | 0.38 | 0.32 | 0.24 |
| 100 | 1.44 | 0.70 | 0.63 | 0.51 |

## Without any loss

Nothing gets lost with a quality of 100. At the default speed, the 20 photos are 5 % smaller then
than those from libaom at speed 6 without any loss, and 10 % smaller than PNG files. It takes 1.1
times as long as libaom. The 10 screenshots are 35 % smaller than those from libaom and 21 % smaller
than PNG files, and take 1.4 times as long as libaom. Lossless WebP is better at this: its files are
13 % smaller for the photos, and 54 % for the screenshots.

## Large blocks

Where not much happens in a video, one block of up to 128x128 samples can take the place of many small
ones, and describe the motion of all of them at once. The encoder first looks for the best blocks with
up to 64x64 samples. Then it compares them with larger ones. These only get motion that the small ones
have, or that needs hardly any data, so there is not much to try. At speeds 6 to 10, it begins with a
single block of 128x128 samples that moves like those around it. If this is good enough without any
details, nothing else is tried.

This is how much time videos take, and how much smaller they are, compared with a version whose
largest blocks have 64x64 samples. It is the average for 7 videos in 1080p, 6 of them anime:

| Speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.13 times | -5 % | -3 % | -5 % |
| 5 | 1.17 times | -6 % | -9 % | -7 % |
| 8 | 1.16 times | -13 % | -13 % | -14 % |
| 9 | 1.14 times | -14 % | -14 % | -15 % |
| 10 | 1.17 times | -13 % | -12 % | -13 % |

Dark and flat scenes gain the most, up to 20 %, and those full of detail 0 to 3 %. At speed 5, 79 clips
with 960x544 samples and 21 clips in HDR are 2 % smaller, and 8 with 640x360 samples 4 %. Recordings
of screens are 5 to 13 % smaller, except for one of a spreadsheet, which is 6 % larger. With 16
threads, the encoder needs 0.4 GB more memory for 1080p than before and 0.9 GB more for 4K. More frames
have to be in work at the same time, because each of them has only half as many rows of blocks.

## Sharing the data

The frames of a group are predicted from its last frame and from the one before the group. If these two
are better, many others are. The encoder estimates for each part of them how many frames that is:

- It follows blocks of 16x16 samples from frame to frame, up to the end of the next group, and checks
  how much of them stays the same.
- Smaller steps between the levels mostly add detail that is a bit finer. So the encoder takes the
  detail that is just too small for the steps it would use, and looks for the same in the other frames.
  Lines and textures are still there, but noise is different each time. So where nothing moves, the
  first frame of a scene gets more data than others, and where there is only noise, it does not.

In the other frames, something small is often all that is new, like a mouth that moves. This part gets
smaller steps then. It costs little, and that is where people look. These frames also get a bit more
data than so few others need, because people see them too. This is not done where there is much noise,
or most of it would only keep more of the noise.

At speed 5, 79 clips are 0.8 % smaller with this at the same SSIMULACRA2. 18 anime scenes in 1080p are
2.2 % smaller at speeds 2 and 5. It is as much at the same score of the weakest tenth of the frames, and
a bit more at the same Butteraugli. Dark scenes where not much moves gain the most, up to 8 %. It takes
about 1 % more time at speeds 5 and 8, and 2 % at speed 10.

## Anime

In anime, many frames show the same drawing as the one before, and much of the rest stands still for
a while. The encoder finds this by itself:

- Frames that look the same as another one are only shown again. In 9 of 10 scenes, these are 17 to
  74 % of all frames.
- Things that stay on the screen get a better quality when they are new. Later frames need less data
  then.
- Videos from the web have noise from the last time they were encoded. It often stays about the same
  for 24 frames or more, and then there is other noise. So where nothing moves, frames up to 35 places
  later help to remove the noise from the first frame of a scene.

At speed 8, 31 scenes from 7 videos are 6 % smaller with this at the same quality, and take 10 % less
time. The best scene gets 28 % smaller, and 3 of them get 1 to 3 % larger. Those where the camera
moves gain the least. The size of 16 other videos stays the same on average.

Weak lines, like the folds of a black coat, are hardly stronger than noise, and the filter that
smooths the edges of blocks takes them for such edges. The encoder looks for them and gives them more
data. It does so after it has removed noise, because the weakest lines are easier to find then. In
each area of 128x128 samples, this filter is off, as strong as elsewhere or stronger, whatever comes
closest to the original. Where lines are, the filter against noise only works along them, not across.
At speed 2, lines in the dark areas of 22 scenes need 7 % less data for the same contrast with this.
SSIMULACRA2 and Butteraugli stay the same, and so does how visible the edges of blocks are.

The frames of a fade are close to the average of its first and last one, but only if no other frames
are in the same group. So groups end where a fade starts or ends. If nothing moves in it, a fade is
one group of up to 32 frames instead of 16. Many fades are faster at one end, so the next frame to
encode is the one in the middle by brightness, not by time. If two are equally good, it is the darker
one, where errors are easier to see. What happens after a fade has nothing to do with the fade itself.
So the encoder compares the next 16 frames too, to find out how much they need its last frame. At
speed 5, 19 scenes with fades are 17 % smaller than with 0.3.0 at the same SSIMULACRA2, and 3 %
smaller than with 0.4.0.

## Noise

Noise in a frame costs data, and then again in all frames that are predicted from it, where it is
wrong. So before a frame is encoded that others depend on, it is mixed with those around it. The
average of many frames has much less noise:

- The more noise there is, the more frames it takes: 3 to 16 before the frame, and as many after it.
  Where nothing moves, others that are further away help too.
- The encoder follows each block of 64x64 samples from one frame to the next, and its parts if they
  move in other ways.
- A frame without noise would look different from the ones around it, which still have theirs. So each
  part of it keeps more of the noise if fewer other frames depend on it. At lower qualities, weak
  noise gets lost in all frames anyway, so more of it goes before.

These frames are shown too, so nothing but noise may get lost. The encoder measures how much noise
there is in each plane, and only mixes what does not differ much more. Edges can differ a bit more,
because no motion is exactly right. Then it looks at the averages of areas with 4x4 to 32x32 samples.
There is not much noise in these. So if one has changed by more than what gets lost anyway, and by
more than is usual in the whole frame, it was a color, a line or something that has moved, and it
comes back.

At speed 2, 51 anime scenes would be at least 11 % larger at the same quality without this. Until
0.4.0, only 3 frames on each side helped, and only for the first frame of a scene and the last one of
each group. At speed 5, 79 scenes are 2.7 % smaller since then at the same SSIMULACRA2, and 3.5 %
smaller at the same score of the weakest tenth of the frames. Noisy ones save 5 to 18 %, and a few
with almost no noise get 1 to 3 % larger.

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

That treats all scenes the same way, but what people see depends on the scene. Red is easy to see in
gray, hard to see in a strong blue, and even harder in the dark. With what is right for gray walls,
half of the data of a film scene at night went to its color, most of it to the noise in its red. So
in videos, the encoder calculates for each 8x8 samples how much one level more in each plane changes
what the receptors of the eye get. It does this with the same model as SSIMULACRA2. Each place gets
its own weights for blue and red, and each frame its own steps for them. This is how much smaller the
files are with this than with the same weights for all scenes:

| | Same SSIMULACRA2 | Same Butteraugli | Same ColorVideoVDP | Same PSNR |
| --- | ---: | ---: | ---: | ---: |
| 13 scenes from films, PQ | -13 % | -16 % | -12 % | -13 % |
| 8 recordings of games and concerts, PQ | -3 % | -1 % | -2 % | -1 % |
| 4 other videos, HLG | -4 % | -3 % | +2 % | +1 % |

These clips have 33 to 97 frames with 960 to 1920 pixels per row. Most of them are not scaled, so they
have all of their noise. The scene at night is 21 % smaller, two others 28 and 30 %, and the worst
clip is 2 % larger. The films were also used to find the right numbers, and the other clips to find
the limits. Images do not have this yet.

This is how the videos compare with those of other encoders. It is for the 12 clips in PQ that were
not used to find the right numbers, and from before each place had its own weights for color. SVT-AV1
got the colors, and libaom also `--deltaq-mode=5`, which is its mode for HDR:

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same ColorVideoVDP | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVT-AV1, preset 8 | 10 | 0.89 times | -13 % | -25 % | -20 % | +21 % |
| SVT-AV1, preset 6 | 9 | 0.82 times | -20 % | -28 % | -38 % | +14 % |
| SVT-AV1, preset 4 | 8 | 0.67 times | -16 % | -23 % | -34 % | +19 % |
| libaom, speed 4, for HDR | 2 | 0.39 times | -20 % | -26 % | -27 % | +18 % |

## Two passes for a bitrate

How far the video bitrate is from the wanted one, on average and at most, for 4 parts of two films with
a minute each and 12 with 10 seconds, at 640x264 or 640x272. The bitrates are 150, 400 and 1200 kb/s.

| Encoder | 1 minute | 10 seconds |
| --- | ---: | ---: |
| av1-tracer, speed 9 and 8 | 0.7 %, 2.2 % | 1.4 %, 4.0 % |
| x264, medium | 0.6 %, 2.1 % | 1.5 %, 5.7 % |
| SVT-AV1, preset 8 | 3.5 %, 12.5 % | 9.4 %, 42.0 % |

The other two ran through FFmpeg. The same films were also used to develop this, and other videos can
be further off.

The first pass is the same for all speeds. On one thread, it makes speed 10 take 1.7 times as long as
with a single pass, speed 9 1.5 times, speed 8 1.4 times, speed 5 1.2 times, and speed 2 1.07 times.

All scenes get the same quantizer, so the size of a scene follows from what is in it. With 30 clips as
the scenes of a video, this was compared with larger steps for scenes that need a lot of data, like
x264 does in a similar way. The average SSIMULACRA2 score would be up to 1.9 points higher then, but the
five worst scenes would lose 5 to 9 points.
