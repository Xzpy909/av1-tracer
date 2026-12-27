# What works

av1-tracer is still in development. It supports:

- Reading IVF, OBU and Annex B files
- Decoding key frames and inter frames with 8, 10 or 12 bits, in all chroma layouts
- Deblocking, CDEF, super-resolution, loop restoration and film grain
- Videos with layers for several sizes or frame rates
- AVIF images as RGB with 8, 10 or 12 bits, with transparency, ICC profile, Exif and XMP. They can
  consist of tiles or layers, and can be rotated, flipped and cropped.
- Animated AVIF images
- Gain maps of AVIF images (ISO 21496-1), which lead to a version for HDR screens

Every pixel is the same as with dav1d in 125 test videos from the libaom project, and in 139 more
streams made for this project. Damaged files give errors, and never a panic.

Of the 236 sample files that come with the AVIF specification and libavif, 233 are decoded right.
They are compared with libavif, which rounds colors a bit differently, and with an exact calculation.
The other three give errors: two of them in libavif too, and the third is damaged on purpose.

Not supported:

- Large scale tile decoding, a special mode of AV1 for light field pictures
- AVIF images that are put together from others in other ways than a grid
- Making or using a gain map with colors that only an ICC profile describes. Such maps can still be
  read, and stored in a file.
- Colors with constant luminance, which hardly any file uses

The encoder makes AVIF images and videos with 8, 10 and 12 bits, in all chroma layouts. dav1d and
libaom decode its videos to exactly the frames that it expects, and libavif reads its images with
everything in them, also gain maps. If all encoders get about the same time, videos with the same SSIMULACRA2 score
are 5 to 10 % smaller than those from SVT-AV1 and libaom, photos are 2 to 7 % smaller than those
from libaom with `tune=iq`, and screenshots 12 to 18 %. Videos with the same PSNR are larger, see
[Speed and size of the encoder](encoder-benchmarks.md).
