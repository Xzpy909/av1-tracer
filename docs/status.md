# What works

av1-tracer is still in development. It supports:

- Reading IVF, OBU and Annex B files
- Decoding key frames and inter frames with 8, 10 or 12 bits, in all chroma layouts
- Deblocking, CDEF, super-resolution, loop restoration and film grain
- Videos with layers for several sizes or frame rates
- AVIF images as RGB or gray with 8, 10 or 12 bits, with transparency, ICC profile, Exif and XMP.
  They can consist of tiles or layers, and can be rotated, flipped and cropped.
- AVIF images that are put together from others in any order: overlays, grids inside of grids, and
  grids of rotated images
- Animated AVIF images
- Gain maps of AVIF images (ISO 21496-1), which lead to a version for HDR screens
- JPEG photos as input for AVIF files, with their gain map, ICC profile, Exif and XMP. The gain map
  can follow ISO 21496-1, the format of Adobe and Android (Ultra HDR), or that of iPhones.

Every pixel is the same as with dav1d in 125 test videos from the libaom project, and in 139 more
streams made for this project. Damaged files give errors, and never a panic.

Of the 236 sample files that come with the AVIF specification and libavif, 233 are decoded right.
They are compared with libavif, which rounds colors a bit differently, and with an exact calculation.
The other three give errors: two of them in libavif too, and the third is damaged on purpose.

Not supported:

- Large scale tile decoding, a special mode of AV1 for light field pictures
- AVIF images that are put together from parts with different colors, or from more than five levels of
  other images. Files that use the same parts so often that the result would take a lot of time or
  memory give an error too.
- Making or using a gain map with an ICC profile that has tables for whole colors, which is usual for
  printers, but not for photos and screens. Such maps can still be read, and stored in a file.
- JPEG files for printing (CMYK), with more than 8 bits, arithmetic coding or lossless coding.
  Damaged ones give an error, even where other programs show a part of the picture. If the XMP data
  has several parts, only the first one is kept.
- Colors with constant luminance, which hardly any file uses

The encoder makes AVIF images and videos with 8, 10 and 12 bits, in all chroma layouts. dav1d and
libaom decode its videos to exactly the frames that it expects, and libavif reads its images with
everything in them, also gain maps. If all encoders get about the same time, videos with the same
SSIMULACRA2 score are 9 to 27 % smaller than those from SVT-AV1 and libaom, photos are 5 to 11 %
smaller than those from libaom with `tune=iq`, and screenshots 18 to 26 %. Videos with the same PSNR
are often larger, see [Speed and size of the encoder](encoder-benchmarks.md).

Videos can have the metadata of HDR10, HDR10+ and Dolby Vision. The encoder does not convert it from
one Dolby Vision profile to another, and the decoder skips it.
