
## Which file?

- **Windows_x86-64** and **Linux_x86-64** run on all usual computers, and use AVX2 or AVX-512 by
  themselves if the processor has it.
- **AVX-512** files are 1 to 4 % faster at encoding, but only start on newer processors: AMD since Zen 4,
  and Intel server and laptop processors since Ice Lake. Most Intel processors for desktops do not have
  AVX-512.
- **arm64** files are for Macs since the M1, and for computers with an ARM processor. They are slower
  for now, because this project has no vector instructions for ARM yet.

The Linux files need glibc 2.35 or later.

macOS blocks downloaded programs that are not signed, until you run `xattr -d com.apple.quarantine` on them.
