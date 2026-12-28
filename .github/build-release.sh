#!/usr/bin/env bash
# Builds all programs and packs them into dist/. It works on Linux, macOS and Windows (Git Bash).
#
# Usage: .github/build-release.sh NAME [PROCESSOR]
#
# NAME is that of the system, such as Windows_x86-64. With PROCESSOR, the compiler may use everything
# that this processor can do, so the programs do not start on older ones.
set -euo pipefail

name=$1
processor=${2:-}
programs="av1enc ppm2avif av1dec avif2ppm av1info"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
end=
flags=
if [ "${OS:-}" = Windows_NT ]; then
    end=.exe
    # Without this, the programs need the C runtime of Visual Studio, which not every computer has.
    flags="-C target-feature=+crt-static"
fi
if [ -n "$processor" ]; then
    flags="$flags -C target-cpu=$processor"
fi

target=target/release-$name
RUSTFLAGS=$flags CARGO_PROFILE_RELEASE_STRIP=symbols \
    cargo build --release --locked --examples --target-dir "$target"

folder=av1-tracer-${version}_$name
rm -rf "dist/$folder"
mkdir -p "dist/$folder"
for program in $programs; do
    cp "$target/release/examples/$program$end" "dist/$folder/"
done
cp LICENSE-APACHE LICENSE-MIT NOTICE CHANGELOG.md "dist/$folder/"
# The programs contain parts of the standard library of Rust, which has licenses of its own.
cp "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" "dist/$folder/LICENSES-rust.html"

# The usual programs run everywhere. They also tell whether this computer can run those for AVX-512.
work=$target/check
mkdir -p "$work"
run="dist/$folder"
can_run=true
if [ -n "$processor" ]; then
    "dist/${folder%_AVX-512}/ppm2avif$end" tests/data/ultra-hdr.jpg "$work/usual.avif" 2>&1 \
        | grep 'threads*, AVX-512' > /dev/null || can_run=false
fi
if $can_run; then
    for program in $programs; do
        "$run/$program$end" --version | grep -F "$program $version \""
    done
    "$run/ppm2avif$end" tests/data/ultra-hdr.jpg "$work/photo.avif"
    "$run/avif2ppm$end" "$work/photo.avif" "$work/photo.ppm"
    "$run/av1info$end" tests/data/inter.ivf
    "$run/av1dec$end" tests/data/inter.ivf "$work/video.yuv"
    # The same video as frames for the encoder: 8 of them, with 176x144 samples and half of that for
    # the colors.
    size=$((176 * 144 * 3 / 2))
    printf 'YUV4MPEG2 W176 H144 F24:1 C420\n' > "$work/video.y4m"
    for frame in 0 1 2 3 4 5 6 7; do
        printf 'FRAME\n'
        dd if="$work/video.yuv" bs=$size skip=$frame count=1 2> /dev/null
    done >> "$work/video.y4m"
    "$run/av1enc$end" "$work/video.y4m" "$work/video.ivf"
    "$run/av1dec$end" "$work/video.ivf" "$work/again.yuv"
    test -s "$work/photo.ppm" && test -s "$work/again.yuv"
    # All systems and processors have to make the same files.
    cksum < "$work/photo.avif"
    cksum < "$work/video.ivf"
else
    echo "This computer has no AVX-512, so the programs were not started."
fi

python=$(command -v python3 || command -v python)
"$python" -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "xztar", "dist", sys.argv[2])' \
    "dist/$folder" "$folder"
ls -l "dist/$folder.tar.xz"
