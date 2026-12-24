//! Compares every pixel with dav1d. These tests need an `ffmpeg` that has libdav1d, libaom and
//! SVT-AV1: `cargo test -- --ignored`.

use crate::videos::{decode, raw_samples};
use std::process::Command;

fn ffmpeg(arguments: &[&str]) -> Vec<u8> {
    let mut command = Command::new("ffmpeg");
    let output = command.args(["-nostdin", "-v", "error"]).args(arguments).output().unwrap();
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "ffmpeg {arguments:?}: {message}");
    output.stdout
}

/// Encodes a generated video, and compares the frames of both decoders.
fn compare(name: &str, source: &str, frames: &str, options: &[&str]) {
    let folder = env!("CARGO_TARGET_TMPDIR");
    let path = format!("{folder}/{name}.ivf");
    let input = ["-y", "-f", "lavfi", "-i", source, "-frames:v", frames];
    ffmpeg(&[&input, options, &[path.as_str()]].concat());
    let expected = ffmpeg(&["-c:v", "libdav1d", "-i", &path, "-f", "rawvideo", "-"]);

    let data = std::fs::read(&path).unwrap();
    let mut rest = &expected[..];
    for (i, frame) in decode(&data).unwrap().iter().enumerate() {
        let samples = raw_samples(frame);
        assert!(rest.starts_with(&samples), "{name}: frame {i} is different");
        rest = &rest[samples.len()..];
    }
    assert!(rest.is_empty(), "{name}: some frames are missing");
}

const ZOOM: &str = "mandelbrot=size=352x288:rate=10:start_scale=0.4:end_scale=0.05:end_pts=60";
const SHAPES: &str = "testsrc2=size=320x240:rate=5";
const NOISE: &str = "mandelbrot=size=352x288:rate=10,noise=alls=20:allf=t";

#[test]
#[ignore = "needs ffmpeg"]
fn libaom() {
    for format in ["yuv420p", "yuv422p", "yuv444p", "gray", "yuv420p10le", "yuv444p12le"] {
        for (kind, source) in [("zoom", ZOOM), ("shapes", SHAPES), ("noise", NOISE)] {
            let options =
                ["-pix_fmt", format, "-c:v", "libaom-av1", "-crf", "35", "-cpu-used", "4"];
            compare(&format!("libaom-{kind}-{format}"), source, "12", &options);
        }
    }
}

#[test]
#[ignore = "needs ffmpeg"]
fn libaom_film_grain() {
    let options = ["-pix_fmt", "yuv420p", "-c:v", "libaom-av1", "-crf", "40", "-cpu-used", "5"];
    let grain = ["-denoise-noise-level", "40"];
    compare("libaom-grain", NOISE, "12", &[&options[..], &grain].concat());
}

#[test]
#[ignore = "needs ffmpeg"]
fn svt_av1() {
    for format in ["yuv420p", "yuv420p10le"] {
        for (kind, source) in [("zoom", ZOOM), ("shapes", SHAPES), ("noise", NOISE)] {
            let options = ["-pix_fmt", format, "-c:v", "libsvtav1", "-crf", "35", "-preset", "6"];
            compare(&format!("svt-{kind}-{format}"), source, "24", &options);
        }
    }
}
