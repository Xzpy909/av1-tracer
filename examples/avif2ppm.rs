//! Decodes an AVIF image and writes it as a PPM file, or as a PAM file if it has transparency.
//!
//! Usage: `avif2ppm [--8-bits] [--animation] INPUT OUTPUT`. With `--8-bits`, images with more bits
//! per sample are converted to 8 bits. With `--animation`, all frames are written to files whose
//! names are OUTPUT and a number, and their durations are shown.

use av1_tracer::avif::{self, Animation, Image, Options, Pixels};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let mut options = Options::default();
    let mut arguments = std::env::args().skip(1).peekable();
    options.eight_bit = arguments.next_if_eq("--8-bits").is_some();
    let is_animation = arguments.next_if_eq("--animation").is_some();
    let usage = "usage: avif2ppm [--8-bits] [--animation] INPUT OUTPUT";
    let input = arguments.next().ok_or(usage)?;
    let output = arguments.next().ok_or(usage)?;

    let file = std::fs::read(input)?;
    if is_animation {
        let animation = Animation::open_with(&file, &options)?;
        println!("{} frames, shown {} times", animation.frame_count(), animation.loop_count());
        for (i, frame) in animation.frames().enumerate() {
            let frame = frame?;
            println!("frame {i}: {} ms", frame.duration.as_millis());
            std::fs::write(format!("{output}{i}"), to_file(&frame.image))?;
        }
    } else {
        std::fs::write(output, to_file(&avif::decode_with(&file, &options)?))?;
    }
    Ok(())
}

fn to_file(image: &Image) -> Vec<u8> {
    let (width, height) = (image.width, image.height);
    let max = (1 << image.bit_depth) - 1;
    let mut file = if image.channels == 4 {
        format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL {max}\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
        )
    } else {
        format!("P6\n{width} {height}\n{max}\n")
    }
    .into_bytes();
    match &image.pixels {
        Pixels::U8(samples) => file.extend(samples),
        Pixels::U16(samples) => file.extend(samples.iter().flat_map(|sample| sample.to_be_bytes())),
    }
    file
}
