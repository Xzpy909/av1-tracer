//! Decodes an AVIF image and writes it as a PPM file, or as a PGM file if it is gray. If it has
//! transparency, it becomes a PAM file.
//!
//! Usage: `avif2ppm [--8-bits] [--headroom NUMBER] [--animation] INPUT OUTPUT`. With `--8-bits`,
//! images with more bits per sample are converted to 8 bits. With `--animation`, all frames are
//! written to files whose names are OUTPUT and a number, and their durations are shown.
//!
//! `--headroom` is for images with a gain map. It gives the version for a screen that can show white
//! 2^NUMBER times as bright as usual. `--headroom inf` gives all that is there.

#[path = "shared/version.rs"]
mod version;

use av1_tracer::avif::{self, Animation, Image, Options, Pixels};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    if version::is_asked("avif2ppm") {
        return Ok(());
    }
    let mut options = Options::default();
    let mut arguments = std::env::args().skip(1).peekable();
    options.eight_bit = arguments.next_if_eq("--8-bits").is_some();
    let headroom = arguments.next_if_eq("--headroom").and_then(|_| arguments.next());
    let headroom: Option<f64> = headroom.map(|number| number.parse()).transpose()?;
    let is_animation = arguments.next_if_eq("--animation").is_some();
    let usage = "usage: avif2ppm [--8-bits] [--headroom NUMBER] [--animation] INPUT OUTPUT";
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
        let mut image = avif::decode_with(&file, &options)?;
        if let Some(headroom) = headroom {
            let gain_map = avif::decode_gain_map_with(&file, &options)?;
            image = gain_map.ok_or("the image has no gain map")?.apply(&image, headroom)?;
            let color = image.color;
            println!("color primaries {}, transfer function {}", color.primaries, color.transfer);
        }
        std::fs::write(output, to_file(&image))?;
    }
    Ok(())
}

fn to_file(image: &Image) -> Vec<u8> {
    let (width, height) = (image.width, image.height);
    let max = (1 << image.bit_depth) - 1;
    let with_alpha = |channels: u32, kind: &str| {
        format!(
            "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH {channels}\nMAXVAL {max}\nTUPLTYPE {kind}\nENDHDR\n"
        )
    };
    let header = match image.channels {
        1 => format!("P5\n{width} {height}\n{max}\n"),
        2 => with_alpha(2, "GRAYSCALE_ALPHA"),
        3 => format!("P6\n{width} {height}\n{max}\n"),
        channels => with_alpha(channels, "RGB_ALPHA"),
    };
    let mut file = header.into_bytes();
    match &image.pixels {
        Pixels::U8(samples) => file.extend(samples),
        Pixels::U16(samples) => file.extend(samples.iter().flat_map(|sample| sample.to_be_bytes())),
    }
    file
}
