//! Encodes a PPM, PGM or PAM file as an AVIF image.
//!
//! Usage: `ppm2avif [--quality NUMBER] [--speed NUMBER] [--420] [--bits NUMBER] INPUT OUTPUT`. The
//! quality goes from 0 to 100, and the speed from 0 for the smallest files to 7 for the least time.
//! Without it, the speed is 2. With `--420`, the color planes have half the size. `--bits` changes
//! the number of bits per sample to 8, 10 or 12. FFmpeg can make the input from any image:
//!
//! ```text
//! ffmpeg -i input.png output.pam
//! ```

use av1_tracer::avif::{self, EncodeOptions, Image, Pixels};
use av1_tracer::ChromaLayout;
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: ppm2avif [--quality NUMBER] [--speed NUMBER] [--420] \
                         [--bits NUMBER] INPUT OUTPUT";
    let mut options = EncodeOptions::default();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.next_if_eq("--quality").is_some() {
        options.quality = arguments.next().ok_or(USAGE)?.parse()?;
    }
    if arguments.next_if_eq("--speed").is_some() {
        options.speed = arguments.next().ok_or(USAGE)?.parse()?;
    }
    if arguments.next_if_eq("--420").is_some() {
        options.layout = Some(ChromaLayout::Yuv420);
    }
    if arguments.next_if_eq("--bits").is_some() {
        options.bit_depth = Some(arguments.next().ok_or(USAGE)?.parse()?);
    }
    let input = arguments.next().ok_or(USAGE)?;
    let output = arguments.next().ok_or(USAGE)?;

    let image = read_image(&std::fs::read(input)?).ok_or("the input is not a PPM or PAM file")?;
    let start = std::time::Instant::now();
    let file = avif::encode(&image, &options)?;
    eprintln!("{} bytes in {:.2} seconds", file.len(), start.elapsed().as_secs_f64());
    std::fs::write(output, file)?;
    Ok(())
}

fn read_image(file: &[u8]) -> Option<Image> {
    let mut reader = Reader { rest: file };
    let format = reader.word()?;
    let (mut width, mut height, mut channels, mut max) = (0, 0, 0, 0);
    match format {
        "P5" | "P6" => {
            channels = if format == "P6" { 3 } else { 1 };
            (width, height, max) = (reader.number()?, reader.number()?, reader.number()?);
        }
        "P7" => loop {
            match reader.word()? {
                "WIDTH" => width = reader.number()?,
                "HEIGHT" => height = reader.number()?,
                "DEPTH" => channels = reader.number()?,
                "MAXVAL" => max = reader.number()?,
                "TUPLTYPE" => drop(reader.word()?),
                "ENDHDR" => break,
                _ => return None,
            }
        },
        _ => return None,
    }
    let count = width as usize * height as usize * channels as usize;
    // For example 8 bits for values up to 255
    let bit_depth = (max + 1).checked_ilog2().filter(|&bits| max + 1 == 1 << bits)?;
    let pixels = if bit_depth <= 8 {
        Pixels::U8(reader.rest.get(..count)?.to_vec())
    } else {
        let samples = reader.rest.get(..2 * count)?.chunks_exact(2);
        Pixels::U16(samples.map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]])).collect())
    };
    let image = Image::srgb(width, height, channels, Vec::new());
    Some(Image { bit_depth, pixels, ..image })
}

/// Reads the text at the start of a file.
struct Reader<'a> {
    rest: &'a [u8],
}

impl<'a> Reader<'a> {
    /// The next word. Exactly one space or line break after it is skipped.
    fn word(&mut self) -> Option<&'a str> {
        loop {
            let start = self.rest.iter().position(|byte| !byte.is_ascii_whitespace())?;
            self.rest = &self.rest[start..];
            if self.rest[0] != b'#' {
                break;
            }
            // Comments go on to the end of the line.
            let end = self.rest.iter().position(|&byte| byte == b'\n')?;
            self.rest = &self.rest[end..];
        }
        let end = self.rest.iter().position(u8::is_ascii_whitespace)?;
        let word = &self.rest[..end];
        self.rest = &self.rest[end + 1..];
        std::str::from_utf8(word).ok()
    }

    fn number(&mut self) -> Option<u32> {
        self.word()?.parse().ok()
    }
}
