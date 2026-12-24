//! Decodes an AV1 file and writes the raw samples, one frame after the other.
//!
//! Usage: `av1dec [--no-grain] INPUT [OUTPUT]`. The input is an `.ivf` or `.obu` file, and `-` as
//! output stands for the standard output. Samples with more than 8 bits are written as two bytes,
//! the lower one first. With `--no-grain`, film grain is left out.

use av1_tracer::{Decoder, Frame, StreamReader};
use std::error::Error;
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let mut decoder = Decoder::new();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.next_if_eq("--no-grain").is_some() {
        decoder.set_film_grain(false);
    }
    let input = arguments.next().ok_or("usage: av1dec [--no-grain] INPUT [OUTPUT]")?;
    let mut output: Option<Box<dyn Write>> = match arguments.next().as_deref() {
        None => None,
        Some("-") => Some(Box::new(std::io::stdout().lock())),
        Some(path) => Some(Box::new(BufWriter::new(std::fs::File::create(path)?))),
    };

    let data = std::fs::read(input)?;
    let mut count = 0;
    let start = std::time::Instant::now();
    for unit in StreamReader::new(&data)? {
        for frame in decoder.decode(&unit?)? {
            count += 1;
            if let Some(output) = &mut output {
                write_frame(output, &frame)?;
            }
        }
    }
    eprintln!("{count} frames in {:.2} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

fn write_frame(output: &mut impl Write, frame: &Frame) -> std::io::Result<()> {
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for row in plane.rows() {
            if frame.bit_depth() == 8 {
                bytes.extend(row.iter().map(|&sample| sample as u8));
            } else {
                bytes.extend(row.iter().flat_map(|sample| sample.to_le_bytes()));
            }
        }
    }
    output.write_all(&bytes)
}
