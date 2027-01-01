//! Decodes an AV1 file and writes the raw samples, one frame after the other.
//!
//! Usage: `av1dec [--no-grain] [--threads COUNT] [--delay COUNT] INPUT [OUTPUT]`. The input is an
//! `.ivf` or `.obu` file, and `-` as output stands for the standard output. Samples with more than 8
//! bits are written as two bytes, the lower one first. With `--no-grain`, film grain is left out.
//! `--delay` is the number of packets to read ahead, which is faster with several threads.

#[path = "shared/version.rs"]
mod version;

use av1_tracer::{Decoder, Frame, StreamReader};
use std::collections::VecDeque;
use std::error::Error;
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn Error>> {
    if version::is_asked("av1dec") {
        return Ok(());
    }
    let mut decoder = Decoder::new();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.next_if_eq("--no-grain").is_some() {
        decoder.set_film_grain(false);
    }
    let mut threads = std::thread::available_parallelism()?.get();
    if arguments.next_if_eq("--threads").is_some() {
        threads = arguments.next().ok_or("the number of threads is missing")?.parse()?;
        decoder.set_threads(threads);
    }
    if arguments.next_if_eq("--delay").is_some() {
        let count = arguments.next().ok_or("the number of packets is missing")?;
        decoder.set_delay(count.parse()?);
    }
    let usage = "usage: av1dec [--no-grain] [--threads COUNT] [--delay COUNT] INPUT [OUTPUT]";
    let input = arguments.next().ok_or(usage)?;
    let mut output: Option<Box<dyn Write>> = match arguments.next().as_deref() {
        None => None,
        Some("-") => Some(Box::new(std::io::stdout().lock())),
        Some(path) => Some(Box::new(BufWriter::new(std::fs::File::create(path)?))),
    };

    let data = std::fs::read(input)?;
    let mut count = 0;
    let start = std::time::Instant::now();
    // Looking at a frame waits until it is finished. With some frames in reserve, the threads can
    // work on the next ones in the meantime.
    let reserve = if threads > 1 { 8 } else { 0 };
    let mut waiting = VecDeque::new();
    let mut bytes = Vec::new();
    let mut finish = |frame: Frame| match &mut output {
        Some(output) => {
            bytes.clear();
            add_samples(&mut bytes, &frame);
            output.write_all(&bytes)
        }
        None => {
            for plane in frame.planes() {
                if plane.rows_of_bytes().map(|rows| rows.for_each(|_| ())).is_none() {
                    plane.rows().for_each(|_| ());
                }
            }
            Ok(())
        }
    };
    let mut units = StreamReader::new(&data)?;
    let mut is_done = false;
    while !is_done {
        let results = match units.next() {
            Some(Ok(unit)) => vec![decoder.decode(&unit)],
            end => {
                is_done = true;
                let error = end.and_then(|unit| unit.err()).map(Err);
                decoder.finish().into_iter().chain(error).collect()
            }
        };
        for result in results {
            let frames = match result {
                Ok(frames) => frames,
                Err(error) => {
                    waiting.drain(..).try_for_each(finish)?;
                    return Err(error.into());
                }
            };
            count += frames.len();
            waiting.extend(frames);
            while waiting.len() > reserve {
                waiting.pop_front().map_or(Ok(()), &mut finish)?;
            }
        }
    }
    waiting.drain(..).try_for_each(finish)?;
    eprintln!("{count} frames in {:.2} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

fn add_samples(bytes: &mut Vec<u8>, frame: &Frame) {
    for plane in frame.planes() {
        match plane.rows_of_bytes() {
            Some(rows) => rows.for_each(|row| bytes.extend(row)),
            None => {
                for row in plane.rows() {
                    bytes.extend(row.iter().flat_map(|sample| sample.to_le_bytes()));
                }
            }
        }
    }
}
