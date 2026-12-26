//! Encodes a video and writes an IVF file.
//!
//! Usage: `av1enc [--quantizer NUMBER] [--speed NUMBER] [--bits NUMBER] [--screen on|off]
//! [--grain PERCENT] INPUT OUTPUT`. The input is a `.y4m` file, which holds raw video, and `-` stands for the standard input
//! or output. FFmpeg can make such files, so this encodes any video:
//!
//! ```text
//! ffmpeg -i input.mp4 -strict -1 -f yuv4mpegpipe - | av1enc - output.ivf
//! ```
//!
//! The quantizer is a number from 1 to 255. The smaller it is, the better the video looks, and the
//! larger the file gets. The speed goes from 0 for the smallest files to 7 for the least time, and
//! is 2 by default. `--bits` changes the number of bits per sample to 8, 10 or 12. Without it, the
//! output has as many as the input, but at least 10. `--screen` tells whether the video is a screen
//! recording. Without it, the encoder checks each frame. `--grain` is how much of the noise that gets
//! lost is added again by decoders, from 0, which is the default, to 100.

use av1_tracer::{
    ChromaLayout, ChromaPosition, ColorInfo, Encoder, EncoderSettings, Frame, IvfWriter,
};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str = "usage: av1enc [--quantizer NUMBER] [--speed NUMBER] [--bits NUMBER] \
                         [--screen on|off] [--grain PERCENT] INPUT OUTPUT";
    let mut settings = EncoderSettings::default();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.next_if_eq("--quantizer").is_some() {
        settings.quantizer = arguments.next().ok_or(USAGE)?.parse()?;
    }
    if arguments.next_if_eq("--speed").is_some() {
        settings.speed = arguments.next().ok_or(USAGE)?.parse()?;
    }
    if arguments.next_if_eq("--bits").is_some() {
        settings.bit_depth = Some(arguments.next().ok_or(USAGE)?.parse()?);
    }
    if arguments.next_if_eq("--screen").is_some() {
        settings.screen_content = match arguments.next().ok_or(USAGE)?.as_str() {
            "on" => Some(true),
            "off" => Some(false),
            _ => return Err(USAGE.into()),
        };
    }
    if arguments.next_if_eq("--grain").is_some() {
        settings.film_grain = arguments.next().ok_or(USAGE)?.parse()?;
    }
    let input: Box<dyn Read> = match arguments.next().ok_or(USAGE)?.as_str() {
        "-" => Box::new(std::io::stdin().lock()),
        path => Box::new(File::open(path)?),
    };
    let output: Box<dyn Write> = match arguments.next().ok_or(USAGE)?.as_str() {
        "-" => Box::new(std::io::stdout().lock()),
        path => Box::new(BufWriter::new(File::create(path)?)),
    };

    let mut video = RawVideo::open(BufReader::new(input))?;
    let mut writer = IvfWriter::new(output, video.width, video.height, video.frame_rate)?;
    let mut encoder = Encoder::new(settings)?;
    let start = std::time::Instant::now();
    let (mut count, mut size) = (0, 0);
    loop {
        let frame = video.next_frame()?;
        let packets = match &frame {
            Some(frame) => encoder.encode(frame)?,
            None => encoder.finish()?,
        };
        for packet in packets {
            writer.write(&packet.data)?;
            count += 1;
            size += packet.data.len();
        }
        if frame.is_none() {
            break;
        }
    }
    writer.finish()?;
    eprintln!("{count} frames, {size} bytes in {:.2} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

/// A file in the format YUV4MPEG2.
struct RawVideo<R> {
    input: R,
    width: usize,
    height: usize,
    bit_depth: u8,
    layout: ChromaLayout,
    color: ColorInfo,
    frame_rate: (u32, u32),
}

impl<R: BufRead> RawVideo<R> {
    /// Reads the first line of the file. It has a letter in front of each value.
    fn open(mut input: R) -> Result<Self, Box<dyn Error>> {
        let mut line = String::new();
        input.by_ref().take(1000).read_line(&mut line)?;
        let mut fields = line.split_whitespace();
        if fields.next() != Some("YUV4MPEG2") {
            return Err("the input is not a y4m file".into());
        }
        let (mut width, mut height, mut frame_rate) = (0, 0, (25, 1));
        let mut format = "420jpeg";
        let mut color = ColorInfo::default();
        for field in fields {
            if let Some(value) = field.strip_prefix('W') {
                width = value.parse()?;
            } else if let Some(value) = field.strip_prefix('H') {
                height = value.parse()?;
            } else if let Some(value) = field.strip_prefix('F') {
                let (numerator, denominator) = value.split_once(':').ok_or("bad frame rate")?;
                frame_rate = (numerator.parse()?, denominator.parse()?);
            } else if let Some(value) = field.strip_prefix('C') {
                format = value;
            } else if field == "XCOLORRANGE=FULL" {
                color.full_range = true;
            }
        }
        // For example `420p10`, `444` or `mono12`
        let (layout, rest) = if let Some(rest) = format.strip_prefix("mono") {
            (ChromaLayout::Monochrome, rest)
        } else if let Some(rest) = format.strip_prefix("420") {
            (ChromaLayout::Yuv420, rest)
        } else if let Some(rest) = format.strip_prefix("422") {
            (ChromaLayout::Yuv422, rest)
        } else if let Some(rest) = format.strip_prefix("444") {
            (ChromaLayout::Yuv444, rest)
        } else {
            return Err(format!("the format {format} is not supported").into());
        };
        color.chroma_position = match rest {
            "mpeg2" => ChromaPosition::Vertical,
            "paldv" => ChromaPosition::Colocated,
            _ => ChromaPosition::Unknown,
        };
        let bit_depth = match rest {
            "" | "jpeg" | "mpeg2" | "paldv" => 8,
            _ => (rest.trim_start_matches('p').parse())
                .map_err(|_| format!("the format {format} is not supported"))?,
        };
        Ok(RawVideo { input, width, height, bit_depth, layout, color, frame_rate })
    }

    fn next_frame(&mut self) -> Result<Option<Frame>, Box<dyn Error>> {
        let mut line = String::new();
        if self.input.by_ref().take(1000).read_line(&mut line)? == 0 {
            return Ok(None);
        }
        if !line.starts_with("FRAME") {
            return Err("the input is damaged".into());
        }
        let mut planes = Vec::new();
        for plane in 0..self.layout.planes() {
            let (shift_x, shift_y) = if plane > 0 { self.layout.shifts() } else { (0, 0) };
            let width = (self.width + shift_x) >> shift_x;
            let count = width * ((self.height + shift_y) >> shift_y);
            let mut samples = Vec::with_capacity(count);
            if self.bit_depth == 8 {
                let mut bytes = vec![0; count];
                self.input.read_exact(&mut bytes)?;
                samples.extend(bytes.into_iter().map(u16::from));
            } else {
                let mut bytes = vec![0; 2 * count];
                self.input.read_exact(&mut bytes)?;
                samples.extend(bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])));
            }
            planes.push(samples);
        }
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        let (width, height, layout) = (self.width, self.height, self.layout);
        Ok(Some(Frame::new(width, height, self.bit_depth, layout, self.color, &planes)?))
    }
}
