//! Encodes a video and writes an IVF file.
//!
//! Usage: `av1enc [OPTIONS] INPUT OUTPUT`. The input is a `.y4m` file, which holds raw video, and `-`
//! stands for the standard input or output. FFmpeg can make such files, so this encodes any video:
//!
//! ```text
//! ffmpeg -v error -i input.mp4 -strict -1 -f yuv4mpegpipe - | av1enc - output.ivf
//! ```
//!
//! With `--bitrate`, the video gets a certain size. This reads the input twice, so a video from
//! another program needs two calls with `--pass 1` and `--pass 2`.
//!
//! It shows how far it is, and at the end how large the video is and which frames need the most data.
//! `--help` explains the options.

mod shared;

use av1_tracer::{
    Analysis, ChromaLayout, ChromaPosition, ColorInfo, EncodeError, EncodedFrame, Encoder,
    EncoderSettings, FirstPass, Frame, IvfWriter, Packet, StreamInfo, Zone, ZoneQuality,
};
use shared::{clock, count, duration, file_error, layout_name, size, Arguments, Screen, Style};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::process::ExitCode;
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

const NAME: &str = "av1enc";

/// All options, and whether there is a value behind them.
const OPTIONS: [(&str, bool); 11] = [
    ("--quantizer", true),
    ("--speed", true),
    ("--bits", true),
    ("--screen", true),
    ("--grain", true),
    ("--zones", true),
    ("--bitrate", true),
    ("--pass", true),
    ("--stats", true),
    ("--frames", true),
    ("--quiet", false),
];

const HELP: &str = "\
Encodes a y4m video as AV1, in an IVF file.

av1enc [OPTIONS] INPUT OUTPUT
A - in place of a file stands for the standard input or output.

Picture
  --quantizer 1-255   Smaller looks better and needs more data. Default: 100
  --speed 0-MAX_SPEED         0 makes the smallest files, MAX_SPEED is the fastest. Default: 2
  --bits 8|10|12      Bits per sample. Default: as the input, at least 10
  --screen on|off     Tools for screen recordings. Default: automatic
  --grain 0-100       Percent of the lost noise that players add. Default: 0
  --zones LIST        Frames that should look better or worse than the rest:
                      FIRST,LAST,q=QUANTIZER or FIRST,LAST,b=FACTOR, with a /
                      between zones. b=1.5 gives about 1.5 times the data

Size
  --bitrate NUMBER    Kilobits per second, in place of a quantizer. Reads the
                      input twice, so it has to be a file
  --pass 1|2          Only one of the two passes, for piped videos. The first
                      one has no OUTPUT
  --stats FILE        Where pass 1 stores what pass 2 needs

Output
  --frames NUMBER     Length of a piped video, to show the time left
  --quiet             Only one line at the end
  --help, --version

Any video:
  ffmpeg -v error -i in.mp4 -strict -1 -f yuv4mpegpipe - | av1enc - out.ivf";

fn main() -> ExitCode {
    let help = HELP.replace("MAX_SPEED", &EncoderSettings::MAX_SPEED.to_string());
    shared::run(NAME, &help, run)
}

fn run(screen: &mut Screen) -> Result<(), String> {
    let arguments = Arguments::read(std::env::args().skip(1), &OPTIONS)?;
    let mut settings = EncoderSettings::default();
    if let Some(quantizer) = arguments.number("--quantizer", 1..=255)? {
        settings.quantizer = quantizer;
    }
    if let Some(speed) = arguments.number("--speed", 0..=EncoderSettings::MAX_SPEED)? {
        settings.speed = speed;
    }
    settings.bit_depth = arguments.bits()?;
    settings.screen_content = match arguments.text("--screen") {
        None => None,
        Some("on") => Some(true),
        Some("off") => Some(false),
        Some(text) => return Err(format!("--screen is on or off, not {text}")),
    };
    if let Some(grain) = arguments.number("--grain", 0..=100)? {
        settings.film_grain = grain;
    }
    if let Some(zones) = arguments.text("--zones") {
        settings.zones = read_zones(zones)?;
    }
    let is_quiet = arguments.has("--quiet");
    let passes = Passes::read(&arguments)?;
    if let Passes::First { bitrate, stats } = passes {
        let input = arguments.input_only(NAME, "with --pass 1")?;
        let (mut video, expected) = open_video(input, &arguments)?;
        if !is_quiet {
            show_input(screen, &settings, input, &video, expected);
        }
        let start = Instant::now();
        let analysis = analyze(screen, &mut video, &settings, bitrate, expected, is_quiet)?;
        std::fs::write(stats, analysis.to_string())
            .map_err(|error| file_error("write", stats, &error))?;
        if is_quiet {
            let seconds = start.elapsed().as_secs_f64();
            screen.line(&format!("{} frames in {seconds:.2} seconds", analysis.frames()));
        }
        return Ok(());
    }

    let [input, output] = arguments.input_and_output(NAME)?;
    if input == "-" && matches!(passes, Passes::Both { .. }) {
        return Err(PIPE_ERROR.to_string());
    }
    let (mut video, mut expected) = open_video(input, &arguments)?;
    let mut encoder = Encoder::new(settings.clone()).map_err(|error| error.to_string())?;
    let writer: Box<dyn Write> = match output {
        "-" => Box::new(std::io::stdout().lock()),
        path => {
            let file = File::create(path).map_err(|error| file_error("write", path, &error))?;
            Box::new(BufWriter::new(file))
        }
    };
    let write_error = |error| file_error("write", output, &error);
    let mut writer =
        IvfWriter::new(writer, video.width, video.height, video.frame_rate).map_err(write_error)?;

    let mut analysis = None;
    if let Passes::Second { bitrate, stats } = passes {
        let text = std::fs::read_to_string(stats);
        let text = text.map_err(|error| file_error("open", stats, &error))?;
        let mut found: Analysis = text.parse().map_err(|error| format!("{stats}: {error}"))?;
        if let Some(bitrate) = bitrate {
            found.set_bits_per_second(1000 * bitrate).map_err(|error| error.to_string())?;
        }
        expected = Some(found.frames());
        analysis = Some(found);
    }
    if !is_quiet {
        show_input(screen, &settings, input, &video, expected);
    }
    let start = Instant::now();
    if let Passes::Both { bitrate } = passes {
        let found = analyze(screen, &mut video, &settings, bitrate, expected, is_quiet)?;
        expected = Some(found.frames());
        analysis = Some(found);
        (video, _) = open_video(input, &arguments)?;
    }
    if let Some(analysis) = &analysis {
        encoder = Encoder::with_analysis(settings.clone(), analysis)
            .map_err(|error| error.to_string())?;
    }
    let bitrate = analysis.map(|analysis| analysis.bits_per_second() as f64 / 1000.0);
    let second_start = Instant::now();
    let results = Mutex::new(Results::default());
    let mut frame = video.next_frame()?;
    let mut write = |packets: Vec<Packet>| {
        for packet in packets {
            writer.write(&packet.data)?;
            results.lock().unwrap_or_else(PoisonError::into_inner).add(&packet);
        }
        Ok(())
    };
    // The encoder knows the format from the first frame on, and does not start with it yet.
    if let Some(first) = &frame {
        write(encoder.encode(first).map_err(|error| error.to_string())?).map_err(write_error)?;
        frame = video.next_frame()?;
    }
    if !is_quiet {
        screen.fact("Output", if output == "-" { "to another program" } else { output });
        if let Some(info) = encoder.info() {
            screen.fact("", &describe_output(&info));
        }
        screen.fact("Settings", &describe_settings(&settings, bitrate));
        screen.line("");
    }

    let progress = encoder.progress();
    let frame_rate = video.frames_per_second();
    let mut shown = 0;
    let show = |screen: &mut Screen| {
        if is_quiet {
            return;
        }
        let results = *results.lock().unwrap_or_else(PoisonError::into_inner);
        let seconds = second_start.elapsed().as_secs_f64();
        let status = Status { done: progress.frames(), seconds, results, expected, frame_rate };
        if screen.is_terminal {
            screen.live(&status.live(screen));
        } else if status.step() > shown {
            shown = status.step();
            screen.line(&status.text(screen));
        }
    };
    shared::watch(screen, show, || {
        while let Some(next) = &frame {
            let packets = encoder.encode(next).map_err(|error| error.to_string())?;
            write(packets).map_err(write_error)?;
            frame = video.next_frame()?;
        }
        write(encoder.finish().map_err(|error| error.to_string())?).map_err(write_error)
    })?;
    writer.finish().map_err(write_error)?;

    let seconds = start.elapsed().as_secs_f64();
    let results = results.into_inner().unwrap_or_else(PoisonError::into_inner);
    if is_quiet {
        let Results { frames, bytes, .. } = results;
        screen.line(&format!("{frames} frames, {bytes} bytes in {seconds:.2} seconds"));
    } else {
        results.show(screen, seconds, &video, bitrate);
    }
    Ok(())
}

/// How often to go through the video, and what is known before.
enum Passes<'a> {
    /// Only once, with the same quantizer everywhere.
    One,
    /// Twice, to reach a number of kilobits per second.
    Both {
        bitrate: u64,
    },
    First {
        bitrate: u64,
        stats: &'a str,
    },
    /// This can have another bitrate than the first pass.
    Second {
        bitrate: Option<u64>,
        stats: &'a str,
    },
}

const PIPE_ERROR: &str = "\
--bitrate reads the video twice, but a pipe can only be read once.
Use two calls: --pass 1 --stats FILE, and then --pass 2 --stats FILE";

impl<'a> Passes<'a> {
    fn read(arguments: &'a Arguments) -> Result<Self, String> {
        let bitrate = arguments.number("--bitrate", 1..=10_000_000)?;
        let stats = arguments.text("--stats");
        let need_stats = || stats.ok_or("--pass needs a file, for example --stats video.txt");
        let passes = match (arguments.number("--pass", 1..=2)?, bitrate) {
            (Some(1), None) => return Err("--pass 1 needs a --bitrate".to_string()),
            (Some(1), Some(bitrate)) => Passes::First { bitrate, stats: need_stats()? },
            (Some(_), bitrate) => Passes::Second { bitrate, stats: need_stats()? },
            (None, _) if stats.is_some() => {
                return Err("--stats goes only with --pass 1 or --pass 2".to_string());
            }
            (None, Some(bitrate)) => Passes::Both { bitrate },
            (None, None) => return Ok(Passes::One),
        };
        if arguments.has("--quantizer") {
            return Err("a video has a --bitrate or a --quantizer, not both".to_string());
        }
        Ok(passes)
    }
}

/// Reads zones like those of x264, for example `0,99,q=60/500,599,b=1.5`.
fn read_zones(text: &str) -> Result<Vec<Zone>, String> {
    text.split('/').map(|zone| read_zone(zone).ok_or_else(|| explain_zone(zone))).collect()
}

fn read_zone(text: &str) -> Option<Zone> {
    let mut parts = text.split(',').map(str::trim);
    let (first, last) = (parts.next()?.parse().ok()?, parts.next()?.parse().ok()?);
    let quality = match parts.next()?.split_once('=')? {
        ("q", quantizer) => {
            ZoneQuality::Quantizer(quantizer.parse().ok().filter(|&number| number > 0)?)
        }
        ("b", factor) => {
            let factor: f32 = factor.parse().ok().filter(|f| (0.01..=100.0).contains(f))?;
            ZoneQuality::Percent((factor * 100.0).round() as u16)
        }
        _ => return None,
    };
    (first <= last && parts.next().is_none()).then_some(Zone { first, last, quality })
}

fn explain_zone(zone: &str) -> String {
    format!(
        "the zone {zone} is not right. It needs the first and the last frame, and then\n\
         a quantizer from 1 to 255 or a factor from 0.01 to 100: 0,99,q=60 or 0,99,b=1.5"
    )
}

/// A file or the standard input
type Input = BufReader<Box<dyn Read>>;

/// Opens a file or the standard input. Also gives the number of frames if it is known.
fn open_video(
    input: &str,
    arguments: &Arguments,
) -> Result<(RawVideo<Input>, Option<usize>), String> {
    let (reader, file_size): (Box<dyn Read>, u64) = match input {
        "-" => (Box::new(std::io::stdin().lock()), 0),
        path => {
            let file = File::open(path).map_err(|error| file_error("open", path, &error))?;
            let size = file.metadata().map_or(0, |facts| facts.len());
            (Box::new(file), size)
        }
    };
    let video = RawVideo::open(BufReader::new(reader), input)?;
    let expected = arguments.number("--frames", 1..=usize::MAX)?;
    let expected = expected.or(video.count_frames(file_size));
    Ok((video, expected))
}

fn show_input(
    screen: &mut Screen,
    settings: &EncoderSettings,
    input: &str,
    video: &RawVideo<impl BufRead>,
    expected: Option<usize>,
) {
    screen.title(NAME, settings.threads);
    screen.fact("Input", if input == "-" { "from another program" } else { input });
    screen.fact("", &video.describe(expected));
}

/// Does the first of two passes.
fn analyze(
    screen: &mut Screen,
    video: &mut RawVideo<impl BufRead>,
    settings: &EncoderSettings,
    bitrate: u64,
    expected: Option<usize>,
    is_quiet: bool,
) -> Result<Analysis, String> {
    let start = Instant::now();
    let frame_rate = match video.frame_rate {
        (0, _) | (_, 0) => (25, 1),
        known => known,
    };
    let mut pass = FirstPass::new(settings.clone(), 1000 * bitrate, frame_rate)
        .map_err(|error| error.to_string())?;
    let progress = pass.progress();
    let frame_rate = video.frames_per_second();
    let show = |screen: &mut Screen| {
        // Without a terminal, the line at the end is enough.
        if !is_quiet && screen.is_terminal {
            let seconds = start.elapsed().as_secs_f64();
            let results = Results::default();
            let status = Status { done: progress.frames(), seconds, results, expected, frame_rate };
            screen.live(&status.live(screen));
        }
    };
    let analysis = shared::watch(screen, show, || {
        while let Some(frame) = video.next_frame()? {
            pass.add(&frame).map_err(|error| error.to_string())?;
        }
        pass.finish().map_err(|error| error.to_string())
    })?;
    if !is_quiet {
        let seconds = start.elapsed().as_secs_f64();
        let speed = analysis.frames() as f64 / seconds.max(1e-9);
        screen.fact("Pass 1", &format!("done in {}, {speed:.1} fps", duration(seconds)));
    }
    Ok(analysis)
}

/// For example `AV1 Main profile, level 4.0, 4:2:0, 10 bits`.
fn describe_output(info: &StreamInfo) -> String {
    let profile = ["Main", "High", "Professional"][usize::from(info.profile.min(2))];
    let level = match info.level {
        31 => "no level".to_string(),
        level => format!("level {}.{}", 2 + level / 4, level % 4),
    };
    let layout = layout_name(info.layout);
    format!("AV1 {profile} profile, {level}, {layout}, {} bits", info.bit_depth)
}

/// The most important settings, and all others that were changed.
fn describe_settings(settings: &EncoderSettings, bitrate: Option<f64>) -> String {
    let quality = match bitrate {
        Some(bitrate) => format!("{bitrate:.0} kb/s"),
        None => format!("quantizer {}", settings.quantizer),
    };
    let mut text = format!("{quality}, speed {}", settings.speed);
    if !settings.zones.is_empty() {
        text += &format!(", {}", count(settings.zones.len(), "zone"));
    }
    if let Some(is_on) = settings.screen_content {
        text += if is_on { ", screen tools on" } else { ", screen tools off" };
    }
    if settings.film_grain > 0 {
        text += &format!(", film grain {} %", settings.film_grain);
    }
    text
}

/// What the packets so far have in common.
#[derive(Clone, Copy, Default)]
struct Results {
    frames: usize,
    bytes: usize,
    layers: [Layer; 8],
}

/// The frames of a layer.
#[derive(Clone, Copy, Default)]
struct Layer {
    frames: usize,
    bytes: usize,
    /// The sum of all quantizers.
    quantizers: usize,
}

impl Results {
    fn add(&mut self, packet: &Packet) {
        self.frames += 1;
        self.bytes += packet.data.len();
        for &EncodedFrame { layer, quantizer, size, .. } in &packet.contents {
            let layer = &mut self.layers[layer.min(7)];
            layer.frames += 1;
            layer.bytes += size;
            layer.quantizers += usize::from(quantizer);
        }
    }

    /// The number of kilobits per second of video.
    fn rate(&self, frame_rate: f64) -> f64 {
        self.bytes as f64 * 8.0 / 1000.0 * frame_rate / self.frames.max(1) as f64
    }

    /// `bitrate` is the number of kilobits per second that the video should have.
    fn show(
        &self,
        screen: &mut Screen,
        seconds: f64,
        video: &RawVideo<impl BufRead>,
        bitrate: Option<f64>,
    ) {
        let frame_rate = video.frames_per_second();
        let speed = self.frames as f64 / seconds.max(1e-9);
        let done = screen.paint(Style::Good, "Done");
        let time = screen.paint(Style::Strong, &duration(seconds));
        let fps = screen.paint(Style::Strong, &format!("{speed:.1} fps"));
        screen.line(&format!("{done} in {time}, {fps}, {:.2}x real time", speed / frame_rate));
        if self.frames == 0 {
            screen.fact("Size", "the input has no frames");
            return;
        }
        let bytes = self.bytes as f64;
        let pixels = (self.frames * video.width * video.height) as f64;
        let raw = (self.frames * video.frame_size()) as f64;
        screen.fact(
            "Size",
            &format!(
                "{}, {:.0} kb/s, {:.3} bits per pixel, 1/{:.0} of the input",
                screen.paint(Style::Strong, &size(bytes)),
                self.rate(frame_rate),
                bytes * 8.0 / pixels,
                raw / bytes
            ),
        );
        if let Some(bitrate) = bitrate {
            let change = 100.0 * (self.rate(frame_rate) / bitrate - 1.0);
            let word = if change < 0.0 { "less" } else { "more" };
            let text = format!("{bitrate:.0} kb/s, the video has {:.1} % {word}", change.abs());
            screen.fact("Target", &text);
        }
        screen.line("");
        let title = "Frames      Count  Quantizer  Each needs  Share of the file";
        screen.line(&screen.paint(Style::Weak, title));
        let all: usize = self.layers.iter().map(|layer| layer.bytes).sum();
        for (i, layer) in self.layers.iter().enumerate().filter(|(_, layer)| layer.frames > 0) {
            let name = if i == 0 { "Key".to_string() } else { format!("Layer {i}") };
            let quantizer = layer.quantizers as f64 / layer.frames as f64;
            let each = size(layer.bytes as f64 / layer.frames as f64);
            let share = layer.bytes as f64 / all as f64;
            // Even the largest part leaves some space at the end of the line.
            let bar = screen.paint(Style::Good, &"█".repeat((share * 30.0).round() as usize));
            let line = format!(
                "{name:10}  {:5}  {quantizer:9.0}  {each:>10}  {:3.0} %  {bar}",
                layer.frames,
                share * 100.0
            );
            screen.line(line.trim_end());
        }
    }
}

/// How far the work is.
struct Status {
    /// The number of frames that are encoded. Not all of them are in packets yet.
    done: usize,
    seconds: f64,
    results: Results,
    /// The number of all frames.
    expected: Option<usize>,
    frame_rate: f64,
}

impl Status {
    /// The number of all frames, as long as it can be right.
    fn expected(&self) -> Option<usize> {
        self.expected.filter(|&expected| self.done <= expected)
    }

    /// Changes when it is time for another line: at each tenth, or after 30 seconds.
    fn step(&self) -> usize {
        match self.expected {
            // The summary comes at the end.
            Some(expected) => (10 * self.done / expected).min(9),
            None => (self.seconds / 30.0) as usize,
        }
    }

    fn live(&self, screen: &Screen) -> String {
        match self.expected() {
            _ if self.done == 0 => screen.paint(Style::Weak, "Looking at the first frames"),
            Some(expected) => screen
                .bar(self.done as f64 / expected as f64, &self.after_percent(screen, expected)),
            None => self.text(screen),
        }
    }

    /// The same without a bar.
    fn text(&self, screen: &Screen) -> String {
        let speed = self.done as f64 / self.seconds;
        if let Some(expected) = self.expected() {
            let percent = 100 * self.done / expected;
            return format!("{percent:3} %  {}", self.after_percent(screen, expected));
        }
        let mut text = format!(
            "{:4} frames  {} of video  {}  {:.2}x",
            self.done,
            clock(self.done as f64 / self.frame_rate),
            screen.paint(Style::Strong, &format!("{speed:.1} fps")),
            speed / self.frame_rate
        );
        // A single key frame says nothing about those that follow.
        if self.results.frames > 1 {
            let rate = self.results.rate(self.frame_rate);
            text += &format!("  {rate:4.0} kb/s  {}", size(self.results.bytes as f64));
        }
        text
    }

    fn after_percent(&self, screen: &Screen, expected: usize) -> String {
        let speed = self.done as f64 / self.seconds;
        let digits = expected.to_string().len();
        let mut text = format!(
            "{:digits$}/{expected}  {}  {} left",
            self.done,
            screen.paint(Style::Strong, &format!("{speed:.1} fps")),
            clock(((expected - self.done) as f64 / speed.max(1e-9)).ceil())
        );
        // A single key frame says nothing about those that follow.
        if self.results.frames > 1 {
            let all = self.results.bytes as f64 / self.results.frames as f64 * expected as f64;
            let rate = self.results.rate(self.frame_rate);
            text += &format!("  {rate:4.0} kb/s  ~{}", size(all));
        }
        text
    }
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
    /// The number of bytes in front of the first frame.
    start: usize,
    /// The number of frames so far.
    count: usize,
    /// The bytes of the last frame, and its samples if they have more than 8 bits. Their memory is
    /// used again.
    bytes: Vec<u8>,
    samples: Vec<u16>,
}

impl<R: BufRead> RawVideo<R> {
    /// Reads the first line of the file. It has a letter in front of each value.
    fn open(mut input: R, path: &str) -> Result<Self, String> {
        let mut line = String::new();
        // Other files are often not text at all.
        let start = input.by_ref().take(1000).read_line(&mut line).unwrap_or(0);
        let mut fields = line.split_whitespace();
        if fields.next() != Some("YUV4MPEG2") {
            return Err(explain_format(path));
        }
        let (mut width, mut height, mut frame_rate) = (0, 0, (25, 1));
        let mut format = "420jpeg";
        let mut color = ColorInfo::default();
        for field in fields {
            if let Some(value) = field.strip_prefix('W') {
                width = value.parse().map_err(|_| "the width of the input is damaged")?;
            } else if let Some(value) = field.strip_prefix('H') {
                height = value.parse().map_err(|_| "the height of the input is damaged")?;
            } else if let Some(value) = field.strip_prefix('F') {
                let numbers = value.split_once(':');
                let numbers = numbers.and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?)));
                frame_rate = numbers.ok_or("the frame rate of the input is damaged")?;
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
            return Err(format!("the format {format} is not supported"));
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
        Ok(RawVideo {
            input,
            width,
            height,
            bit_depth,
            layout,
            color,
            frame_rate,
            start,
            count: 0,
            bytes: Vec::new(),
            samples: Vec::new(),
        })
    }

    /// The width and the height of a plane.
    fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (shift_x, shift_y) = if plane > 0 { self.layout.shifts() } else { (0, 0) };
        ((self.width + shift_x) >> shift_x, (self.height + shift_y) >> shift_y)
    }

    /// The number of bytes that the samples of a frame need.
    fn frame_size(&self) -> usize {
        let samples = (0..self.layout.planes()).map(|plane| {
            let (width, height) = self.plane_size(plane);
            width * height
        });
        samples.sum::<usize>() * if self.bit_depth > 8 { 2 } else { 1 }
    }

    /// The number of frames in a file with so many bytes. There is a short line in front of each.
    fn count_frames(&self, file_size: u64) -> Option<usize> {
        let bytes = file_size.checked_sub(self.start as u64)?;
        let count = bytes / ("FRAME\n".len() + self.frame_size()) as u64;
        usize::try_from(count).ok().filter(|&count| count > 0)
    }

    /// The frame rate. It can be unknown, and is 25 then, as in FFmpeg.
    fn frames_per_second(&self) -> f64 {
        let (numerator, denominator) = self.frame_rate;
        match numerator > 0 && denominator > 0 {
            true => f64::from(numerator) / f64::from(denominator),
            false => 25.0,
        }
    }

    /// For example `1920x1080, 23.976 fps, 4:2:0, 8 bits, 288 frames, 0:12`.
    fn describe(&self, expected: Option<usize>) -> String {
        let (width, height, layout) = (self.width, self.height, layout_name(self.layout));
        let frame_rate = self.frames_per_second();
        let rounded = (frame_rate * 1000.0).round() / 1000.0;
        let mut text =
            format!("{width}x{height}, {rounded} fps, {layout}, {} bits", self.bit_depth);
        if let Some(expected) = expected {
            let length = clock(expected as f64 / frame_rate);
            text += &format!(", {}, {length}", count(expected, "frame"));
        }
        text
    }

    fn next_frame(&mut self) -> Result<Option<Frame>, String> {
        let number = self.count + 1;
        let read_error = |error: std::io::Error| match error.kind() {
            ErrorKind::UnexpectedEof => format!("the input ends in the middle of frame {number}"),
            _ => format!("cannot read frame {number}: {error}"),
        };
        let mut line = String::new();
        if self.input.by_ref().take(1000).read_line(&mut line).map_err(read_error)? == 0 {
            return Ok(None);
        }
        if !line.starts_with("FRAME") {
            return Err(format!("the input is damaged at frame {number}"));
        }
        self.bytes.resize(self.frame_size(), 0);
        self.input.read_exact(&mut self.bytes).map_err(read_error)?;
        let frame = if self.bit_depth > 8 {
            let (pairs, _) = self.bytes.as_chunks();
            self.samples.clear();
            self.samples.extend(pairs.iter().copied().map(u16::from_le_bytes));
            self.make_frame(&self.samples)
        } else {
            self.make_frame(&self.bytes)
        };
        self.count += 1;
        frame.map(Some).map_err(|error| error.to_string())
    }

    /// Makes a frame from the samples of all planes, one plane after the other.
    fn make_frame<S: Copy + Into<u16>>(&self, mut samples: &[S]) -> Result<Frame, EncodeError> {
        let planes: Vec<&[S]> = (0..self.layout.planes())
            .filter_map(|plane| {
                let (width, height) = self.plane_size(plane);
                samples.split_off(..width * height)
            })
            .collect();
        Frame::new(self.width, self.height, self.bit_depth, self.layout, self.color, &planes)
    }
}

/// Tells how to turn an input into the right format.
fn explain_format(path: &str) -> String {
    if path == "-" {
        let mut text = "the input is not a y4m video".to_string();
        if cfg!(windows) {
            // It takes the data for text, and changes it.
            text += ". PowerShell before version 7.4 damages data\n\
                     between programs. Use the Command Prompt, or a newer PowerShell.";
        }
        return text;
    }
    format!(
        "{path} is not a y4m file. FFmpeg can turn it into one:\n\n  \
         ffmpeg -v error -i {path} -strict -1 -f yuv4mpegpipe - | {NAME} - output.ivf"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(arguments: &[&str]) -> Result<Arguments, String> {
        Arguments::read(arguments.iter().map(|text| text.to_string()), &OPTIONS)
    }

    #[test]
    fn options_can_be_anywhere() {
        let arguments = read(&["--speed", "6", "-", "--quiet", "out.ivf", "--grain=50"]).unwrap();
        assert_eq!(arguments.input_and_output(NAME), Ok(["-", "out.ivf"]));
        assert!(arguments.has("--quiet") && !arguments.has("--bits"));
        assert_eq!(arguments.number("--speed", 0..=7), Ok(Some(6)));
        assert_eq!(arguments.number("--grain", 0..=100), Ok(Some(50)));
        assert_eq!(arguments.number("--quantizer", 1..=255), Ok(None::<u8>));
    }

    #[test]
    fn wrong_options_are_explained() {
        let error = |arguments: &[&str]| read(arguments).err().unwrap();
        assert_eq!(error(&["--sped", "6"]), "there is no option --sped. Did you mean --speed?");
        assert_eq!(error(&["--lossless"]), "there is no option --lossless");
        assert_eq!(error(&["a", "b", "--speed"]), "--speed needs a value");
        let number = |text| read(&["--speed", text]).unwrap().number("--speed", 0..=7u8);
        assert_eq!(number("12").unwrap_err(), "--speed goes from 0 to 7, not 12");
        assert_eq!(number("fast").unwrap_err(), "--speed goes from 0 to 7, not fast");
        assert!(read(&["a.y4m"]).unwrap().input_and_output(NAME).is_err());
    }

    #[test]
    fn zones_are_read() {
        let zone = |first, last, quality| Zone { first, last, quality };
        assert_eq!(
            read_zones("0,99,q=60/500,599,b=1.5").unwrap(),
            [zone(0, 99, ZoneQuality::Quantizer(60)), zone(500, 599, ZoneQuality::Percent(150))]
        );
        let wrong = ["", "5", "5,9", "9,5,q=60", "0,9,q=0", "0,9,q=256", "0,9,b=0", "0,9,b=x"];
        for text in wrong.into_iter().chain(["0,9,c=1", "0,9,q=60,b=2", "0,9,q=60/", "-1,9,b=2"]) {
            assert!(read_zones(text).is_err(), "{text}");
        }
    }

    #[test]
    fn passes_need_the_right_options() {
        let passes = |arguments: &[&str]| Passes::read(&read(arguments).unwrap()).map(|_| ());
        for good in [
            &["--quantizer", "60"][..],
            &["--bitrate", "900"],
            &["--bitrate", "900", "--pass", "1", "--stats", "a"],
            &["--bitrate", "900", "--pass", "2", "--stats", "a"],
            &["--pass", "2", "--stats", "a"],
        ] {
            assert_eq!(passes(good), Ok(()), "{good:?}");
        }
        for wrong in [
            &["--bitrate", "0"][..],
            &["--bitrate", "900", "--quantizer", "60"],
            &["--bitrate", "900", "--stats", "a"],
            &["--bitrate", "900", "--pass", "1"],
            &["--pass", "1", "--stats", "a"],
            &["--pass", "3", "--stats", "a"],
            &["--pass", "2", "--stats", "a", "--quantizer", "60"],
        ] {
            assert!(passes(wrong).is_err(), "{wrong:?}");
        }
    }

    #[test]
    fn the_length_comes_from_the_size_of_the_file() {
        let mut file = b"YUV4MPEG2 W5 H3 F24000:1001 C420p10\n".to_vec();
        for _ in 0..2 {
            file.extend(b"FRAME\n");
            file.extend([0; 2 * (15 + 6 + 6)]);
        }
        let length = file.len() as u64;
        let mut video = RawVideo::open(file.as_slice(), "a.y4m").unwrap();
        assert_eq!(video.count_frames(length), Some(2));
        assert_eq!(video.count_frames(0), None);
        assert_eq!(video.describe(Some(2)), "5x3, 23.976 fps, 4:2:0, 10 bits, 2 frames, 0:00");
        assert!(video.next_frame().unwrap().is_some() && video.next_frame().unwrap().is_some());
        assert!(video.next_frame().unwrap().is_none());

        let mut video = RawVideo::open(&file[..file.len() - 1], "a.y4m").unwrap();
        video.next_frame().unwrap();
        assert_eq!(video.next_frame().err().unwrap(), "the input ends in the middle of frame 2");
        assert!(RawVideo::open(&b"\x1a\x45\xdf\xa3"[..], "a.mkv").is_err());
    }

    #[test]
    fn live_lines_fit_in_a_small_terminal() {
        let screen = Screen::new();
        for (done, expected, bytes) in [(1, 9, 90), (172_000, 172_800, 40_000_000_000)] {
            let results = Results { frames: done, bytes, ..Results::default() };
            for expected in [Some(expected), None] {
                let frame_rate = 23.976;
                let status = Status { done, seconds: 90_000.0, results, expected, frame_rate };
                let line = status.live(&screen);
                assert!(line.chars().count() < 80, "{line}");
            }
        }
    }
}
