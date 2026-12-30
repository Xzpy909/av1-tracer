//! Encodes a JPEG, PPM, PGM or PAM file as an AVIF image.
//!
//! Usage: `ppm2avif [OPTIONS] INPUT OUTPUT`. JPEG photos keep their metadata and the gain map for HDR
//! screens. FFmpeg can make the input from any other image:
//!
//! ```text
//! ffmpeg -i input.png output.pam
//! ```
//!
//! `--help` explains the options.

mod shared;

use av1_tracer::avif::{
    self, jpeg, EncodeOptions, GainMap, GainMapOptions, Image, ImageContent, ImageProgress,
    Options, Pixels, Upsampling,
};
use av1_tracer::{ChromaLayout, ColorInfo, DecodeError, EncoderSettings};
use shared::{duration, file_error, layout_name, size, Arguments, Screen, Style};
use std::process::ExitCode;
use std::time::Instant;

const NAME: &str = "ppm2avif";

/// All options, and whether there is a value behind them.
const OPTIONS: [(&str, bool); 10] = [
    ("--quality", true),
    ("--lossless", false),
    ("--speed", true),
    ("--420", false),
    ("--bits", true),
    ("--grain", true),
    ("--hdr", true),
    ("--hdr-color", true),
    ("--no-gain-map", false),
    ("--quiet", false),
];

const HELP: &str = "\
Encodes a JPEG, PPM, PGM or PAM image as an AVIF file.

ppm2avif [OPTIONS] INPUT OUTPUT

Picture
  --quality 0-100     100 loses nothing, but needs much more data. Default: 80
  --lossless          The same as --quality 100
  --speed 0-MAX_SPEED         0 makes the smallest files, MAX_SPEED is the fastest. Default: 2
  --420               Smaller files, but colored edges get blurry. JPEG files keep
                      their own layout, which is often this one
  --bits 8|10|12      Bits per sample. Default: as the input
  --grain 0-100       Percent of the lost noise that viewers add. Default: 0

HDR screens
  The gain map of a JPEG photo (Ultra HDR, iPhone) is kept
  --no-gain-map       Leave it out
  --hdr FILE          The same picture for HDR screens. The file gets a gain map
                      from it, and other screens still show INPUT.
                      Chrome ignores the map if INPUT is stored with 10 bits
  --hdr-color NAME    The colors of that file: bt2020, p3 or srgb, then -pq or
                      -hlg. Default: bt2020-pq

Output
  --quiet             Only one line at the end
  --help, --version

Any other image:
  ffmpeg -v error -i in.png image.pam
  ffmpeg -v error -i hdr.avif -pix_fmt rgb48 hdr.ppm";

fn main() -> ExitCode {
    let help = HELP.replace("MAX_SPEED", &EncoderSettings::MAX_SPEED.to_string());
    shared::run(NAME, &help, run)
}

fn run(screen: &mut Screen) -> Result<(), String> {
    let arguments = Arguments::read(std::env::args().skip(1), &OPTIONS)?;
    let mut options = EncodeOptions::default();
    if let Some(quality) = arguments.number("--quality", 0..=100)? {
        options.quality = quality;
    }
    options.lossless = arguments.has("--lossless");
    if let Some(speed) = arguments.number("--speed", 0..=EncoderSettings::MAX_SPEED)? {
        options.speed = speed;
    }
    if arguments.has("--420") {
        options.layout = Some(ChromaLayout::Yuv420);
    }
    options.bit_depth = arguments.bits()?;
    if let Some(grain) = arguments.number("--grain", 0..=100)? {
        options.film_grain = grain;
    }
    let is_quiet = arguments.has("--quiet");
    let [input, output] = arguments.input_and_output(NAME)?;

    let hdr_color = hdr_color(arguments.text("--hdr-color"))?;

    let file = std::fs::read(input).map_err(|error| file_error("open", input, &error))?;
    let image = if jpeg::is_jpeg(&file) {
        open_jpeg(&file, &mut options, !arguments.has("--no-gain-map"))
            .map_err(|error| format!("{input} cannot be read: {error}"))?
    } else {
        read_image(file).ok_or_else(|| wrong_format(input))?
    };
    if !is_quiet {
        let (width, height, bits) = (image.width, image.height, image.bit_depth);
        let channels = ["gray", "gray with alpha", "RGB", "RGB with alpha"];
        let channels = channels[(image.channels as usize).clamp(1, 4) - 1];
        screen.title(NAME, options.threads);
        screen.fact("Input", &format!("{input}, {width}x{height}, {channels}, {bits} bits"));
    }

    let start = Instant::now();
    if let Some(hdr) = arguments.text("--hdr") {
        let hdr = Image { color: hdr_color, ..open_image(hdr)? };
        let gain_map = GainMap::new(&image, &hdr, &GainMapOptions::default());
        options.gain_map = Some(gain_map.map_err(|error| error.to_string())?);
    }
    let progress = ImageProgress::default();
    let mut has_facts = is_quiet;
    let mut show = |screen: &mut Screen| {
        if !has_facts {
            has_facts = show_facts(screen, output, &options, &progress);
        }
        let seconds = start.elapsed().as_secs_f64();
        // Most images are ready before anybody can read this.
        if has_facts && !is_quiet && screen.is_terminal && seconds > 0.5 {
            let share = f64::from(progress.share());
            let text = match share {
                ..1.0 if share > 0.05 => {
                    let left = shared::clock((seconds / share - seconds).ceil());
                    format!("choosing blocks  {left} left")
                }
                ..1.0 => "choosing blocks".to_string(),
                _ => "filters".to_string(),
            };
            // The filters take some time too, so it is not finished yet.
            screen.live(&screen.bar(0.97 * share, &text));
        }
    };
    let file = shared::watch(screen, &mut show, || {
        avif::encode_with_progress(&image, &options, &progress)
    });
    let file = file.map_err(|error| error.to_string())?;
    let seconds = start.elapsed().as_secs_f64();
    show(screen);
    screen.clear();
    std::fs::write(output, &file).map_err(|error| file_error("write", output, &error))?;

    let bytes = file.len();
    if is_quiet {
        screen.line(&format!("{bytes} bytes in {seconds:.2} seconds"));
        return Ok(());
    }
    let pixels = f64::from(image.width) * f64::from(image.height);
    let done = screen.paint(Style::Good, "Done");
    let time = screen.paint(Style::Strong, &duration(seconds));
    screen.line(&format!("{done} in {time}, {:.1} megapixels per second", pixels / 1e6 / seconds));
    let raw = pixels * f64::from(image.channels) * if image.bit_depth > 8 { 2.0 } else { 1.0 };
    let (bytes, text) = (bytes as f64, screen.paint(Style::Strong, &size(bytes as f64)));
    let (rate, ratio) = (bytes * 8.0 / pixels, raw / bytes);
    let ratio =
        if ratio >= 1.0 { format!(", 1/{ratio:.0} of the raw image") } else { String::new() };
    screen.fact("Size", &format!("{text}, {rate:.3} bits per pixel{ratio}"));
    Ok(())
}

/// Shows how the image is stored, and tells whether this is known yet.
fn show_facts(
    screen: &mut Screen,
    output: &str,
    options: &EncodeOptions,
    progress: &ImageProgress,
) -> bool {
    let (Some(format), Some(content)) = (progress.format(), progress.content()) else {
        return false;
    };
    let (layout, bits) = (layout_name(format.layout), format.bit_depth);
    let alpha = if format.has_alpha { ", transparency" } else { "" };
    screen.fact("Output", &format!("{output}, {layout}, {bits} bits{alpha}"));
    let quality = match (format.is_lossless, options.quality) {
        (true, _) => "lossless".to_string(),
        (false, 100) => "quality 100 (not lossless)".to_string(),
        (false, quality) => format!("quality {quality}"),
    };
    let grain = match options.film_grain {
        0 => String::new(),
        _ if format.is_lossless => String::new(),
        percent => format!(", film grain {percent} %"),
    };
    screen.fact("Settings", &format!("{quality}, speed {}{grain}", options.speed));
    let content = match content {
        ImageContent::Photo => "photo",
        ImageContent::FormerJpeg => "photo that was a JPEG before",
        ImageContent::Drawing => "drawing",
        ImageContent::Screenshot => "text or few colors",
        _ => "other",
    };
    screen.fact("Content", content);
    if let Some(gain_map) = &options.gain_map {
        // For example, twice as bright as white
        let times = gain_map.alternate_headroom.exp2();
        screen.fact("Gain map", &format!("for HDR screens, up to {times:.1} times as bright"));
    }
    screen.line("");
    true
}

/// The colors that a name like `bt2020-pq` stands for.
fn hdr_color(name: Option<&str>) -> Result<ColorInfo, String> {
    let name = name.unwrap_or("bt2020-pq");
    let find = || {
        let (primaries, transfer) = name.split_once('-')?;
        let (primaries, matrix) = match primaries {
            "bt2020" => (9, 9),
            "p3" => (12, 6),
            "srgb" => (1, 6),
            _ => return None,
        };
        let transfer = match transfer {
            "pq" => 16,
            "hlg" => 18,
            _ => return None,
        };
        Some(ColorInfo { primaries, transfer, matrix, ..ColorInfo::HDR })
    };
    let error = || format!("--hdr-color is bt2020, p3 or srgb, then -pq or -hlg, not {name}");
    find().ok_or_else(error)
}

fn open_image(name: &str) -> Result<Image, String> {
    let data = std::fs::read(name).map_err(|error| file_error("open", name, &error))?;
    read_image(data).ok_or_else(|| wrong_format(name))
}

fn wrong_format(name: &str) -> String {
    format!(
        "{name} is not a JPEG, PPM, PGM or PAM file. FFmpeg can turn it into one:\n\n  \
         ffmpeg -v error -i {name} image.pam"
    )
}

/// Reads a photo, and puts what belongs to it into the options.
fn open_jpeg(
    file: &[u8],
    options: &mut EncodeOptions,
    with_gain_map: bool,
) -> Result<Image, DecodeError> {
    let info = jpeg::read_info(file)?;
    let mut settings = Options::default();
    // More color samples would only make the file larger. But without any loss, the pixels must stay
    // as they are, and gray images do not need a choice.
    let is_smaller = matches!(info.layout, ChromaLayout::Yuv420 | ChromaLayout::Yuv422);
    if is_smaller && !options.lossless && options.quality < 100 {
        options.layout = options.layout.or(Some(info.layout));
        settings.upsampling = Upsampling::Nearest;
    }
    if with_gain_map {
        options.gain_map = jpeg::decode_gain_map(file)?;
    }
    options.exif = jpeg::read_exif(file)?;
    options.xmp = jpeg::read_xmp(file)?;
    jpeg::decode_with(file, &settings)
}

fn read_image(mut file: Vec<u8>) -> Option<Image> {
    let mut reader = Reader { rest: &file };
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
        // The pixels keep their memory, because it takes long to get so much new one.
        let start = file.len() - reader.rest.len();
        file.drain(..start);
        file.truncate(count);
        if file.len() < count {
            return None;
        }
        Pixels::U8(file)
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
