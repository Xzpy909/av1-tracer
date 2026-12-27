//! What the programs that encode have in common: reading options, and showing text in a terminal.

use std::io::{IsTerminal, Write};
use std::ops::RangeInclusive;
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Duration;

/// All lines are shorter than those of the smallest usual terminal, except if a file has a long
/// name.
const WIDTH: usize = 79;

/// The options and files that a program was started with.
pub struct Arguments {
    options: Vec<(&'static str, String)>,
    pub files: Vec<String>,
}

impl Arguments {
    /// Sorts what comes after the name of the program. `names` has all options, and whether there
    /// is a value behind them.
    pub fn read(
        arguments: impl Iterator<Item = String>,
        names: &[(&'static str, bool)],
    ) -> Result<Self, String> {
        let (mut options, mut files) = (Vec::new(), Vec::new());
        let mut arguments = arguments;
        while let Some(argument) = arguments.next() {
            // A single `-` stands for the standard input or output.
            if !argument.starts_with('-') || argument == "-" {
                files.push(argument);
                continue;
            }
            let (name, value) = match argument.split_once('=') {
                Some((name, value)) => (name, Some(value.to_string())),
                None => (argument.as_str(), None),
            };
            let Some(&(name, has_value)) = names.iter().find(|known| known.0 == name) else {
                let near = names.iter().map(|known| known.0).min_by_key(|known| edits(known, name));
                let near = near.filter(|known| edits(known, name) <= 2);
                let guess = near.map(|known| format!(". Did you mean {known}?"));
                return Err(format!("there is no option {name}{}", guess.unwrap_or_default()));
            };
            let value = match (has_value, value) {
                (true, value) => value.or_else(|| arguments.next()),
                (false, None) => Some(String::new()),
                (false, Some(_)) => return Err(format!("{name} has no value")),
            };
            options.push((name, value.ok_or_else(|| format!("{name} needs a value"))?));
        }
        Ok(Arguments { options, files })
    }

    pub fn has(&self, name: &str) -> bool {
        self.text(name).is_some()
    }

    /// The value of an option. If it is there several times, the last one counts.
    pub fn text(&self, name: &str) -> Option<&str> {
        self.options.iter().rev().find(|option| option.0 == name).map(|option| option.1.as_str())
    }

    /// The value of an option that is a number.
    pub fn number<T: Copy + FromStr + PartialOrd + std::fmt::Display>(
        &self,
        name: &str,
        range: RangeInclusive<T>,
    ) -> Result<Option<T>, String> {
        let Some(text) = self.text(name) else { return Ok(None) };
        let number = text.parse().ok().filter(|number| range.contains(number));
        let (first, last) = (range.start(), range.end());
        number.map(Some).ok_or_else(|| format!("{name} goes from {first} to {last}, not {text}"))
    }

    /// The number of bits per sample.
    pub fn bits(&self) -> Result<Option<u8>, String> {
        match self.text("--bits") {
            None => Ok(None),
            Some("8") => Ok(Some(8)),
            Some("10") => Ok(Some(10)),
            Some("12") => Ok(Some(12)),
            Some(text) => Err(format!("--bits is 8, 10 or 12, not {text}")),
        }
    }

    /// The names of the input and the output.
    pub fn input_and_output(&self, program: &str) -> Result<[&str; 2], String> {
        match self.files.as_slice() {
            [input, output] => Ok([input, output]),
            files => Err(format!(
                "one input and one output are needed, not {} files. See {program} --help",
                files.len()
            )),
        }
    }

    /// The name of the input, if there is no output. `when` says why.
    #[allow(dead_code)] // Images always have an output.
    pub fn input_only(&self, program: &str, when: &str) -> Result<&str, String> {
        match self.files.as_slice() {
            [input] => Ok(input),
            files => Err(format!(
                "only an input is needed {when}, not {} files. See {program} --help",
                files.len()
            )),
        }
    }
}

/// How many letters have to be changed, added or removed to get from one word to another.
fn edits(from: &str, to: &str) -> usize {
    let mut row: Vec<usize> = (0..=to.len()).collect();
    for (i, a) in from.bytes().enumerate() {
        let mut corner = i;
        row[0] = i + 1;
        for (j, b) in to.bytes().enumerate() {
            let best = (corner + usize::from(a != b)).min(row[j] + 1).min(row[j + 1] + 1);
            corner = std::mem::replace(&mut row[j + 1], best);
        }
    }
    row[to.len()]
}

#[derive(Clone, Copy)]
pub enum Style {
    Strong,
    Weak,
    Name,
    Good,
    Bad,
}

/// Shows text on the standard error output, because the standard output can be a video.
pub struct Screen {
    /// Whether a person sees it. Otherwise it goes to a file, or to a program that does not say that
    /// it shows the text like a terminal.
    pub is_terminal: bool,
    has_colors: bool,
    /// The number of characters in the line that is replaced again and again.
    live: usize,
}

impl Screen {
    pub fn new() -> Self {
        let is_set = |name| std::env::var_os(name).is_some_and(|value| !value.is_empty());
        let is_replaced = is_set("AV1_TRACER_TERMINAL");
        let is_terminal = is_replaced || std::io::stderr().is_terminal();
        let has_colors = is_terminal && !is_set("NO_COLOR") && (is_replaced || allow_colors());
        Screen { is_terminal, has_colors, live: 0 }
    }

    pub fn paint(&self, style: Style, text: &str) -> String {
        if !self.has_colors {
            return text.to_string();
        }
        let code = match style {
            Style::Strong => "1",
            Style::Weak => "90",
            Style::Name => "36",
            Style::Good => "32",
            Style::Bad => "91",
        };
        format!("\x1b[{code}m{text}\x1b[0m")
    }

    /// Adds a line. It takes the place of the live one, if there is one.
    pub fn line(&mut self, text: &str) {
        self.clear();
        // There is nobody to tell if this does not work.
        let _ = writeln!(std::io::stderr(), "{text}");
    }

    /// Adds a line with a name in front. Without a name, it belongs to the one before.
    pub fn fact(&mut self, name: &str, text: &str) {
        let name = self.paint(Style::Name, &format!("{name:10}"));
        self.line(&format!("{name}{text}"));
    }

    /// Replaces the live line. Its end is filled with spaces, which works in all terminals.
    pub fn live(&mut self, text: &str) {
        let length = visible_length(text);
        let rest = self.live.saturating_sub(length);
        let _ = write!(std::io::stderr(), "\r{text}{:rest$}", "");
        self.live = length;
    }

    pub fn clear(&mut self) {
        if self.live > 0 {
            self.live("");
            let _ = write!(std::io::stderr(), "\r");
        }
    }

    /// A live line with a bar, which gets the space that is left. `share` goes from 0 to 1.
    pub fn bar(&self, share: f64, text: &str) -> String {
        let percent = self.paint(Style::Strong, &format!("{:3.0} %", (100.0 * share).floor()));
        let length = WIDTH.saturating_sub(5 + 2 + 2 + visible_length(text)).min(16);
        let full = ((share * length as f64).round() as usize).min(length);
        let bar = self.paint(Style::Good, &"█".repeat(full));
        let rest = self.paint(Style::Weak, &"░".repeat(length - full));
        format!("{percent}  {bar}{rest}  {text}")
    }

    /// The first line of all.
    pub fn title(&mut self, program: &str, threads: usize) {
        let name = self.paint(Style::Strong, &format!("{program} {}", env!("CARGO_PKG_VERSION")));
        let vectors = av1_tracer::vector_instructions();
        let vectors = vectors.map(|name| format!(", {name}")).unwrap_or_default();
        self.line(&format!("{name}{}, {}{vectors}", commit(), count(threads, "thread")));
        if self.is_terminal {
            self.line("");
        }
    }
}

/// The number of characters without the codes for colors.
fn visible_length(text: &str) -> usize {
    let codes = text.split('\x1b').skip(1).map(|part| part.find('m').map_or(0, |end| end + 2));
    text.chars().count() - codes.sum::<usize>()
}

/// Old consoles of Windows show the codes for colors as text until a program asks for more.
#[cfg(windows)]
#[allow(unsafe_code)]
fn allow_colors() -> bool {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetConsoleMode(console: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(console: *mut c_void, mode: u32) -> i32;
    }
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 4;
    let console = std::io::stderr().as_raw_handle().cast();
    let mut mode = 0;
    // SAFETY: Both functions take any handle, and give 0 if it is not one of a console. The first
    // one writes a single number, which lives long enough.
    unsafe {
        GetConsoleMode(console, &mut mode) != 0
            && SetConsoleMode(console, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0
    }
}

#[cfg(not(windows))]
fn allow_colors() -> bool {
    std::env::var_os("TERM").is_none_or(|name| name != "dumb")
}

/// The commit that the program was built from, if it is known.
fn commit() -> String {
    match env!("AV1_TRACER_COMMIT") {
        "" => String::new(),
        commit => format!(" ({commit})"),
    }
}

/// Runs a program. Errors come last, because other programs show only the last lines.
pub fn run(
    program: &str,
    help: &str,
    main: impl FnOnce(&mut Screen) -> Result<(), String>,
) -> ExitCode {
    let is_option =
        |names: [&str; 2]| std::env::args().skip(1).any(|a| names.contains(&a.as_str()));
    let title = format!("{program} {}{}", env!("CARGO_PKG_VERSION"), commit());
    if is_option(["--help", "-h"]) {
        println!("{title}\n{help}");
        return ExitCode::SUCCESS;
    }
    if is_option(["--version", "-V"]) {
        println!("{title}");
        return ExitCode::SUCCESS;
    }
    let mut screen = Screen::new();
    match main(&mut screen) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let name = screen.paint(Style::Bad, "Error:");
            screen.line(&format!("{name} {error}"));
            ExitCode::FAILURE
        }
    }
}

/// Does some work, and shows how far it is ten times a second on another thread. The live line is
/// gone at the end.
pub fn watch<R>(
    screen: &mut Screen,
    mut show: impl FnMut(&mut Screen) + Send,
    work: impl FnOnce() -> R,
) -> R {
    std::thread::scope(|scope| {
        let (sender, receiver) = channel::<()>();
        scope.spawn(move || {
            while receiver.recv_timeout(Duration::from_millis(100))
                == Err(RecvTimeoutError::Timeout)
            {
                show(screen);
            }
            screen.clear();
        });
        // The other thread ends when this is gone, even after a panic.
        let _sender = sender;
        work()
    })
}

/// Explains why a file cannot be used.
pub fn file_error(what: &str, path: &str, error: &std::io::Error) -> String {
    match error.kind() {
        std::io::ErrorKind::NotFound if what == "open" => {
            format!("cannot open {path}, because there is no such file")
        }
        std::io::ErrorKind::NotFound => {
            format!("cannot {what} {path}, because its folder is missing")
        }
        _ => format!("cannot {what} {path}: {error}"),
    }
}

/// For example `1 frame` and `2 frames`.
pub fn count(number: usize, name: &str) -> String {
    format!("{number} {name}{}", if number == 1 { "" } else { "s" })
}

/// The name of a layout that people know.
pub fn layout_name(layout: av1_tracer::ChromaLayout) -> &'static str {
    use av1_tracer::ChromaLayout::*;
    match layout {
        Monochrome => "gray",
        Yuv420 => "4:2:0",
        Yuv422 => "4:2:2",
        Yuv444 => "4:4:4",
    }
}

/// A number of bytes, with units of 1000.
pub fn size(bytes: f64) -> String {
    match bytes {
        ..1e3 => format!("{bytes:.0} bytes"),
        ..1e6 => format!("{:.1} kB", bytes / 1e3),
        ..1e9 => format!("{:.2} MB", bytes / 1e6),
        _ => format!("{:.2} GB", bytes / 1e9),
    }
}

/// A time in minutes and seconds, and in hours if there are some.
pub fn clock(seconds: f64) -> String {
    let seconds = seconds as u64;
    let (hours, minutes, seconds) = (seconds / 3600, seconds / 60 % 60, seconds % 60);
    match hours {
        0 => format!("{minutes}:{seconds:02}"),
        _ => format!("{hours}:{minutes:02}:{seconds:02}"),
    }
}

/// How long something took.
pub fn duration(seconds: f64) -> String {
    match seconds {
        ..60.0 => format!("{seconds:.2} s"),
        _ => clock(seconds.round()),
    }
}
