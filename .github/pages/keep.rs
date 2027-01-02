//! keep ROUNDS THREADS FILE...: times decoding AVIF files by turns: each alone, with one decoder, and with one decoder that gets the images back. Shows the lowest and the median time in ms (with freeing), and the memory at the end.
use av1_tracer::avif::{self, ImageDecoder, Options};
use std::time::Instant;
fn memory() -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = text.lines().find(|l| l.starts_with("VmRSS")).unwrap_or("0 0");
    line.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap_or(0) / 1000
}
/// The time that all threads have spent so far in ms, in the system and in total.
#[cfg(windows)]
#[allow(unsafe_code)]
fn processor() -> [f64; 2] {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(process: isize, start: &mut u64, end: &mut u64, system: &mut u64, user: &mut u64) -> i32;
    }
    let (mut start, mut end, mut system, mut user) = (0, 0, 0, 0);
    // SAFETY: The numbers are as large as the structs that the function fills.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut start, &mut end, &mut system, &mut user) };
    [system as f64 / 1e4, (system + user) as f64 / 1e4]
}
#[cfg(not(windows))]
fn processor() -> [f64; 2] {
    let text = std::fs::read_to_string("/proc/self/stat").unwrap();
    let fields: Vec<_> = text.rsplit(')').next().unwrap().split_whitespace().collect();
    let [user, system] = [11, 12].map(|i| fields[i].parse::<f64>().unwrap() * 10.0);
    [system, system + user]
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (rounds, threads): (usize, usize) = (args[0].parse().unwrap(), args[1].parse().unwrap());
    let files: Vec<_> = args[2..].iter().map(|file| std::fs::read(file).unwrap()).collect();
    let mut options = Options::default();
    options.threads = threads;
    let mut times = [(); 3].map(|()| vec![vec![]; files.len()]);
    let mut spent = [(); 3].map(|()| vec![[0.0; 2]; files.len()]);
    let (mut keeps, mut reuses) = (ImageDecoder::new(options.clone()), ImageDecoder::new(options.clone()));
    for _ in 0..rounds {
        for way in 0..3 {
            for (i, file) in files.iter().enumerate() {
                let before = processor();
                let start = Instant::now();
                match way {
                    0 => drop(std::hint::black_box(avif::decode_with(file, &options).unwrap())),
                    1 => drop(std::hint::black_box(keeps.decode(file).unwrap())),
                    _ => {
                        let image = std::hint::black_box(reuses.decode(file).unwrap());
                        reuses.reuse(image);
                    }
                }
                times[way][i].push(start.elapsed().as_secs_f64() * 1000.0);
                let after = processor();
                spent[way][i][0] += after[0] - before[0];
                spent[way][i][1] += after[1] - before[1];
            }
        }
    }
    for (i, file) in args[2..].iter().enumerate() {
        print!("{:20} {threads} threads:", file.rsplit('/').next().unwrap());
        for (way, name) in ["alone", "kept", "reused"].iter().enumerate() {
            let times = &mut times[way][i];
            times.sort_by(f64::total_cmp);
            let [system, all] = spent[way][i].map(|time| time / rounds as f64);
            print!("  {name} {:7.2} {:7.2} (all {all:6.1}, system {system:5.1})", times[0], times[times.len() / 2]);
        }
        println!();
    }
    let before = memory();
    drop(keeps);
    let between = memory();
    drop(reuses);
    std::thread::sleep(std::time::Duration::from_millis(20));
    println!("memory at the end: {before} MB, without the first decoder {between}, without both {}", memory());
}
