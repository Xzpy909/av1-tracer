//! pages ROUNDS THREADS FILE...: times decoding AVIF files. Shows the lowest and the median time in ms.
use av1_tracer::avif::{self, Options};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (rounds, threads): (usize, usize) = (args[0].parse().unwrap(), args[1].parse().unwrap());
    for file in &args[2..] {
        let data = std::fs::read(file).unwrap();
        let mut options = Options::default();
        options.threads = threads;
        let mut times: Vec<f64> = (0..rounds)
            .map(|_| {
                let start = Instant::now();
                std::hint::black_box(&avif::decode_with(&data, &options).unwrap());
                start.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("{file} {threads} threads {:7.2} {:7.2}", times[0], times[rounds / 2]);
    }
}
