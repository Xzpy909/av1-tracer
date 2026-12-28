//! Shows information about an AV1 file, without decoding it.
//!
//! Usage: `av1info INPUT`. The input is an `.ivf` or `.obu` file.

#[path = "shared/version.rs"]
mod version;

use av1_tracer::{read_info, StreamReader};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    if version::is_asked("av1info") {
        return Ok(());
    }
    let input = std::env::args().nth(1).ok_or("usage: av1info INPUT")?;
    let data = std::fs::read(input)?;
    let mut packets = StreamReader::new(&data)?;
    let frame_rate = packets.frame_rate();
    let first = packets.next().ok_or("the file has no packets")??;
    let info = read_info(&first)?;

    println!("size:        {}x{}", info.max_width, info.max_height);
    println!("samples:     {:?}, {} bits", info.layout, info.bit_depth);
    println!("color:       {:?}", info.color);
    println!("profile:     {}, level {}", info.profile, info.level);
    println!("film grain:  {}", if info.film_grain { "possible" } else { "no" });
    println!("packets:     {}", 1 + packets.count());
    if let Some((numerator, denominator)) = frame_rate {
        println!("frame rate:  {:.3}", f64::from(numerator) / f64::from(denominator));
    }
    Ok(())
}
