//! photo WIDTH HEIGHT QUALITY SPEED FILE: makes a picture with the statistics of a photo, and writes
//! it as FILE.avif and FILE.ivf.
use av1_tracer::avif::{self, EncodeOptions, Image};
use std::time::Instant;

/// A random number from 0 to 1 for each point of a grid.
fn random(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ seed.wrapping_mul(0xC2B2_AE3D);
    h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
    h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
    (h ^ (h >> 15)) as f32 / u32::MAX as f32
}

/// Smooth noise: random values at every `step` pixels, and a mix of them in between.
fn add_noise(row: &mut [f32], y: u32, step: u32, seed: u32, strength: f32) {
    let smooth = |t: f32| t * t * (3.0 - 2.0 * t);
    let (top, v) = (y / step, smooth((y % step) as f32 / step as f32));
    let value = |x: u32| {
        let (a, b) = (random(x, top, seed), random(x, top + 1, seed));
        (a + (b - a) * v - 0.5) * strength
    };
    let (mut left, mut right) = (value(0), value(1));
    for (i, part) in row.chunks_mut(step as usize).enumerate() {
        for (x, sample) in part.iter_mut().enumerate() {
            *sample += left + (right - left) * smooth(x as f32 / step as f32);
        }
        (left, right) = (right, value(i as u32 + 2));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let number = |i: usize| args[i].parse::<u32>().unwrap();
    let (width, height) = (number(0), number(1));
    let mut samples = vec![0; (width * height * 3) as usize];
    let threads = 4;
    let rows = height.div_ceil(threads) as usize;
    std::thread::scope(|scope| {
        for (i, part) in samples.chunks_mut(rows * width as usize * 3).enumerate() {
            scope.spawn(move || {
                let w = width as usize;
                let [mut shape, mut fine, mut soft, mut red, mut blue] = [(); 5].map(|()| vec![0f32; w]);
                for (y, output) in part.chunks_mut(w * 3).enumerate() {
                    let y = (i * rows + y) as u32;
                    for row in [&mut shape, &mut fine, &mut soft, &mut red, &mut blue] {
                        row.fill(0.0);
                    }
                    // The outlines of things, their light, and their surface
                    for (octave, step) in [2048, 1024, 512, 256, 128, 64, 32].into_iter().enumerate() {
                        add_noise(&mut shape, y, step, 10 + octave as u32, 0.62f32.powi(octave as i32));
                    }
                    for (octave, step) in [1500, 700, 300, 110].into_iter().enumerate() {
                        add_noise(&mut soft, y, step, 30 + octave as u32, 150.0 * 0.5f32.powi(octave as i32));
                    }
                    for (octave, step) in [48, 24, 12, 6, 3].into_iter().enumerate() {
                        add_noise(&mut fine, y, step, 50 + octave as u32, 36.0 * 0.82f32.powi(octave as i32));
                    }
                    for (octave, step) in [900, 200, 40].into_iter().enumerate() {
                        add_noise(&mut red, y, step, 70 + octave as u32, 50.0 * 0.4f32.powi(octave as i32));
                        add_noise(&mut blue, y, step, 80 + octave as u32, 50.0 * 0.4f32.powi(octave as i32));
                    }
                    for (x, pixel) in output.chunks_mut(3).enumerate() {
                        let kind = ((shape[x] + 1.2) * 9.0).floor();
                        let id = kind as i32 as u32;
                        // Each thing has its own color, and more or less texture.
                        let light = 120.0 + (random(id, 1, 7) - 0.5) * 110.0 + soft[x];
                        let texture = random(id, 2, 7).powi(3) * 1.9 + 0.03;
                        let grain = (random(x as u32, y, 99) + random(x as u32, y, 98) - 1.0) * 4.0;
                        let luma = light + fine[x] * texture + grain;
                        let (r, b) = (red[x] + (random(id, 3, 7) - 0.5) * 50.0, blue[x] + (random(id, 4, 7) - 0.5) * 50.0);
                        pixel[0] = (luma + r).clamp(0.0, 255.0) as u8;
                        pixel[1] = (luma - 0.4 * r - 0.2 * b).clamp(0.0, 255.0) as u8;
                        pixel[2] = (luma + b).clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
    });
    let image = Image::srgb(width, height, 3, samples);
    let mut options = EncodeOptions::default();
    options.quality = number(2) as u8;
    options.speed = number(3) as u8;
    let start = Instant::now();
    let file = avif::encode(&image, &options).unwrap();
    let bits = file.len() as f64 * 8.0 / f64::from(width * height);
    println!("{} bytes, {bits:.2} bits per pixel, {:.1} s", file.len(), start.elapsed().as_secs_f64());
    std::fs::write(format!("{}.avif", args[4]), &file).unwrap();
    // The AV1 data comes last in the file.
    let start = file.windows(4).position(|name| name == b"mdat").unwrap() + 4;
    let data = [&[0x12, 0x00], &file[start..]].concat();
    let mut ivf = b"DKIF\0\0\x20\0AV01\x10\0\x10\0\x1e\0\0\0\x01\0\0\0\x01\0\0\0\0\0\0\0".to_vec();
    ivf.extend((data.len() as u32).to_le_bytes());
    ivf.extend([0; 8]);
    ivf.extend(data);
    std::fs::write(format!("{}.ivf", args[4]), ivf).unwrap();
}
