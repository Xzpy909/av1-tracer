//! Finds out how the camera has moved between two frames.
//!
//! If it zooms or turns, each part of a frame moves in a slightly different way. A few numbers for
//! the whole frame describe this, so that most blocks need no vectors of their own. They also fit
//! better inside of large blocks.

use super::headers::count_motion_bits;
use super::motion::Guesses;
use super::pyramid::{Pyramid, SmallPlane};
use super::quality::BIT_PRICE;
use crate::header::{GlobalMotion, MotionKind, WARP_PRECISION};
use crate::predict::warp::Warp;
use crate::simd::{dispatch, Simd};

/// Each block has so many luma samples on each side, like those that `Guesses` are for.
const SIZE: usize = 16;
/// The same in the copy with half of the size, in which they are compared.
const HALF: usize = SIZE / 2;

/// No more blocks than this are compared.
const MOST: usize = 300;

/// Another frame that the current one is compared with.
pub(super) struct OtherFrame<'a> {
    pub name: i8,
    /// How much earlier it is shown. Later frames have negative numbers.
    pub distance: i32,
    pub luma: &'a Pyramid,
    /// Roughly where the blocks of the current frame are in it.
    pub guesses: &'a Guesses,
}

/// Where things come from: a zoom, a turn and a shift. Positions are distances from the center of
/// the frame in luma samples.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Camera {
    zoom: f64,
    turn: f64,
    right: f64,
    down: f64,
}

/// A block with enough detail to see how it moves.
#[derive(Clone, Copy)]
struct Block {
    row: usize,
    column: usize,
    /// Its center.
    place: (f64, f64),
    /// The sums of the products of the slopes to the right and down.
    slopes: [f64; 3],
    /// How different it is from a flat one, like in `error`.
    contrast: f32,
    /// How far it seems to have moved to the right and down.
    offset: (f64, f64),
}

/// Finds a zoom and a turn for each of some other frames, if this makes the current one smaller.
/// `step` is the size of the steps between levels in samples with 8 bits, and `previous` has the
/// motion of the primary reference frame.
pub(super) fn find_camera_motion(
    current: &Pyramid,
    mut others: Vec<OtherFrame>,
    step: f32,
    previous: &[GlobalMotion; 8],
) -> [GlobalMotion; 8] {
    let mut found = [GlobalMotion::default(); 8];
    let [full, half, ..] = &current.planes;
    let center = ((full.width - 1) as f64 / 2.0, (full.height - 1) as f64 / 2.0);
    let (mut blocks, share) = find_blocks(half, center);
    if blocks.len() < 16 {
        return found;
    }
    // Each block uses only one or two of the other frames in the end.
    let share = share / others.len() as f32;

    // The closest frame is the easiest one.
    others.sort_by_key(|other| other.distance.abs());
    let mut last: Option<(Camera, i32)> = None;
    for other in others {
        for block in &mut blocks {
            let (down, right) = other.guesses[(block.row, block.column)];
            block.offset = (f64::from(right), f64::from(down));
        }
        let planes = [half, &other.luma.planes[1]];
        // The camera could go on in the same way.
        let expected = last
            .map(|(camera, distance)| camera.over(f64::from(other.distance) / f64::from(distance)));
        let starts = agree(&blocks).into_iter().chain(expected);
        let badness = |camera: &Camera| {
            blocks.iter().map(|block| error(planes, block, camera.offset(block.place))).sum::<f32>()
        };
        let best = starts.min_by(|a, b| badness(a).total_cmp(&badness(b)));
        // Most of the time, the camera does not turn or zoom.
        let best = best.filter(|camera| camera.zoom.abs().max(camera.turn.abs()) >= 0.001);
        let Some(camera) = best.and_then(|camera| improve(camera, &blocks, planes)) else {
            continue;
        };
        let (mut saved, mut squares) = (0.0, 0.0);
        for block in &blocks {
            let with = error(planes, block, camera.offset(block.place));
            // Otherwise, it moves on its own, or it is new.
            let most = 1.25 * error(planes, block, block.offset) + HALF as f32;
            if with <= most.min(block.contrast) {
                // It would often have the same vector as the rest of a larger square.
                let [x, y] = [(block.column, center.0), (block.row, center.1)]
                    .map(|(i, center)| ((i / 4 * 4 + 2) * SIZE) as f64 - 0.5 - center);
                let more = error(planes, block, camera.offset((x, y))) - with;
                saved += more;
                squares += more * more;
            }
        }
        // This has to be more than chance.
        if saved <= 2.0 * squares.sqrt() {
            continue;
        }
        last = Some((camera, other.distance));
        let Some(motion) = camera.to_motion(center) else { continue };
        let bits = count_motion_bits(&motion, &previous[other.name as usize]);
        if saved * share * SAVED / step > bits as f32 * BIT_PRICE {
            found[other.name as usize] = motion;
        }
    }
    found
}

/// How much smaller the cost of a block gets, for each unit by which `error` divided by the size of
/// the steps would be larger without the motion of the camera.
const SAVED: f32 = 4.2;

impl Camera {
    /// How far a place in the other frame is to the right and down.
    fn offset(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let Camera { zoom, turn, right, down } = self;
        (zoom * x + turn * y + right, zoom * y - turn * x + down)
    }

    /// The motion in a longer or shorter time, if the camera goes on in the same way.
    fn over(&self, ratio: f64) -> Camera {
        let scale = (1.0 + self.zoom).hypot(self.turn).powf(ratio);
        let (sin, cos) = (self.turn.atan2(1.0 + self.zoom) * ratio).sin_cos();
        let (zoom, turn) = (scale * cos - 1.0, scale * sin);
        // The shifts add up, but each of them is zoomed and turned by the others.
        let square = self.zoom.powi(2) + self.turn.powi(2);
        let (along, across) = if square > 1e-12 {
            let along = zoom * self.zoom + turn * self.turn;
            (along / square, (turn * self.zoom - zoom * self.turn) / square)
        } else {
            (ratio, 0.0)
        };
        let (right, down) = (self.right, self.down);
        let (right, down) = (along * right + across * down, along * down - across * right);
        Camera { zoom, turn, right, down }
    }

    /// The numbers for the header of a frame, if it can have them.
    fn to_motion(self, center: (f64, f64)) -> Option<GlobalMotion> {
        let one = f64::from(1 << WARP_PRECISION);
        let round = |value: f64, step: i32| {
            let steps = (value * one / f64::from(step)).round();
            (steps.abs() <= 4096.0).then_some(steps as i32 * step)
        };
        let (zoom, turn) = (round(self.zoom, 2)?, round(self.turn, 2)?);
        // The shift is for the center of the frame, but the numbers are for its corner.
        let exact = Camera { zoom: f64::from(zoom) / one, turn: f64::from(turn) / one, ..self };
        let (right, down) = exact.offset((-center.0, -center.1));
        let scale = zoom + (1 << WARP_PRECISION);
        let params = [round(right, 1024)?, round(down, 1024)?, scale, turn, -turn, scale];
        Warp::new(params)?;
        Some(GlobalMotion { kind: MotionKind::RotationZoom, params })
    }
}

/// Finds blocks with enough detail in both directions, all over the frame. Their offsets are not
/// known yet. In large frames, they are only a part of all such blocks. The number says how many
/// there are for each of them.
fn find_blocks(half: &SmallPlane, center: (f64, f64)) -> (Vec<Block>, f32) {
    let (rows, columns) = (half.height / HALF, half.width / HALF);
    // This is odd, so that the places in the squares of 64x64 samples take turns.
    let step = (rows * columns / 1000) | 1;
    let mut blocks = Vec::new();
    for row in 0..rows {
        for column in (2 * row % step..columns).step_by(step) {
            let position = ((row * HALF) as isize - 1, (column * HALF) as isize - 1);
            let [a, b, c, contrast] = add_up((half.tail(position.0, position.1), half.stride));
            let slopes = [a, b, c].map(|sum| f64::from(sum) / 4.0);
            let contrast = (contrast as f32).sqrt() / HALF as f32;
            if slopes[0].min(slopes[2]) < 0.3 * (HALF * HALF) as f64 {
                continue;
            }
            let [x, y] = [(column, center.0), (row, center.1)]
                .map(|(i, center)| (i * SIZE) as f64 + (SIZE - 1) as f64 / 2.0 - center);
            blocks.push(Block { row, column, place: (x, y), slopes, contrast, offset: (0.0, 0.0) });
        }
    }
    let distance = blocks.len().div_ceil(MOST).max(1);
    (blocks.into_iter().step_by(distance).collect(), (step * distance) as f32)
}

/// Finds the motion that most of the blocks agree on.
fn agree(blocks: &[Block]) -> Option<Camera> {
    const ROUNDS: usize = 32;
    /// The largest distance between where a block is and where it should be.
    const TOLERANCE: f64 = 4.0;
    let fits = |camera: &Camera, block: &Block| {
        let (right, down) = camera.offset(block.place);
        (right - block.offset.0).powi(2) + (down - block.offset.1).powi(2) < TOLERANCE.powi(2)
    };
    let mut random = 1u32;
    let mut below = |limit: usize| {
        random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (random >> 8) as usize % limit
    };
    let mut best = (0, Camera::default());
    for _ in 0..ROUNDS {
        let pair = [blocks[below(blocks.len())], blocks[below(blocks.len())]];
        let Some(camera) = fit(&pair) else { continue };
        let count = blocks.iter().filter(|block| fits(&camera, block)).count();
        if count > best.0 {
            best = (count, camera);
        }
    }
    let mut camera = best.1;
    for _ in 0..3 {
        let fitting = blocks.iter().filter(|block| fits(&camera, block));
        camera = fit(&fitting.copied().collect::<Vec<_>>())?;
    }
    Some(camera)
}

/// The motion with the smallest squared distances.
fn fit(blocks: &[Block]) -> Option<Camera> {
    let count = blocks.len() as f64;
    let mean = |value: fn(&Block) -> f64| blocks.iter().map(value).sum::<f64>() / count;
    let (x, y) = (mean(|block| block.place.0), mean(|block| block.place.1));
    let (right, down) = (mean(|block| block.offset.0), mean(|block| block.offset.1));
    let (mut spread, mut zoom, mut turn) = (0.0, 0.0, 0.0);
    for block in blocks {
        let (x, y) = (block.place.0 - x, block.place.1 - y);
        let (right, down) = (block.offset.0 - right, block.offset.1 - down);
        spread += x * x + y * y;
        zoom += x * right + y * down;
        turn += y * right - x * down;
    }
    // Blocks that are close together say nothing about the rest of the frame.
    if spread < 1000.0 {
        return None;
    }
    let (zoom, turn) = (zoom / spread, turn / spread);
    Some(Camera {
        zoom,
        turn,
        right: right - zoom * x - turn * y,
        down: down - zoom * y + turn * x,
    })
}

/// Finds the exact motion from the differences between the samples of two copies.
fn improve(mut camera: Camera, blocks: &[Block], planes: [&SmallPlane; 2]) -> Option<Camera> {
    for _ in 0..3 {
        // Four equations for the four numbers
        let mut left = [[0.0; 4]; 4];
        let mut right = [0.0; 4];
        for block in blocks {
            let Some([across, down, error]) = compare_at(planes, block, camera.offset(block.place))
            else {
                continue;
            };
            // Things that move on their own should not count.
            let weight = 1.0 / (1.0 + error / (HALF * HALF) as f64);
            // Offsets are in samples of the small copies here.
            let (x, y) = (block.place.0 / 2.0, block.place.1 / 2.0);
            let rows = [[x, y, 0.5, 0.0], [y, -x, 0.0, 0.5]];
            let [a, b, c] = block.slopes;
            for i in 0..4 {
                let products = [a * rows[0][i] + b * rows[1][i], b * rows[0][i] + c * rows[1][i]];
                for j in 0..4 {
                    left[i][j] += weight * (products[0] * rows[0][j] + products[1] * rows[1][j]);
                }
                right[i] += weight * (across * rows[0][i] + down * rows[1][i]);
            }
        }
        let [zoom, turn, more_right, more_down] = solve(left, right)?;
        camera.zoom += zoom;
        camera.turn += turn;
        camera.right += more_right;
        camera.down += more_down;
    }
    Some(camera)
}

/// Solves four equations.
fn solve(mut left: [[f64; 4]; 4], mut right: [f64; 4]) -> Option<[f64; 4]> {
    for i in 0..4 {
        let pivot = left[i][i];
        if pivot <= 1e-9 {
            return None;
        }
        for j in i + 1..4 {
            let factor = left[j][i] / pivot;
            for k in i..4 {
                left[j][k] -= factor * left[i][k];
            }
            right[j] -= factor * right[i];
        }
    }
    for i in (0..4).rev() {
        for j in i + 1..4 {
            right[i] -= left[i][j] * right[j];
        }
        right[i] /= left[i][i];
    }
    Some(right)
}

/// How different a block is from a place in the other frame: the length of the vector with all
/// differences.
fn error(planes: [&SmallPlane; 2], block: &Block, offset: (f64, f64)) -> f32 {
    /// What is out of the frame is as wrong as if each sample were off by this.
    const OUTSIDE: f32 = 20.0;
    let error = compare_at(planes, block, offset).map(|[.., error]| error.sqrt() as f32);
    error.unwrap_or(OUTSIDE * HALF as f32)
}

/// Compares a block with a place in the other frame, if this is not too far outside. Returns the
/// sums of the differences times the slopes to the right and down, and of their squares.
fn compare_at(
    [current, other]: [&SmallPlane; 2],
    block: &Block,
    (right, down): (f64, f64),
) -> Option<[f64; 3]> {
    let (row, column) = ((block.row * HALF) as isize, (block.column * HALF) as isize);
    // In 1/256 samples of the copies
    let [right, down] = [right, down].map(|offset| (offset * 128.0).round() as isize);
    let place = (row + (down >> 8), column + (right >> 8));
    if !other.has_block(place, (HALF, HALF), 1) {
        return None;
    }
    let block = (current.tail(row - 1, column - 1), current.stride);
    let other = (other.tail(place.0, place.1), other.stride);
    let [across, down, error] = compare(block, other, ((right & 255) as i32, (down & 255) as i32));
    Some([f64::from(across) / 32.0, f64::from(down) / 32.0, f64::from(error) / 256.0])
}

/// Samples, and the distance between their rows.
type Samples<'a> = (&'a [u8], usize);

dispatch! {
    /// The sums of the products of the slopes to the right and down in a block, times 4, and of the
    /// squared differences from its average, times the number of samples. The samples start above
    /// and to the left of it.
    fn add_up(samples: Samples) -> [i32; 4] = add_up_with;

    /// Compares a block with another one that starts at a fraction of a sample, in units of 1/256.
    /// The sums are 32, 32 and 256 times too large.
    fn compare(block: Samples, other: Samples, fraction: (i32, i32)) -> [i32; 3] = compare_with;
}

/// The compiler turns this into vector instructions.
#[inline(always)]
fn add_up_with(_: impl Simd, (samples, stride): Samples) -> [i32; 4] {
    let mut sums = [0; 3];
    let (mut sum, mut squares) = (0, 0);
    for y in 0..HALF {
        let rows = three_rows(&samples[y * stride..], stride);
        for x in 0..HALF {
            let right = i32::from(rows[1][x + 2]) - i32::from(rows[1][x]);
            let down = i32::from(rows[2][x + 1]) - i32::from(rows[0][x + 1]);
            sums[0] += right * right;
            sums[1] += right * down;
            sums[2] += down * down;
            let value = i32::from(rows[1][x + 1]);
            sum += value;
            squares += value * value;
        }
    }
    [sums[0], sums[1], sums[2], squares * (HALF * HALF) as i32 - sum * sum]
}

/// The same here
#[inline(always)]
fn compare_with(
    _: impl Simd,
    (samples, stride): Samples,
    (other, other_stride): Samples,
    fraction: (i32, i32),
) -> [i32; 3] {
    let mut sums = [0; 3];
    let mut above = between(other, fraction.0);
    for y in 0..HALF {
        let below = between(&other[(y + 1) * other_stride..], fraction.0);
        let rows = three_rows(&samples[y * stride..], stride);
        for x in 0..HALF {
            // In units of 1/16
            let value = (above[x] * 256 + (below[x] - above[x]) * fraction.1 + 2048) >> 12;
            let difference = i32::from(rows[1][x + 1]) * 16 - value;
            sums[0] += (i32::from(rows[1][x + 2]) - i32::from(rows[1][x])) * difference;
            sums[1] += (i32::from(rows[2][x + 1]) - i32::from(rows[0][x + 1])) * difference;
            sums[2] += difference * difference;
        }
        above = below;
    }
    sums
}

/// Samples between two columns, times 256
#[inline(always)]
fn between(samples: &[u8], fraction: i32) -> [i32; HALF] {
    let samples: &[u8; HALF + 1] = samples.first_chunk().expect("the plane has a border");
    let mut values = [0; HALF];
    for x in 0..HALF {
        let [left, right] = [i32::from(samples[x]), i32::from(samples[x + 1])];
        values[x] = left * 256 + (right - left) * fraction;
    }
    values
}

#[inline(always)]
fn three_rows(samples: &[u8], stride: usize) -> [&[u8; HALF + 2]; 3] {
    let row = |samples| <[u8]>::first_chunk(samples).expect("the plane has a border");
    [row(samples), row(&samples[stride..]), row(&samples[2 * stride..])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::motion::guess_motion;
    use crate::encode::tests::{part, waves, Random};
    use crate::encode::Original;
    use crate::grid::Grid;

    const SIDE: usize = 256;

    /// Some motion, with a zoom and a turn in 1/1000
    fn camera(zoom: i32, turn: i32, right: f64, down: f64) -> Camera {
        let [zoom, turn] = [zoom, turn].map(|value| f64::from(value) / 1000.0);
        Camera { zoom, turn, right, down }
    }

    /// Draws a square picture. `value` gives the samples for distances from the center.
    fn draw(mut value: impl FnMut((f64, f64)) -> f64) -> Original {
        let mut picture = Grid::new(0..SIDE, 0..SIDE, 0);
        for (i, sample) in picture.data_mut().iter_mut().enumerate() {
            let [x, y] = [i % SIDE, i / SIDE].map(|i| i as f64 - (SIDE - 1) as f64 / 2.0);
            *sample = (value((x, y)) * 255.0).round() as u16;
        }
        part(&picture, 0, 0, SIDE)
    }

    /// Finds the motion from one frame to another that is shown `distance` frames earlier.
    fn find(current: &Original, others: &[(&Original, i32)]) -> [GlobalMotion; 8] {
        let guesses: Vec<Guesses> =
            others.iter().map(|(other, _)| guess_motion(&current.luma, &other.luma)).collect();
        let others = others.iter().zip(&guesses).zip(1..).map(|((other, guesses), name)| {
            OtherFrame { name, distance: other.1, luma: &other.0.luma, guesses }
        });
        find_camera_motion(&current.luma, others.collect(), 10.0, &Default::default())
    }

    #[test]
    fn motion_goes_on() {
        let start = (70.0, -40.0);
        let go = |camera: Camera, (x, y): (f64, f64)| {
            let (right, down) = camera.offset((x, y));
            (x + right, y + down)
        };
        let is_close = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0).hypot(a.1 - b.1) < 1e-6;
        for camera in [
            camera(0, 0, 3.0, -7.5),
            camera(20, 0, 1.0, 2.0),
            camera(-13, 45, -6.0, 0.5),
            camera(0, -30, 0.0, 0.0),
        ] {
            let end = go(camera, start);
            assert!(is_close(go(camera.over(1.0), start), end));
            assert!(is_close(go(camera.over(2.0), start), go(camera, end)));
            assert!(is_close(go(camera.over(-1.0), end), start));
            assert!(is_close(go(camera.over(0.5), go(camera.over(0.5), start)), end));
        }
    }

    #[test]
    fn finds_zooms_and_turns() {
        let current = draw(|(x, y)| waves(x, y, 0));
        for camera in [
            camera(20, 0, 3.0, -2.0),
            camera(-10, 15, -8.0, 5.0),
            camera(0, -30, 0.5, 0.25),
            camera(5, 5, 9.0, -4.0),
        ] {
            // What is here now was there.
            let see = |camera: Camera| {
                let back = camera.over(-1.0);
                draw(|(x, y)| {
                    let (right, down) = back.offset((x, y));
                    waves(x + right, y + down, 0)
                })
            };
            let earlier = [1.0, 3.0].map(|time| camera.over(time));
            let frames = earlier.map(see);
            let found = find(&current, &[(&frames[1], 3), (&frames[0], 1)]);
            for (expected, found) in [(earlier[1], found[1]), (earlier[0], found[2])] {
                let center = (SIDE - 1) as f64 / 2.0;
                let expected = expected.to_motion((center, center)).unwrap();
                assert_eq!(found.kind, MotionKind::RotationZoom, "{camera:?}");
                for (i, (a, b)) in expected.params.into_iter().zip(found.params).enumerate() {
                    // A tenth of a sample, for shifts and at the edge of the frame
                    let limit = if i < 2 { 6554 } else { 6554 / 128 };
                    assert!((a - b).abs() < limit, "{camera:?}: {expected:?}, {found:?}");
                }
            }
        }
    }

    /// Most of the time, only things in front of the camera move.
    #[test]
    fn other_frames_have_no_camera_motion() {
        let current = draw(|(x, y)| waves(x, y, 0));
        let mut random = Random::new(1);
        let others = [
            draw(|(x, y)| waves(x, y, 0)),
            draw(|(x, y)| waves(x + 9.0, y - 5.0, 0)),
            draw(|(x, y)| waves(x, y, 0) * 0.7),
            draw(|_| random.below(256) as f64 / 255.0),
            draw(|_| 0.5),
        ];
        for (i, other) in others.iter().enumerate() {
            assert_eq!(find(&current, &[(other, 1)]), [GlobalMotion::default(); 8], "{i}");
            assert_eq!(find(other, &[(&current, -1)]), [GlobalMotion::default(); 8], "{i}");
        }
    }
}
