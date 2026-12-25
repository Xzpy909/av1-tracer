//! Prediction from the samples above and to the left of a block.

use crate::block::{mode, TxSize};
use crate::grid::Grid;

/// Position 0 of an edge in its array. The positions before are the corner and copies of it.
const ORIGIN: usize = 16;

/// The samples above a block, or the ones to the left. Position -1 is the corner between them.
type Edge = [u16; ORIGIN + 128 + 16];

/// The samples around a block, and what is known about it.
#[derive(Clone)]
pub(crate) struct IntraPredictor {
    pub above: Edge,
    pub left: Edge,
    pub width_log2: usize,
    pub height_log2: usize,
    /// Whether there are samples above and to the left. If not, the edges have replacements.
    pub have_above: bool,
    pub have_left: bool,
    pub bit_depth: u8,
}

/// How to predict an area from the samples around it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IntraMode {
    pub mode: u8,
    /// Changes the angle of directional modes, in steps of 3 degrees.
    pub angle_delta: i8,
    /// Replaces the mode by one that predicts samples from others in the same area.
    pub filter: Option<usize>,
}

/// How to smooth the edges for directional modes.
#[derive(Clone, Copy)]
pub(crate) struct EdgeFilter {
    /// Whether a block above or to the left uses a smooth mode.
    pub is_smooth: bool,
    /// The size of the part of the block that is inside the frame.
    pub visible_width: usize,
    pub visible_height: usize,
}

impl EdgeFilter {
    /// For an area at a position in a plane, both in samples. `end` is where the plane ends.
    pub fn new(is_smooth: bool, (y, x): (usize, usize), size: TxSize, end: (usize, usize)) -> Self {
        EdgeFilter {
            is_smooth,
            visible_width: size.width().min(end.1 - x),
            visible_height: size.height().min(end.0 - y),
        }
    }
}

/// Weights for the smooth modes. The ones for `n` samples start at index `n - 4`.
const SMOOTH_WEIGHTS: [u8; 124] = [
    255, 149, 85, 64, 255, 197, 146, 105, 73, 50, 37, 32, 255, 225, 196, 170, 145, 123, 102, 84,
    68, 54, 43, 33, 26, 20, 17, 16, 255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111,
    101, 92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8, 255, 248, 240,
    233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127, 121, 116,
    111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38, 35, 32, 29, 27,
    25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

/// How far to move along the edge for each step away from it, in units of 1/64 sample. The index
/// is the angle to the edge divided by 3.
const DIRECTION_STEPS: [u16; 30] = [
    0, 1023, 547, 372, 273, 215, 178, 151, 132, 116, 102, 0, 90, 80, 71, 64, 57, 51, 45, 40, 35,
    31, 27, 23, 19, 15, 0, 11, 7, 3,
];

/// Weights of seven samples around 4x2 others: the corner, four above and two to the left.
const FILTER_TAPS: [[[i8; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

fn smooth_weights(log2: usize) -> &'static [u8] {
    let count = 1 << log2;
    &SMOOTH_WEIGHTS[count - 4..][..count]
}

impl IntraPredictor {
    /// Prepares a prediction. The edges have to be filled in with `set_above` and `set_left`.
    pub fn new(width_log2: usize, height_log2: usize, bit_depth: u8) -> Self {
        IntraPredictor {
            above: [0; ORIGIN + 128 + 16],
            left: [0; ORIGIN + 128 + 16],
            width_log2,
            height_log2,
            have_above: false,
            have_left: false,
            bit_depth,
        }
    }

    fn width(&self) -> usize {
        1 << self.width_log2
    }

    fn height(&self) -> usize {
        1 << self.height_log2
    }

    /// The part of an edge that belongs to the block and to the one behind it.
    pub fn above_mut(&mut self) -> &mut [u16] {
        let length = self.width() + self.height();
        &mut self.above[ORIGIN..ORIGIN + length]
    }

    pub fn left_mut(&mut self) -> &mut [u16] {
        let length = self.width() + self.height();
        &mut self.left[ORIGIN..ORIGIN + length]
    }

    /// Fills in the edges for a block at a position in a plane. `above` and `left` are how many
    /// samples there are on each side, counted from the corner of the block. There can be none, or
    /// more than needed.
    pub fn load_edges(
        &mut self,
        samples: &Grid<u16>,
        (y, x): (usize, usize),
        above: usize,
        left: usize,
    ) {
        self.have_above = above > 0;
        self.have_left = left > 0;
        let base = 1 << (self.bit_depth - 1);
        let edge = self.above_mut();
        if above > 0 {
            let above = above.min(edge.len());
            let row = samples.row(y - 1, x..x + above);
            edge[..above].copy_from_slice(row);
            edge[above..].fill(row[above - 1]);
        } else {
            edge.fill(if left > 0 { samples[(y, x - 1)] } else { base - 1 });
        }
        let edge = self.left_mut();
        if left > 0 {
            let left = left.min(edge.len());
            for (i, value) in edge[..left].iter_mut().enumerate() {
                *value = samples[(y + i, x - 1)];
            }
            let last = edge[left - 1];
            edge[left..].fill(last);
        } else {
            edge.fill(if above > 0 { samples[(y - 1, x)] } else { base + 1 });
        }
        self.set_corner(match (above > 0, left > 0) {
            (true, true) => samples[(y - 1, x - 1)],
            (true, false) => samples[(y - 1, x)],
            (false, true) => samples[(y, x - 1)],
            (false, false) => base,
        });
    }

    pub fn set_corner(&mut self, value: u16) {
        self.above[ORIGIN - 1] = value;
        self.left[ORIGIN - 1] = value;
    }

    /// Predicts with any mode. Only directional ones need to know how to smooth the edges, if the
    /// video does that at all. For color that is predicted from luma, this gives the average.
    pub fn run(
        &mut self,
        IntraMode { mode, angle_delta, filter }: IntraMode,
        edge_filter: impl FnOnce() -> Option<EdgeFilter>,
        output: &mut [u16],
        stride: usize,
    ) {
        if mode::is_directional(mode) {
            const ANGLES: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
            let angle = ANGLES[usize::from(mode - mode::V)] + 3 * i32::from(angle_delta);
            self.predict_directional(angle as usize, edge_filter(), output, stride);
        } else {
            self.predict(IntraMode { mode, angle_delta, filter }, output, stride);
        }
    }

    /// Predicts with a mode that has no direction. This does not change the edges.
    pub fn predict(&self, mode: IntraMode, output: &mut [u16], stride: usize) {
        match mode.filter {
            Some(filter) => self.predict_filtered(filter, output, stride),
            None => self.predict_plain(mode.mode, output, stride),
        }
    }

    fn predict_plain(&self, mode: u8, output: &mut [u16], stride: usize) {
        let (width, height) = (self.width(), self.height());
        let above = &self.above[ORIGIN..][..width];
        let left = &self.left[ORIGIN..][..height];
        let rows = output.chunks_mut(stride).take(height).map(|row| &mut row[..width]);
        match mode {
            mode::SMOOTH => {
                let weights_x = smooth_weights(self.width_log2);
                let weights_y = smooth_weights(self.height_log2);
                let (last_x, last_y) = (u32::from(above[width - 1]), u32::from(left[height - 1]));
                for ((row, &left), &weight_y) in rows.zip(left).zip(weights_y) {
                    let (left, weight_y) = (u32::from(left), u32::from(weight_y));
                    for ((sample, &above), &weight_x) in row.iter_mut().zip(above).zip(weights_x) {
                        let weight_x = u32::from(weight_x);
                        let sum = weight_y * u32::from(above)
                            + (256 - weight_y) * last_y
                            + weight_x * left
                            + (256 - weight_x) * last_x;
                        *sample = ((sum + 256) >> 9) as u16;
                    }
                }
            }
            mode::SMOOTH_V => {
                let last = u32::from(left[height - 1]);
                for (row, &weight) in rows.zip(smooth_weights(self.height_log2)) {
                    let weight = u32::from(weight);
                    for (sample, &above) in row.iter_mut().zip(above) {
                        let sum = weight * u32::from(above) + (256 - weight) * last;
                        *sample = ((sum + 128) >> 8) as u16;
                    }
                }
            }
            mode::SMOOTH_H => {
                let last = u32::from(above[width - 1]);
                for (row, &left) in rows.zip(left) {
                    let left = u32::from(left);
                    for (sample, &weight) in row.iter_mut().zip(smooth_weights(self.width_log2)) {
                        let weight = u32::from(weight);
                        let sum = weight * left + (256 - weight) * last;
                        *sample = ((sum + 128) >> 8) as u16;
                    }
                }
            }
            mode::PAETH => {
                let corner = i32::from(self.above[ORIGIN - 1]);
                for (row, &left) in rows.zip(left) {
                    let left = i32::from(left);
                    for (sample, &above) in row.iter_mut().zip(above) {
                        // Whichever is closest to left + above - corner
                        let above = i32::from(above);
                        let to_left = (above - corner).abs();
                        let to_above = (left - corner).abs();
                        let to_corner = (above + left - 2 * corner).abs();
                        *sample = if to_left <= to_above && to_left <= to_corner {
                            left
                        } else if to_above <= to_corner {
                            above
                        } else {
                            corner
                        } as u16;
                    }
                }
            }
            _ => {
                let average = self.average();
                rows.for_each(|row| row.fill(average));
            }
        }
    }

    /// The average of the samples around the block.
    fn average(&self) -> u16 {
        let mut sum = 0;
        let mut count = 0;
        if self.have_above {
            sum += self.above[ORIGIN..][..self.width()].iter().map(|&v| u32::from(v)).sum::<u32>();
            count += self.width() as u32;
        }
        if self.have_left {
            sum += self.left[ORIGIN..][..self.height()].iter().map(|&v| u32::from(v)).sum::<u32>();
            count += self.height() as u32;
        }
        if count == 0 {
            return 1 << (self.bit_depth - 1);
        }
        ((sum + count / 2) / count) as u16
    }

    /// Predicts groups of 4x2 samples, each from the ones around it.
    fn predict_filtered(&self, filter: usize, output: &mut [u16], stride: usize) {
        let max = (1 << self.bit_depth) - 1;
        for y in (0..self.height()).step_by(2) {
            for x in (0..self.width()).step_by(4) {
                let mut around = [0; 7];
                for (i, value) in around[..5].iter_mut().enumerate() {
                    *value = i32::from(match (x + i, y) {
                        (column, 0) => self.above[ORIGIN + column - 1],
                        (0, _) => self.left[ORIGIN + y - 1],
                        (column, _) => output[(y - 1) * stride + column - 1],
                    });
                }
                for (i, value) in around[5..].iter_mut().enumerate() {
                    *value = i32::from(match x {
                        0 => self.left[ORIGIN + y + i],
                        _ => output[(y + i) * stride + x - 1],
                    });
                }
                for (i, taps) in FILTER_TAPS[filter].iter().enumerate() {
                    let sum: i32 = taps.iter().zip(around).map(|(&t, v)| i32::from(t) * v).sum();
                    // Rounded away from zero, but negative results become zero anyway.
                    let value = ((sum + 8) >> 4).clamp(0, max);
                    output[(y + i / 4) * stride + x + i % 4] = value as u16;
                }
            }
        }
    }

    /// Predicts along a direction. The angle is 90 for straight down, and 180 for to the right.
    fn predict_directional(
        &mut self,
        angle: usize,
        filter: Option<EdgeFilter>,
        output: &mut [u16],
        stride: usize,
    ) {
        let (width, height) = (self.width(), self.height());
        if angle == 90 {
            for row in output.chunks_mut(stride).take(height) {
                row[..width].copy_from_slice(&self.above[ORIGIN..][..width]);
            }
            return;
        }
        if angle == 180 {
            for (row, &left) in output.chunks_mut(stride).zip(&self.left[ORIGIN..][..height]) {
                row[..width].fill(left);
            }
            return;
        }
        let (scale_above, scale_left) = match filter {
            Some(filter) => self.filter_edges(angle, &filter),
            None => (0, 0),
        };
        if angle < 90 {
            self.predict_from_above(angle, scale_above, output, stride);
        } else if angle < 180 {
            self.predict_from_both(angle, scale_above, scale_left, output, stride);
        } else {
            self.predict_from_left(angle, scale_left, output, stride);
        }
    }

    fn predict_from_above(&self, angle: usize, scale: usize, output: &mut [u16], stride: usize) {
        let (width, height) = (self.width(), self.height());
        let step = usize::from(DIRECTION_STEPS[angle / 3]);
        let last = (width + height - 1) << scale;
        for (y, row) in output.chunks_mut(stride).take(height).enumerate() {
            let position = (y + 1) * step;
            let start = position >> (6 - scale);
            // Behind the end of the edge, its last sample continues.
            let inside = (last.saturating_sub(start)).div_ceil(1 << scale).min(width);
            follow(&self.above, position as i32, scale, &mut row[..inside]);
            row[inside..width].fill(self.above[ORIGIN + last]);
        }
    }

    fn predict_from_left(&self, angle: usize, scale: usize, output: &mut [u16], stride: usize) {
        let step = i32::from(DIRECTION_STEPS[(270 - angle) / 3]);
        self.follow_left(step, scale, |_| 0, output, stride);
    }

    fn predict_from_both(
        &self,
        angle: usize,
        scale_above: usize,
        scale_left: usize,
        output: &mut [u16],
        stride: usize,
    ) {
        let (width, height) = (self.width(), self.height());
        let step_x = usize::from(DIRECTION_STEPS[(180 - angle) / 3]);
        let step_y = i32::from(DIRECTION_STEPS[(angle - 90) / 3]);
        // The line that ends at the corner divides the block into two parts.
        self.follow_left(-step_y, scale_left, |x| (x + 1) * 64 / step_x, output, stride);
        for (y, row) in output.chunks_mut(stride).take(height).enumerate() {
            let first = (((y + 1) * step_x - 1) / 64).min(width);
            let position = (first * 64) as i32 - ((y + 1) * step_x) as i32;
            follow(&self.above, position, scale_above, &mut row[first..width]);
        }
    }

    /// Fills in the columns from the left edge, each from a certain row on. The samples above that
    /// row can also change.
    #[inline(always)]
    fn follow_left(
        &self,
        step: i32,
        scale: usize,
        first_row: impl Fn(usize) -> usize,
        output: &mut [u16],
        stride: usize,
    ) {
        const COLUMNS: usize = 4;
        let (width, height) = (self.width(), self.height());
        let mut columns = [[0; 64]; COLUMNS];
        for x in (0..width).step_by(COLUMNS) {
            let first = first_row(x);
            if first >= height {
                break;
            }
            for (column, x) in columns.iter_mut().zip(x..) {
                let first = first_row(x).min(height);
                let position = (first * 64) as i32 + (x + 1) as i32 * step;
                follow(&self.left, position, scale, &mut column[first..height]);
            }
            for y in first..height {
                let row = &mut output[y * stride + x..][..COLUMNS];
                for (sample, column) in row.iter_mut().zip(&columns) {
                    *sample = column[y % 64];
                }
            }
        }
    }

    /// Smooths the edges, and doubles their number of samples for small blocks. Returns whether
    /// the edges above and to the left were doubled, as powers of two.
    fn filter_edges(&mut self, angle: usize, filter: &EdgeFilter) -> (usize, usize) {
        let (width, height) = (self.width(), self.height());
        let size = width + height;
        if angle > 90 && angle < 180 && size >= 24 {
            let [left, corner, above] =
                [self.left[ORIGIN], self.above[ORIGIN - 1], self.above[ORIGIN]].map(u32::from);
            self.set_corner(((left * 5 + corner * 6 + above * 5 + 8) >> 4) as u16);
        }
        let (from_above, from_left) = (angle.abs_diff(90), angle.abs_diff(180));
        let (more_above, more_left) = (angle < 90, angle > 180);
        // Each edge is only needed for directions that start there.
        if self.have_above && angle < 180 {
            let count = filter.visible_width + if more_above { height } else { 0 };
            let strength = edge_strength(size, filter.is_smooth, from_above);
            smooth_edge(&mut self.above[ORIGIN - 1..][..count + 1], strength);
        }
        if self.have_left && angle > 90 {
            let count = filter.visible_height + if more_left { width } else { 0 };
            let strength = edge_strength(size, filter.is_smooth, from_left);
            smooth_edge(&mut self.left[ORIGIN - 1..][..count + 1], strength);
        }
        let is_small = size <= if filter.is_smooth { 8 } else { 16 };
        let max = (1 << self.bit_depth) - 1;
        let double_above = is_small && from_above < 40;
        if double_above {
            double_edge(&mut self.above, width + if more_above { height } else { 0 }, max);
        }
        let double_left = is_small && from_left < 40;
        if double_left {
            double_edge(&mut self.left, height + if more_left { width } else { 0 }, max);
        }
        (usize::from(double_above), usize::from(double_left))
    }
}

/// Copies samples from an edge, beginning at a position between two of them. The position is in
/// units of 1/64 sample. With a scale of 1, the edge has twice as many samples.
#[inline(always)]
fn follow(edge: &Edge, position: i32, scale: usize, output: &mut [u16]) {
    if output.is_empty() {
        return;
    }
    let start = (ORIGIN as i32 + (position >> (6 - scale))) as usize;
    let weight = (position << scale >> 1) as u32 & 31;
    let between = |first: u16, second: u16| {
        ((u32::from(first) * (32 - weight) + u32::from(second) * weight + 16) >> 5) as u16
    };
    if scale == 0 {
        let edge = &edge[start..][..output.len() + 1];
        for ((sample, &first), &second) in output.iter_mut().zip(edge).zip(&edge[1..]) {
            *sample = between(first, second);
        }
    } else {
        for (sample, pair) in output.iter_mut().zip(edge[start..].chunks_exact(2)) {
            *sample = between(pair[0], pair[1]);
        }
    }
}

/// How much to smooth an edge, from 0 to 3. This depends on the sum of the width and height of the
/// block, and on the angle between the direction and the edge.
fn edge_strength(size: usize, is_smooth: bool, angle: usize) -> usize {
    // The smallest angles for each strength
    const NEVER: usize = 90;
    let limits = match (is_smooth, size) {
        (false, 0..=8) => [56, NEVER, NEVER],
        (false, 9..=16) => [40, NEVER, NEVER],
        (false, 17..=24) => [8, 16, 32],
        (false, 25..=32) => [0, 4, 32],
        (true, 0..=8) => [40, 64, NEVER],
        (true, 9..=16) => [20, 48, NEVER],
        (true, 17..=24) => [4, 4, 4],
        _ => [0, 0, 0],
    };
    limits.iter().filter(|&&limit| angle >= limit).count()
}

/// Smooths all samples but the first, which is the corner.
fn smooth_edge(edge: &mut [u16], strength: usize) {
    let taps: [u32; 5] = match strength {
        0 => return,
        1 => [0, 4, 8, 4, 0],
        2 => [0, 5, 6, 5, 0],
        _ => [2, 4, 4, 4, 2],
    };
    // Samples before the first and after the last are copies of these.
    let mut input = [0; 129 + 4];
    let count = edge.len();
    input[..2].fill(edge[0]);
    input[2..count + 2].copy_from_slice(edge);
    input[count + 2..count + 4].fill(edge[count - 1]);
    for (sample, around) in edge.iter_mut().zip(input.windows(5)).skip(1) {
        let sum: u32 = around.iter().zip(taps).map(|(&v, t)| u32::from(v) * t).sum();
        *sample = ((sum + 8) >> 4) as u16;
    }
}

/// Puts a new sample between each two others, from the corner up to position `count`. The result
/// starts at position -2.
fn double_edge(edge: &mut Edge, count: usize, max: i32) {
    let mut input = [0; 16 + 3];
    let input = &mut input[..count + 3];
    input[0] = edge[ORIGIN - 1];
    input[1..count + 2].copy_from_slice(&edge[ORIGIN - 1..ORIGIN + count]);
    input[count + 2] = input[count + 1];
    edge[ORIGIN - 2] = input[0];
    for (i, around) in input.windows(4).enumerate() {
        let [a, b, c, d] = [0, 1, 2, 3].map(|j| i32::from(around[j]));
        let middle = (9 * (b + c) - (a + d) + 8) >> 4;
        edge[ORIGIN + 2 * i - 1] = middle.clamp(0, max) as u16;
        edge[ORIGIN + 2 * i] = around[2];
    }
}
