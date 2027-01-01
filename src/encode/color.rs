//! How well people see errors in the colors of HDR videos.
//!
//! What one level more or less of a color changes depends on what is there. Red is easy to see in
//! gray, hard to see in a strong blue, and even harder in the dark. SDR looks best if this does not
//! matter and all errors count the same. HDR has fewer levels for usual colors, so each of them
//! changes more, and nothing that is the same for all scenes is good: with what is right for gray
//! walls, half of the data of a scene at night goes to the noise in its red.

use super::frame::Original;
use super::logarithm::{exp2, log2};
use super::quality::{usual_color_steps, WEIGHT_SIZE};
use crate::avif::color::luma_weights;
use crate::avif::light::Light;
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, SequenceHeader};
use crate::threads::Threads;

/// How well the colors of a frame should look.
pub(super) struct ColorQuality {
    /// How much the squared error counts in each 8x8 luma samples, for U and V. A weight of 1 goes
    /// with the steps of the quantizers in the header.
    pub weights: [Grid<f32>; 2],
    /// The squares of these steps, compared with those for luma.
    pub steps: [f32; 2],
}

/// Knows what light the samples of a video stand for, and what people see of it.
pub(super) struct Eye {
    /// The light for values from 0 to 1, which all have the same distance. 1 is white.
    light: Vec<f32>,
    /// What the values of red, green and blue get from those of U and V.
    from_color: [[f32; 3]; 2],
    /// How much red, green and blue light each of the three kinds of receptors gets.
    receptors: [[f32; 3]; 3],
    /// The sample for black in luma, and how many levels the values have in luma and in color. This
    /// is for 8 bits.
    black: f32,
    levels: [f32; 2],
    /// The squares of the usual steps for U and V, compared with those for luma.
    usual_steps: [f32; 2],
}

/// What is known about 8x8 luma samples and the color samples in the same place.
#[derive(Clone, Copy, Default)]
struct Block {
    /// How much errors in each plane change what people see.
    prices: [f32; 3],
    /// About how large the squared errors will be.
    errors: [f32; 3],
}

impl Eye {
    /// Gives nothing for SDR, where everything stays as usual, and for colors that are not known.
    pub fn new(sequence: &SequenceHeader) -> Option<Self> {
        /// How much of the light the receptors for long, middle and short waves get, with the
        /// primaries of BT.709. This is the same as in SSIMULACRA2.
        const RECEPTORS: [[f32; 3]; 3] =
            [[0.3, 0.622, 0.078], [0.23, 0.692, 0.078], [0.243_422_69, 0.204_767_44, 0.551_809_87]];
        let info = sequence.info.color;
        if !info.is_hdr() || sequence.info.layout == ChromaLayout::Monochrome {
            return None;
        }
        // Without information, the colors are probably those of most HDR videos.
        let known = |value| if value == 2 { 9 } else { value };
        let info =
            ColorInfo { primaries: known(info.primaries), matrix: known(info.matrix), ..info };
        let (red, blue) = luma_weights(&info).ok()?;
        let green = 1.0 - red - blue;
        let (from_u, from_v) = (2.0 * (1.0 - blue), 2.0 * (1.0 - red));
        let from_color =
            [[0.0, -from_u * blue / green, from_u], [from_v, -from_v * red / green, 0.0]];

        let light = Light::new(&info)?;
        let table = light.tables(10)[0].iter().map(|&value| light.finish([value; 3])[0]).collect();
        let primaries = light.conversion(&Light::new(&ColorInfo::SRGB)?);
        let receptors = [0, 1, 2].map(|channel| {
            let mut color = [0.0; 3];
            color[channel] = 1.0;
            let color = primaries.map_or(color, |primaries| primaries.apply(color));
            RECEPTORS.map(|shares| (0..3).map(|i| shares[i] * color[i]).sum::<f32>())
        });
        let (black, levels) =
            if info.full_range { (0.0, [255.0; 2]) } else { (16.0, [219.0, 224.0]) };
        Some(Eye {
            light: table,
            from_color: from_color.map(|row| row.map(|factor: f64| factor as f32)),
            receptors: [0, 1, 2].map(|kind| receptors.map(|shares| shares[kind])),
            black,
            levels,
            usual_steps: usual_color_steps(sequence),
        })
    }

    /// How much one level more in each plane changes what people see: in luma how bright something
    /// is, in U how blue, and in V how red or green. These are squares, and the samples are those
    /// for 8 bits.
    fn changes(&self, [y, u, v]: [f32; 3]) -> [f32; 3] {
        /// This much light is always there. Without it, people would see everything in the dark.
        const DARK: f32 = 0.003_793;
        /// How much a change of the color counts, compared with one of the brightness. These fit
        /// best to what SSIMULACRA2 says about errors in 12 HDR scenes.
        const BLUE: f32 = 0.5;
        const RED: f32 = 2.3;
        let [y_levels, color_levels] = self.levels;
        let y = (y - self.black) / y_levels;
        let [u, v] = [u, v].map(|sample| (sample - 128.0) / color_levels);
        let [from_u, from_v] = &self.from_color;
        // The light, and how fast it grows with the value
        let (mut light, mut growth) = ([0.0; 3], [0.0; 3]);
        for i in 0..3 {
            let steps = (self.light.len() - 1) as f32;
            let place = (y + u * from_u[i] + v * from_v[i]).clamp(0.0, 1.0) * steps;
            let index = (place as usize).min(self.light.len() - 2);
            let [low, high] = [self.light[index], self.light[index + 1]];
            light[i] = low + (high - low) * (place - index as f32);
            growth[i] = (high - low) * steps;
        }
        let received = |light: [f32; 3]| -> [f32; 3] {
            self.receptors.map(|shares| (0..3).map(|i| shares[i] * light[i]).sum::<f32>())
        };
        // What receptors say grows with the cube root of the light.
        let rates =
            received(light).map(|light| exp2(log2(light.max(0.0) + DARK) * (-2.0 / 3.0)) / 3.0);
        let change = |values: [f32; 3]| {
            let change = received([0, 1, 2].map(|i| values[i] * growth[i]));
            [0, 1, 2].map(|i| change[i] * rates[i])
        };
        let [long, middle, _] = change([1.0 / y_levels; 3]);
        let brightness = (long + middle) / 2.0;
        let [long, middle, short] = change(from_u.map(|factor| factor / color_levels));
        let blue = BLUE * (short - (long + middle) / 2.0);
        let [long, middle, _] = change(from_v.map(|factor| factor / color_levels));
        let red = RED * (long - middle);
        [brightness, blue, red].map(|change| change * change)
    }

    /// Finds out how well the colors of a frame should look. `visible` is how well errors in luma
    /// are seen, and `weights` is how much they count, where more than that matters. `step` is the
    /// size of the steps for luma if the weight is 1, in samples with 8 bits.
    pub fn judge(
        &self,
        original: &Original,
        visible: &Grid<f32>,
        weights: &Grid<f32>,
        step: f32,
        threads: &Threads,
    ) -> ColorQuality {
        /// How much errors in luma are hidden by texture, as a power of its variance.
        const TEXTURE: f32 = 0.53;
        /// The squared error of smooth samples, compared with the squared step. If the samples change
        /// less than that, it is not more than their variance.
        const ERROR: f32 = 0.05;
        /// The squares of the steps are at least this much of the usual ones, and at most this much
        /// of those for luma. Some games would spend a lot on their colors otherwise, and only some
        /// scores would rise.
        const FINEST: f32 = 0.7;
        const COARSEST: f32 = 4.0;
        /// The limits for how much more errors count in some places than in others. Dark areas would
        /// lose their color without them.
        const WEIGHTS: [f32; 2] = [0.25, 16.0];

        let (rows, columns) = (weights.rows(), weights.columns());
        let planes = original.planes();
        let shifts = original.picture.layout.shifts();
        let unit = f32::from(1u16 << (original.picture.bit_depth - 8));
        let usual = [1.0, self.usual_steps[0], self.usual_steps[1]];
        let mut blocks = Grid::new(rows.clone(), columns.clone(), Block::default());
        threads.fill_rows(blocks.data_mut(), columns.end, 8, |row, blocks| {
            for (column, block) in blocks.iter_mut().enumerate() {
                let facts = [0, 1, 2].map(|plane| {
                    let shifts = if plane > 0 { shifts } else { (0, 0) };
                    let size = (WEIGHT_SIZE >> shifts.0, WEIGHT_SIZE >> shifts.1);
                    average_and_variance(&planes[plane], (row * size.1, column * size.0), size)
                });
                let averages = facts.map(|(average, _)| average / unit);
                let variances = facts.map(|(_, variance)| variance / (unit * unit));
                let [y, u, v] = self.changes(averages);
                let hidden = exp2(-TEXTURE * log2(variances[0] + 1.0));
                let [_, usual_u, usual_v] = usual;
                block.prices = [y * hidden, u / usual_u, v / usual_v];
                let largest = ERROR * step * step / weights[(row, column)];
                block.errors = [0, 1, 2].map(|plane| {
                    let (variance, largest) = (variances[plane], largest * usual[plane]);
                    variance * largest / (variance + largest)
                });
            }
        });
        // How much more errors count than `visible` says, on average over all of them
        let averages = [0, 1, 2].map(|plane| {
            let (mut sum, mut usual) = (0.0, 0.0);
            for (block, &visible) in blocks.data().iter().zip(visible.data()) {
                sum += f64::from(block.errors[plane] * block.prices[plane]);
                usual += f64::from(block.errors[plane] * visible);
            }
            (sum / usual) as f32
        });
        let mut output =
            ColorQuality { weights: [weights.clone(), weights.clone()], steps: self.usual_steps };
        for plane in 1..3 {
            let step = averages[0] / averages[plane];
            // There is nothing to see in gray videos.
            if !(step.is_finite() && step > 0.0) {
                continue;
            }
            output.steps[plane - 1] = step.clamp(FINEST * usual[plane], COARSEST);
            let weights = output.weights[plane - 1].data_mut();
            for ((weight, block), visible) in
                weights.iter_mut().zip(blocks.data()).zip(visible.data())
            {
                let more = block.prices[plane] / (averages[plane] * visible);
                *weight *= more.clamp(WEIGHTS[0], WEIGHTS[1]);
            }
        }
        output
    }
}

/// The average and the variance of a part of a plane.
fn average_and_variance(
    plane: &Grid<u16>,
    (row, column): (usize, usize),
    (width, height): (usize, usize),
) -> (f32, f32) {
    let (mut sum, mut squares) = (0, 0);
    for samples in plane.tail(row, column).chunks(plane.stride()).take(height) {
        for &sample in &samples[..width] {
            sum += u32::from(sample);
            squares += u32::from(sample) * u32::from(sample);
        }
    }
    let count = (width * height) as u64;
    let variance = (count * u64::from(squares) - u64::from(sum).pow(2)) as f32;
    let count = count as f32;
    (sum as f32 / count, variance / (count * count))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::sequence_header;
    use crate::encode::tests::{draw, Random};
    use crate::header::FrameSize;

    fn eye(layout: ChromaLayout, color: ColorInfo) -> Option<Eye> {
        Eye::new(&sequence_header(&FrameSize::new(64, 64), 10, layout, color))
    }

    #[test]
    fn only_for_hdr() {
        let hdr = ColorInfo::HDR;
        let rgb = ColorInfo { matrix: 0, ..hdr };
        let unknown = ColorInfo { primaries: 2, matrix: 2, ..hdr };
        for (layout, color, is_known) in [
            (ChromaLayout::Yuv420, hdr, true),
            (ChromaLayout::Yuv444, hdr, true),
            (ChromaLayout::Yuv420, ColorInfo { transfer: 18, ..hdr }, true),
            (ChromaLayout::Yuv420, unknown, true),
            (ChromaLayout::Monochrome, hdr, false),
            (ChromaLayout::Yuv444, rgb, false),
            (ChromaLayout::Yuv420, ColorInfo::SRGB, false),
            (ChromaLayout::Yuv420, ColorInfo::default(), false),
        ] {
            assert_eq!(eye(layout, color).is_some(), is_known, "{layout:?}, {color:?}");
        }
        let [known, unknown] =
            [hdr, unknown].map(|color| eye(ChromaLayout::Yuv420, color).unwrap());
        assert_eq!(known.changes([100.0, 120.0, 130.0]), unknown.changes([100.0, 120.0, 130.0]));
    }

    #[test]
    fn errors_change_more_in_some_colors() {
        for transfer in [16, 18] {
            let color = ColorInfo { transfer, full_range: false, ..ColorInfo::HDR };
            let eye = eye(ChromaLayout::Yuv420, color).unwrap();
            let [gray, dark, bright, blue, red] = [
                [110.0, 128.0, 128.0],
                [30.0, 128.0, 128.0],
                [160.0, 128.0, 128.0],
                [80.0, 160.0, 120.0],
                [80.0, 120.0, 160.0],
            ]
            .map(|samples| eye.changes(samples));
            for plane in 0..3 {
                assert!(dark[plane] < gray[plane] && gray[plane] < bright[plane], "{plane}");
            }
            // Compared with luma, blue is easier to see in blue, and red is harder to see there.
            let [blue, gray, red] = [blue, gray, red].map(|[y, u, v]| [u / y, v / y]);
            assert!(blue[0] > 1.5 * gray[0] && red[0] < gray[0], "{blue:?} {gray:?} {red:?}");
            assert!(blue[1] < gray[1], "{blue:?} {gray:?} {red:?}");
        }
    }

    /// Judges a frame that has one color with a bit of noise on its left side, and another one on
    /// the right. Without noise, there is only the color on the left.
    fn judge(layout: ChromaLayout, colors: [[usize; 3]; 2], noise: usize) -> ColorQuality {
        let mut random = Random::new(1);
        let frame = draw((128, 64), 10, layout, |plane, x, _| {
            4 * colors[x / 64][plane] + random.below(noise + 1)
        });
        let color = ColorInfo { full_range: false, ..ColorInfo::HDR };
        let original = Original::new(&frame, &Threads::new(1));
        let visible = Grid::new(0..8, 0..16, 2.0);
        let weights = Grid::new(0..8, 0..16, 1.0);
        eye(layout, color).unwrap().judge(&original, &visible, &weights, 20.0, &Threads::new(2))
    }

    #[test]
    fn steps_go_with_the_colors() {
        for layout in [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444] {
            let usual = eye(layout, ColorInfo::HDR).unwrap().usual_steps;
            let [gray, blue] = [[110, 128, 128], [80, 160, 120]];
            let of_gray = judge(layout, [gray; 2], 20);
            let of_blue = judge(layout, [blue; 2], 20);
            assert!(of_blue.steps[0] < 0.8 * of_gray.steps[0], "{:?}", of_blue.steps);
            assert!(of_blue.steps[1] > 1.2 * of_gray.steps[1], "{:?}", of_blue.steps);
            for weights in of_gray.weights.iter().chain(&of_blue.weights) {
                assert!(weights.data().iter().all(|weight| (0.8..1.25).contains(weight)));
            }
            // Both together have steps between them, and the weights make up for the difference.
            let both = judge(layout, [gray, blue], 20);
            for plane in 0..2 {
                let steps = [&of_gray, &of_blue, &both].map(|quality| quality.steps[plane]);
                assert!(steps[2] > steps[0].min(steps[1]) && steps[2] < steps[0].max(steps[1]));
                let [left, right] = [4, 12].map(|column| both.weights[plane][(4, column)]);
                assert_eq!(left > right, steps[0] < steps[1]);
            }
            // The dark does not lose all of its color.
            let dark = judge(layout, [gray, [30, 128, 128]], 20);
            let lowest = dark.weights[1].data().iter().fold(1.0, |lowest: f32, &w| lowest.min(w));
            assert_eq!(lowest, 0.25);
            // Without color, there is nothing to choose.
            let nothing = judge(layout, [gray; 2], 0);
            assert_eq!(nothing.steps, usual);
            assert!(nothing.weights[0].data().iter().all(|&weight| weight == 1.0));
        }
    }
}
