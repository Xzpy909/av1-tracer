//! Encodes frames: takes them one after the other, and gives packets.

mod bits;
mod coefficients;
mod costs;
mod edges;
mod estimate;
mod filters;
mod headers;
mod plan;
mod quantizer;
mod restoration;
mod search;
mod symbol;
mod transform;
mod writer;

use crate::block::BlockSize;
use crate::cdf::Cdfs;
use crate::decoder::default_threads;
use crate::error::EncodeError;
use crate::frame::{Frame, Picture};
use crate::grid::Grid;
use crate::header::{
    BlockDeltas, Cdef, Choice, ChromaLayout, ColorInfo, FilmGrain, FrameHeader, FrameSize,
    FrameType, LoopFilter, OperatingPoint, Quantization, Segmentation, SequenceHeader, StreamInfo,
    TileInfo, TxMode, MAX_SEGMENTS,
};
use crate::obu::ObuKind;
use crate::pool::{in_parallel, Shared};
use crate::tables::quantizer::AC;
use crate::tile::restoration::Previous;
use bits::{write_obu, BitWriter};
use edges::{Edge, Edges};
use filters::{BlockGrids, ChosenFilters, Filters};
use plan::{Plan, Square};
use quantizer::Quantizer;
use search::{RowEnd, Search, SearchedRow, SUPERBLOCK_LOG2};
use std::ops::Range;
use std::sync::Arc;
use symbol::SymbolEncoder;
use writer::BlockWriter;

/// Settings for an [`Encoder`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct EncoderSettings {
    /// How much detail may be lost, from 1 to 255. The smaller the number, the better the frames
    /// look, and the more data they need. The default is 100.
    pub quantizer: u8,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend
    /// on it.
    pub threads: usize,
}

impl Default for EncoderSettings {
    fn default() -> Self {
        EncoderSettings { quantizer: 100, threads: default_threads() }
    }
}

/// By how much the squared error has to go down for each bit, if the steps between two levels have
/// the size 1.
const BIT_PRICE: f32 = 0.086;
/// The same for each unit of `estimate`.
const ESTIMATE_PRICE: f32 = 0.4;

/// A piece of an encoded video, for one frame.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Packet {
    /// What a decoder needs. This is a temporal unit in the words of the AV1 specification.
    pub data: Vec<u8>,
    /// The frame that every decoder gets from it, for example to compare it with the original.
    pub frame: Frame,
}

/// Encodes AV1 video.
///
/// So far every frame is a key frame, so the files are much larger than they have to be.
///
/// ```
/// use av1_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame};
///
/// // A gray frame with 64x48 samples, and color planes of half the size
/// let (luma, color) = ([128; 64 * 48], [128; 32 * 24]);
/// let layout = ChromaLayout::Yuv420;
/// let frame = Frame::new(64, 48, 8, layout, ColorInfo::default(), &[&luma, &color, &color])?;
///
/// let mut encoder = Encoder::new(EncoderSettings::default())?;
/// let mut packets = encoder.encode(&frame)?;
/// packets.extend(encoder.finish()?);
/// assert_eq!(packets.len(), 1);
/// # Ok::<(), av1_tracer::EncodeError>(())
/// ```
pub struct Encoder {
    settings: EncoderSettings,
    /// What all frames have in common. This is known from the first one on.
    sequence: Option<SequenceHeader>,
}

impl Encoder {
    /// Prepares to encode a video.
    pub fn new(settings: EncoderSettings) -> Result<Self, EncodeError> {
        if settings.quantizer == 0 {
            return Err(EncodeError::Unsupported("encoding without any loss"));
        }
        Ok(Encoder { settings, sequence: None })
    }

    /// Encodes the next frame. All frames need the same size and format.
    ///
    /// The packets are for this frame or for earlier ones, and there can be none at all.
    pub fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>, EncodeError> {
        let size = FrameSize::new(frame.width(), frame.height());
        check_color(frame.layout(), &frame.color())?;
        let sequence = sequence_header(&size, frame.bit_depth(), frame.layout(), frame.color());
        if self.sequence.as_ref().is_some_and(|first| *first != sequence) {
            return Err(EncodeError::Invalid("a frame has another size or format than the first"));
        }
        let header = key_frame_header(&sequence, size, self.settings.quantizer);
        let mut data = Vec::new();
        write_obu(ObuKind::TemporalDelimiter, &[], &mut data);
        let frame = encode_key_frame(frame, &sequence, header, self.settings.threads, &mut data);
        self.sequence = Some(sequence);
        Ok(vec![Packet { data, frame }])
    }

    /// Gives the packets that are left after the last frame.
    pub fn finish(&mut self) -> Result<Vec<Packet>, EncodeError> {
        Ok(Vec::new())
    }
}

/// Encodes a frame as a single image, like those in AVIF files. Gives the facts about the image
/// that a file has to repeat, and the data.
pub(crate) fn encode_image(
    frame: &Frame,
    quantizer: u8,
    threads: usize,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let size = FrameSize::new(frame.width(), frame.height());
    check_color(frame.layout(), &frame.color())?;
    let sequence = sequence_header(&size, frame.bit_depth(), frame.layout(), frame.color());
    let sequence = SequenceHeader {
        info: StreamInfo { still_picture: true, ..sequence.info },
        reduced_still_picture: true,
        // The short header for images leaves this to the frame.
        screen_content: Choice::PerFrame,
        ..sequence
    };
    let mut data = Vec::new();
    let header = key_frame_header(&sequence, size, quantizer);
    encode_key_frame(frame, &sequence, header, threads, &mut data);
    Ok((sequence.info, data))
}

/// Some colors go only with planes of the same size and with the full range.
fn check_color(layout: ChromaLayout, color: &ColorInfo) -> Result<(), EncodeError> {
    if layout == ChromaLayout::Monochrome || color.matrix != 0 {
        return Ok(());
    }
    if layout != ChromaLayout::Yuv444 {
        return Err(EncodeError::Invalid("RGB needs planes of the same size"));
    }
    if (color.primaries, color.transfer, color.matrix) == headers::SRGB && !color.full_range {
        return Err(EncodeError::Invalid("sRGB needs the full range of values"));
    }
    Ok(())
}

/// Describes a video whose frames have the given size and format.
fn sequence_header(
    size: &FrameSize,
    bit_depth: u8,
    layout: ChromaLayout,
    color: ColorInfo,
) -> SequenceHeader {
    let profile = match layout {
        ChromaLayout::Yuv422 => 2,
        _ if bit_depth == 12 => 2,
        ChromaLayout::Yuv444 => 1,
        _ => 0,
    };
    let bits = |length: usize| (usize::BITS - (length - 1).leading_zeros()).max(1);
    SequenceHeader {
        info: StreamInfo {
            profile,
            level: level_for(size),
            high_tier: false,
            max_width: size.width as u32,
            max_height: size.height as u32,
            bit_depth,
            layout,
            color,
            still_picture: false,
            film_grain: false,
        },
        reduced_still_picture: false,
        equal_picture_interval: false,
        decoder_model: None,
        operating_points: vec![OperatingPoint { layers: 0, has_decoder_model: false }],
        width_bits: bits(size.width),
        height_bits: bits(size.height),
        frame_ids: None,
        superblock_128: false,
        filter_intra: true,
        intra_edge_filter: true,
        interintra: false,
        masked_compound: false,
        warped_motion: false,
        dual_filter: false,
        order_hint_bits: 0,
        distance_weights: false,
        ref_frame_mvs: false,
        screen_content: Choice::Off,
        integer_mv: Choice::PerFrame,
        superres: false,
        cdef: true,
        restoration: true,
        separate_uv_delta_q: false,
    }
}

/// The lowest level for a frame size. It tells players how much work the video is.
fn level_for(size: &FrameSize) -> u8 {
    /// The number of each level, and the largest number of samples, width and height.
    const LEVELS: [(u8, usize, usize, usize); 7] = [
        (0, 147_456, 2048, 1152),
        (1, 278_784, 2816, 1584),
        (4, 665_856, 4352, 2448),
        (5, 1_065_024, 5504, 3096),
        (8, 2_359_296, 6144, 3456),
        (12, 8_912_896, 8192, 4352),
        (16, 35_651_584, 16384, 8704),
    ];
    /// This one has no limits.
    const HIGHEST: u8 = 31;
    let fits = |&(_, samples, width, height): &(u8, usize, usize, usize)| {
        size.width * size.height <= samples && size.width <= width && size.height <= height
    };
    LEVELS.iter().find(|level| fits(level)).map_or(HIGHEST, |level| level.0)
}

/// Chooses the steps for color, which are smaller if there are fewer samples than for luma, because
/// each of them is seen in a larger area.
fn quantization(sequence: &SequenceHeader, base_index: u8) -> Quantization {
    let StreamInfo { layout, color, bit_depth, .. } = sequence.info;
    // The square of the steps compared with those of luma
    let ratio = match layout {
        ChromaLayout::Yuv420 => 0.6f32,
        ChromaLayout::Yuv422 => 0.83,
        // In RGB, all planes matter.
        _ if color.matrix == 0 => 1.0,
        _ => 1.15,
    };
    let steps = &AC[usize::from(bit_depth - 8) / 2];
    let wanted = f32::from(steps[usize::from(base_index)]) * ratio.sqrt();
    let distance = |index: &u8| (f32::from(steps[usize::from(*index)]) - wanted).abs();
    let nearest = (0..=255).min_by(|a, b| distance(a).total_cmp(&distance(b)));
    let delta = i16::from(nearest.unwrap_or(base_index)) - i16::from(base_index);
    let delta = delta.clamp(-64, 63) as i8;
    let deltas = [0, delta, delta];
    Quantization { base_index, dc_delta: deltas, ac_delta: deltas, matrix_levels: None }
}

fn key_frame_header(sequence: &SequenceHeader, size: FrameSize, quantizer: u8) -> FrameHeader {
    FrameHeader {
        frame_type: FrameType::Key,
        show_frame: true,
        showable_frame: false,
        error_resilient: true,
        disable_cdf_update: false,
        disable_frame_end_update_cdf: true,
        screen_content: false,
        integer_mv: true,
        frame_id: 0,
        order_hint: 0,
        primary_ref: None,
        refresh: 0xff,
        ref_slots: [0; 7],
        size,
        intrabc: false,
        high_precision_mv: false,
        interpolation: Some(0),
        motion_mode_switchable: false,
        ref_frame_mvs: false,
        order_hints: [0; 8],
        sign_bias: [false; 8],
        tiles: TileInfo::fewest(&size, sequence.superblock_128),
        quantization: quantization(sequence, quantizer),
        segmentation: Segmentation::default(),
        deltas: BlockDeltas::default(),
        lossless: [false; MAX_SEGMENTS],
        coded_lossless: false,
        loop_filter: LoopFilter { delta_enabled: false, ..LoopFilter::default() },
        cdef: Cdef::default(),
        restoration: Default::default(),
        tx_mode: TxMode::Select,
        reference_select: false,
        skip_mode: None,
        warped_motion: false,
        reduced_tx_set: false,
        global_motion: Default::default(),
        film_grain: FilmGrain::default(),
    }
}

/// What all parts of a frame have in common.
#[derive(Clone, Copy)]
struct FrameContext<'a> {
    sequence: &'a SequenceHeader,
    header: &'a FrameHeader,
    /// The samples to encode. The planes are filled up to whole superblocks.
    source: &'a [Grid<u16>],
    /// The probabilities at the start of each tile.
    cdfs: &'a Cdfs,
    /// One for each plane.
    quantizers: &'a [Quantizer],
    /// By how much the squared error of luma samples has to go down for each bit.
    bit_price: f32,
    /// The same for each unit of `estimate`, which is about how much a prediction is off. For
    /// luma and color.
    estimate_prices: [f32; 2],
    /// How much a squared error counts, for luma and color.
    weights: [f32; 2],
}

impl FrameContext<'_> {
    /// How much smaller a plane is than luma, as powers of two.
    fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }

    /// The last row and column of a plane plus one, in units of 4 samples of the plane.
    fn plane_end4(&self, plane: usize) -> (usize, usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        (self.header.size.mi_rows >> shift_y, self.header.size.mi_cols >> shift_x)
    }

    /// Whether luma blocks of a size can predict samples from others in the same block.
    fn allows_filter_intra(&self, size: BlockSize) -> bool {
        self.sequence.filter_intra && size.width().max(size.height()) <= 32
    }
}

/// Adds a frame and everything that a decoder needs to know before it. Returns what the decoder gets.
fn encode_key_frame(
    frame: &Frame,
    sequence: &SequenceHeader,
    mut header: FrameHeader,
    threads: usize,
    data: &mut Vec<u8>,
) -> Frame {
    let size = header.size;
    let source = fill_up(frame, &size);
    let bit_depth = sequence.info.bit_depth;
    let quantizers: Vec<Quantizer> = (0..sequence.planes())
        .map(|plane| Quantizer::new(&header.quantization, plane, bit_depth))
        .collect();
    let steps = [0, sequence.planes() - 1].map(|plane| quantizers[plane].step());
    let bit_price = BIT_PRICE * steps[0].powi(2);
    let context = FrameContext {
        sequence,
        header: &header,
        source: &source,
        cdfs: &Cdfs::new(header.quantization.base_index),
        quantizers: &quantizers,
        bit_price,
        estimate_prices: steps.map(|step| ESTIMATE_PRICE * steps[0].powi(2) / step),
        // A bit has to bring as much for the color planes, whose steps can be smaller.
        weights: [1.0, (steps[0] / steps[1]).powi(2)],
    };
    let mut planes = source.clone();
    let mut tiles = Vec::new();
    let mut grids = BlockGrids::new(&size);
    for rows in header.tiles.row_starts.windows(2) {
        for columns in header.tiles.column_starts.windows(2) {
            let (rows, columns) = (rows[0]..rows[1], columns[0]..columns[1]);
            let plans = search_tile(&context, &rows, &columns, threads, &mut planes);
            plans.iter().for_each(|plan| grids.add(plan));
            tiles.push((rows, columns, plans));
        }
    }
    let weights = context.weights;
    let filters = Filters { sequence, source: &source, grids, bit_price, weights, threads };
    let mut filtered_header = header.clone();
    let chosen = filters.run(&mut filtered_header, context.cdfs, &mut planes);
    let context = FrameContext { header: &filtered_header, ..context };
    let tiles: Vec<Vec<u8>> = tiles
        .iter()
        .map(|(rows, columns, plans)| write_tile(&context, rows, columns, plans, &chosen))
        .collect();
    header = filtered_header;

    let StreamInfo { bit_depth, layout, color, .. } = sequence.info;
    let picture = Picture::from_planes(size, bit_depth, layout, color, planes);
    write_obu(ObuKind::SequenceHeader, &headers::write_sequence(sequence), data);
    write_obu(ObuKind::Frame, &join_tiles(sequence, &mut header, &tiles), data);
    Frame { picture: Arc::new(picture) }
}

/// Lets the next row know if a thread panics, so that it does not wait forever.
struct FailureGuard<'a>(&'a Shared<RowEnd>);

impl Drop for FailureGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.fail();
        }
    }
}

/// Decides how to encode the blocks of a tile, and copies the result to the planes of the frame.
/// Returns a plan for each row of superblocks.
fn search_tile(
    frame: &FrameContext,
    rows: &Range<usize>,
    columns: &Range<usize>,
    threads: usize,
    planes: &mut [Grid<u16>],
) -> Vec<Plan> {
    let starts: Vec<usize> = rows.clone().step_by(1 << (SUPERBLOCK_LOG2 - 2)).collect();
    let ends: Vec<Shared<RowEnd>> = starts.iter().map(|_| Shared::default()).collect();
    // Each row stays two superblocks behind the one above.
    let results = in_parallel(threads, starts.iter().enumerate().collect(), |(i, &row)| {
        let _guard = FailureGuard(&ends[i]);
        let above = i.checked_sub(1).map(|i| &ends[i]);
        Search::new(frame, row, rows.clone(), columns.clone()).run(above, &ends[i])
    });
    let copy = |(&row, result): (&usize, SearchedRow)| {
        for (plane, (output, samples)) in planes.iter_mut().zip(&result.planes).enumerate() {
            let start = (row * 4) >> frame.shifts(plane).1;
            for y in start..samples.rows().end {
                output
                    .row_mut(y, samples.columns())
                    .copy_from_slice(samples.row(y, samples.columns()));
            }
        }
        result.plan
    };
    starts.iter().zip(results).map(copy).collect()
}

/// Writes the blocks of a tile, and gives its bytes.
fn write_tile(
    frame: &FrameContext,
    rows: &Range<usize>,
    columns: &Range<usize>,
    plans: &[Plan],
    filters: &ChosenFilters,
) -> Vec<u8> {
    let size = 1 << (SUPERBLOCK_LOG2 - 2);
    let mut symbols = SymbolEncoder::new();
    let mut cdfs = Box::new(frame.cdfs.clone());
    let mut levels = Default::default();
    let mut above = vec![Edge::default(); columns.len().div_ceil(size)];
    let mut previous = [Previous::default(); 3];
    for (row, plan) in rows.clone().step_by(size).zip(plans) {
        let mut edges = Edges::default();
        let mut plan = plan.read();
        for (column, above) in columns.clone().step_by(size).zip(&mut above) {
            edges.above = *above;
            let place = (row, column);
            let units = &filters.restoration;
            frame.write_restoration_units(place, units, &mut previous, &mut symbols, &mut cdfs);
            let mut writer = BlockWriter {
                frame,
                symbols: &mut symbols,
                cdfs: &mut cdfs,
                edges: &mut edges,
                levels: &mut levels,
                cdef: u32::try_from(filters.cdef[(row / size, column / size)]).ok(),
            };
            writer.square(Square { row, column, log2: SUPERBLOCK_LOG2 }, &mut plan);
            *above = edges.above;
        }
    }
    symbols.finish()
}

/// Copies the samples of a frame. The planes are filled up to whole superblocks with the samples
/// at the edges.
fn fill_up(frame: &Frame, size: &FrameSize) -> Vec<Grid<u16>> {
    let planes = frame.planes().enumerate().map(|(i, plane)| {
        let (shift_x, shift_y) = if i > 0 { frame.layout().shifts() } else { (0, 0) };
        let height = (size.mi_rows * 4).next_multiple_of(64) >> shift_y;
        let width = (size.mi_cols * 4).next_multiple_of(64) >> shift_x;
        let mut output = Grid::new(0..height, 0..width, 0);
        for y in 0..height {
            let samples = plane.row(y.min(plane.height() - 1));
            let (inside, outside) = output.row_mut(y, 0..width).split_at_mut(samples.len());
            inside.copy_from_slice(samples);
            outside.fill(samples[samples.len() - 1]);
        }
        output
    });
    planes.collect()
}

/// Puts the header and the tiles of a frame together.
fn join_tiles(sequence: &SequenceHeader, header: &mut FrameHeader, tiles: &[Vec<u8>]) -> Vec<u8> {
    let (last, others) = tiles.split_last().expect("a frame has tiles");
    let largest = others.iter().map(Vec::len).max();
    if let Some(largest) = largest {
        header.tiles.size_bytes = (largest - 1).max(1).ilog2() as usize / 8 + 1;
    }
    let mut writer = BitWriter::default();
    headers::write_frame(&mut writer, header, sequence);
    let mut data = writer.finish();
    if largest.is_some() {
        // tile_start_and_end_present_flag, which is not set
        data.push(0);
    }
    for tile in others {
        data.extend_from_slice(&(tile.len() - 1).to_le_bytes()[..header.tiles.size_bytes]);
        data.extend_from_slice(tile);
    }
    data.extend_from_slice(last);
    data
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Decoder;

    /// Numbers that look random, but are the same each time.
    pub struct Random(u64);

    impl Random {
        pub fn new(seed: u64) -> Self {
            Random(seed)
        }

        pub fn below(&mut self, limit: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as usize % limit
        }
    }

    const ALL_LAYOUTS: [ChromaLayout; 4] = [
        ChromaLayout::Monochrome,
        ChromaLayout::Yuv420,
        ChromaLayout::Yuv422,
        ChromaLayout::Yuv444,
    ];

    /// A picture with smooth areas, sharp edges, lines and noise.
    fn test_frame(width: usize, height: usize, bit_depth: u8, layout: ChromaLayout) -> Frame {
        let mut random = Random::new((width * height + 1) as u64);
        let max = (1 << bit_depth) - 1;
        let planes: Vec<Vec<u16>> = (0..layout.planes())
            .map(|plane| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = FrameSize::new(width, height).plane_size(shift_x, shift_y);
                let sample = |i: usize| {
                    let (x, y) = (i % width, i / width);
                    let value = match (x / 24 + y / 40 + plane) % 5 {
                        0 => max / 3 + (x * max / 200) + (y * max / 150),
                        1 => random.below(max + 1),
                        2 => (x + y) / 3 % 2 * max,
                        3 => max / 2 + random.below(max / 16 + 1),
                        _ => max - y % 100 * max / 100,
                    };
                    value.min(max) as u16
                };
                (0..width * height).map(sample).collect()
            })
            .collect();
        let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
        Frame::new(width, height, bit_depth, layout, ColorInfo::default(), &planes).unwrap()
    }

    fn assert_same(a: &Frame, b: &Frame, name: &str) {
        assert_eq!((a.width(), a.height()), (b.width(), b.height()), "{name}");
        assert_eq!((a.bit_depth(), a.layout()), (b.bit_depth(), b.layout()), "{name}");
        for (i, (a, b)) in a.planes().zip(b.planes()).enumerate() {
            for (y, (a, b)) in a.rows().zip(b.rows()).enumerate() {
                assert!(a == b, "{name}: line {y} of plane {i} is different");
            }
        }
    }

    /// Encodes a frame, and makes sure that the decoder gets the same one as the encoder.
    fn check(frame: &Frame, quantizer: u8) -> Packet {
        let mut encoder = Encoder::new(EncoderSettings { quantizer, threads: 2 }).unwrap();
        let mut packets = encoder.encode(frame).unwrap();
        packets.extend(encoder.finish().unwrap());
        let [packet] = <[Packet; 1]>::try_from(packets).unwrap();
        let decoded = Decoder::new().decode(&packet.data).unwrap();
        let name = format!(
            "{}x{} {:?} with {} bits, quantizer {quantizer}",
            frame.width(),
            frame.height(),
            frame.layout(),
            frame.bit_depth()
        );
        assert_eq!(decoded.len(), 1, "{name}");
        assert_same(&packet.frame, &decoded[0], &name);
        packet
    }

    #[test]
    fn decoder_gets_the_same_frame() {
        let sizes = [
            (1, 1),
            (1, 40),
            (70, 2),
            (8, 8),
            (9, 7),
            (16, 16),
            (17, 15),
            (33, 64),
            (64, 33),
            (65, 63),
            (100, 75),
            (130, 200),
        ];
        for (width, height) in sizes {
            for bit_depth in [8, 10, 12] {
                for layout in ALL_LAYOUTS {
                    let frame = test_frame(width, height, bit_depth, layout);
                    for quantizer in [1, 60, 130, 255] {
                        check(&frame, quantizer);
                    }
                }
            }
        }
    }
}
