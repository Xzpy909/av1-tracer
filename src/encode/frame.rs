//! Encoding a single frame.

use super::bits::{write_obu, BitWriter};
use super::camera::{find_camera_motion, OtherFrame};
use super::copies::{Copies, Finished};
use super::effort::{Effort, Kind, ALL_REFERENCES};
use super::filters::Filters;
use super::group::{References, StoredFrame};
use super::headers;
use super::motion::{guess_motion, Guesses};
use super::plan::PlannedBlock;
use super::progress::ImageProgress;
use super::pyramid::Pyramid;
use super::quality::{guess_cost, step_size, usual_weights, FrameQuality};
use super::repeats::Repeats;
use super::search::SUPERBLOCK_LOG2;
use super::tile::{search_frame, SearchedFrame};
use crate::block::{mode, BlockInfo, BlockSize};
use crate::cdf::Cdfs;
use crate::frame::{Conversion, Ending, Frame, Picture, Reference};
use crate::grid::Grid;
use crate::header::{
    FilmGrain, FrameHeader, FrameSize, GlobalMotion, MotionKind, SequenceHeader, StreamInfo,
    BWDREF_FRAME,
};
use crate::motion::{FrameMotion, MotionField};
use crate::obu::ObuKind;
use crate::predict::warp::Warp;
use crate::threads::Threads;
use crate::tile::candidates::Surroundings;
use std::ops::Range;
use std::sync::Arc;

/// The size of superblocks in luma samples.
const SUPERBLOCK: usize = 1 << SUPERBLOCK_LOG2;

/// A frame to encode.
pub(super) struct Original {
    /// The samples. The planes are filled up to whole superblocks with those at the edges.
    pub picture: Picture,
    /// Copies for finding motion.
    pub luma: Arc<Pyramid>,
    /// Whether this frame shows something else than the one before.
    pub starts_scene: bool,
    /// How things seem to have moved since the frame before, if there is one.
    pub motion: Option<Guesses>,
    /// For an image that was a JPEG file before, see `squares::jpeg_share`.
    pub jpeg_share: Option<f32>,
    /// For an image that can have palettes, but is not made of text.
    pub is_drawing: bool,
    /// Counts the superblocks that are decided.
    pub progress: Option<ImageProgress>,
}

/// The width and height of a plane that is filled up to whole superblocks. The shifts say how much
/// smaller it is than luma.
pub(crate) fn filled_size(size: &FrameSize, (shift_x, shift_y): (usize, usize)) -> (usize, usize) {
    let filled = |blocks: usize| (blocks * 4).next_multiple_of(SUPERBLOCK);
    (filled(size.mi_cols) >> shift_x, filled(size.mi_rows) >> shift_y)
}

impl Original {
    #[cfg(test)]
    pub fn new(frame: &Frame, threads: &Threads) -> Self {
        let conversion =
            frame.conversion(frame.bit_depth()).expect("frames have a valid bit depth");
        Self::converted(frame, &conversion, threads)
    }

    /// The same with another number of bits per sample.
    pub fn converted(frame: &Frame, conversion: &Conversion, threads: &Threads) -> Self {
        let size = FrameSize::new(frame.width(), frame.height());
        let planes = frame.planes().enumerate().map(|(i, plane)| {
            let shifts = if i > 0 { frame.layout().shifts() } else { (0, 0) };
            let (width, height) = filled_size(&size, shifts);
            let mut output = Grid::new(0..height, 0..width, 0);
            threads.fill_rows(output.data_mut(), width, SUPERBLOCK, |y, row| {
                let samples = plane.row(y.min(plane.height() - 1));
                let (inside, outside) = row.split_at_mut(samples.len());
                conversion.convert(i, samples, inside);
                outside.fill(inside[samples.len() - 1]);
            });
            output
        });
        let planes = planes.collect();
        let picture =
            Picture::from_planes(size, conversion.bit_depth, frame.layout(), frame.color(), planes);
        Self::from_picture(picture, threads)
    }

    /// The same frame with other samples.
    pub fn with_planes(&self, planes: Vec<Grid<u16>>, threads: &Threads) -> Self {
        let &Picture { size, bit_depth, layout, color, .. } = &self.picture;
        Self::from_picture(Picture::from_planes(size, bit_depth, layout, color, planes), threads)
    }

    /// Takes a picture whose planes have the size that `filled_size` gives.
    pub fn from_picture(picture: Picture, threads: &Threads) -> Self {
        let luma = Pyramid::new(&picture.planes()[0], &picture.size, picture.bit_depth, threads);
        Original {
            picture,
            luma: Arc::new(luma),
            starts_scene: false,
            motion: None,
            jpeg_share: None,
            is_drawing: false,
            progress: None,
        }
    }

    pub fn planes(&self) -> &[Grid<u16>] {
        self.picture.planes()
    }
}

/// What all parts of a frame have in common.
#[derive(Clone, Copy)]
pub(super) struct FrameContext<'a> {
    pub sequence: &'a SequenceHeader,
    pub header: &'a FrameHeader,
    /// The samples to encode. The planes are filled up to whole superblocks.
    pub source: &'a [Grid<u16>],
    /// The probabilities at the start of each tile.
    pub cdfs: &'a Cdfs,
    /// How well each part should look.
    pub quality: &'a FrameQuality,
    /// What is known about other frames, if blocks can be predicted from them.
    pub inter: Option<&'a InterContext<'a>>,
    /// What is known about repeated patterns, if blocks can be copied from other places.
    pub copies: Option<&'a Copies>,
    /// See `Original::jpeg_share`.
    pub jpeg_share: Option<f32>,
    /// See `Original::progress`.
    pub progress: Option<&'a ImageProgress>,
    pub effort: &'a Effort,
}

/// The frames that blocks can be predicted from.
pub(super) struct InterContext<'a> {
    /// All of them by their names.
    pub references: &'a References,
    /// The names of those that are different.
    pub names: Vec<i8>,
    /// Those that can be combined.
    pub pairs: Vec<[i8; 2]>,
    /// The motion that is expected from earlier frames.
    motion_field: Option<MotionField>,
    /// The luma samples of the frame to encode.
    pub luma: &'a Pyramid,
    /// How things have moved, for each name.
    pub guesses: [Option<Guesses>; 8],
    /// How the camera has moved, for each name.
    pub camera: [GlobalMotion; 8],
    /// The same, ready for predictions.
    pub warps: [Option<Warp>; 8],
}

impl FrameContext<'_> {
    /// Whether nothing gets lost.
    pub fn is_exact(&self) -> bool {
        self.header.lossless[0]
    }

    /// The size of superblocks in units of 4 luma samples.
    pub fn superblock(&self) -> usize {
        self.sequence.superblock_size() / 4
    }

    /// The size of blocks that fill a whole superblock.
    pub fn superblock_block(&self) -> BlockSize {
        match self.sequence.superblock_128 {
            true => BlockSize::B128x128,
            false => BlockSize::B64x64,
        }
    }

    /// The number of the part of its superblock with 64x64 samples that has a place.
    pub fn part(&self, row: usize, column: usize) -> u8 {
        let parts = self.superblock() / 16;
        (row / 16 % parts * parts + column / 16 % parts) as u8
    }

    /// How much smaller a plane is than luma, as powers of two.
    pub fn shifts(&self, plane: usize) -> (usize, usize) {
        self.sequence.shifts(plane)
    }

    /// The last row and column of a plane plus one, in units of 4 samples of the plane.
    pub fn plane_end4(&self, plane: usize) -> (usize, usize) {
        let (shift_x, shift_y) = self.shifts(plane);
        (self.header.size.mi_rows >> shift_y, self.header.size.mi_cols >> shift_x)
    }

    /// How a block is distorted if its mode follows the camera.
    pub fn camera_warp(&self, mode: u8, name: i8) -> Option<&Warp> {
        let is_global = matches!(mode, mode::GLOBAL_MV | mode::GLOBAL_GLOBAL_MV);
        self.inter.filter(|_| is_global)?.warps[name as usize].as_ref()
    }

    /// Whether blocks can have motion vectors.
    pub fn has_vectors(&self) -> bool {
        self.inter.is_some() || self.copies.is_some()
    }

    /// The smallest difference between motion vectors.
    pub fn vector_step(&self) -> i16 {
        if self.header.high_precision_mv {
            1
        } else {
            2
        }
    }

    /// Whether luma blocks of a size can predict samples from others in the same block.
    pub fn allows_filter_intra(&self, size: BlockSize) -> bool {
        self.sequence.filter_intra && size.width().max(size.height()) <= 32
    }

    /// Whether color can be predicted from luma. Without any loss, this needs blocks that are as
    /// small as their transforms.
    pub fn allows_cfl(&self, block: &PlannedBlock) -> bool {
        let size = block.size;
        let largest = if block.is_lossless { 4 } else { 32 };
        size.width().max(size.height()) <= largest
    }

    /// Whether blocks of a size can have palettes.
    pub fn allows_palettes(&self, size: BlockSize) -> bool {
        let largest_side = size.width().max(size.height());
        self.header.screen_content && size >= BlockSize::B8x8 && largest_side <= 64
    }

    /// Whether blocks of a size can be the average of the two closest frames, without any further
    /// details.
    pub fn allows_skip_mode(&self, size: BlockSize) -> bool {
        self.header.skip_mode.is_some() && size.width().min(size.height()) >= 8
    }

    /// What the blocks of a tile know about others.
    pub fn surroundings<'b>(
        &'b self,
        rows: &'b Range<usize>,
        columns: &'b Range<usize>,
        blocks: &'b Grid<BlockInfo>,
    ) -> Surroundings<'b> {
        Surroundings {
            sequence: self.sequence,
            header: self.header,
            motion_field: self.inter.and_then(|inter| inter.motion_field.as_ref()),
            rows,
            columns,
            blocks,
            decoded_rows: None,
        }
    }
}

impl<'a> InterContext<'a> {
    /// Compares a frame with its reference frames, as far as they have one of the `wanted` names. For
    /// some of them, whose numbers are in `known`, this has been done before.
    fn new(
        sequence: &SequenceHeader,
        header: &FrameHeader,
        references: &'a References,
        wanted: &[i8],
        mut known: Vec<(usize, Guesses)>,
        luma: &'a Pyramid,
        threads: &Threads,
    ) -> Self {
        let distance = |frame: &StoredFrame| {
            sequence.relative_distance(header.order_hint, frame.reference.header.order_hint)
        };
        // The last frame of a group has no later ones to help, so it needs all of the others.
        let is_last = references.iter().flatten().all(|frame| distance(frame) > 0);
        let wanted = if is_last { &ALL_REFERENCES } else { wanted };
        let mut names: Vec<i8> = Vec::new();
        let number = |name: i8| references[name as usize].as_ref().map(|frame| frame.number);
        for &name in wanted {
            if names.iter().all(|&other| number(other) != number(name)) {
                names.push(name);
            }
        }
        let mut guesses = [const { None }; 8];
        let mut missing = Vec::new();
        for &name in &names {
            match known.iter().position(|(other, _)| Some(*other) == number(name)) {
                Some(i) => guesses[name as usize] = Some(known.swap_remove(i).1),
                None => missing.push(name),
            }
        }
        let found = threads.in_parallel(missing, |name| {
            let reference = references[name as usize].as_ref()?;
            Some((name, guess_motion(luma, &reference.luma)))
        });
        for (name, found) in found.into_iter().flatten() {
            guesses[name as usize] = Some(found);
        }
        let others = names.iter().filter_map(|&name| {
            let (frame, guesses) = (references[name as usize].as_ref()?, &guesses[name as usize]);
            let (distance, guesses) = (distance(frame), guesses.as_ref()?);
            Some(OtherFrame { name, distance, luma: &frame.luma, guesses })
        });
        let step = step_size(header.quantization.base_index, sequence.info.bit_depth);
        let previous = header.primary_ref.and_then(|i| references[i + 1].as_ref());
        let previous =
            previous.map_or_else(Default::default, |frame| frame.reference.header.global_motion);
        let camera = find_camera_motion(luma, others.collect(), step, &previous);
        let warps = camera.map(|motion| match motion.kind {
            MotionKind::Identity => None,
            _ => Warp::new(motion.params),
        });
        let mut pairs = Vec::new();
        for &first in names.iter().filter(|&&name| name < BWDREF_FRAME) {
            for &second in names.iter().filter(|&&name| name >= BWDREF_FRAME) {
                pairs.push([first, second]);
            }
        }
        let motion_field = header.ref_frame_mvs.then(|| {
            let references =
                references.each_ref().map(|frame| frame.as_ref().map(|frame| &frame.reference));
            MotionField::new(sequence, header, &references)
        });
        InterContext { references, names, pairs, motion_field, luma, guesses, camera, warps }
    }
}

/// Where blocks can come from, apart from the samples next to them.
pub(super) enum Sources<'a> {
    Nowhere,
    /// How things have moved can be known for some of the frames, which are given by their numbers.
    OtherFrames(&'a References, Vec<(usize, Guesses)>),
    SameFrame(Repeats),
}

/// Encodes a frame. Returns the data, and what the decoder gets.
pub(super) fn encode_frame(
    original: &Original,
    sequence: &SequenceHeader,
    mut header: FrameHeader,
    sources: Sources,
    quality: &FrameQuality,
    speed: u8,
    threads: &Threads,
) -> (Vec<u8>, Reference) {
    let size = header.size;
    let source = original.planes();
    let kind = match sources {
        Sources::OtherFrames(..) if header.refresh == 0 => Kind::LeafFrame,
        Sources::OtherFrames(..) => Kind::InterFrame,
        _ if original.is_drawing => Kind::Drawing,
        _ if header.screen_content => Kind::Screenshot,
        _ if sequence.info.still_picture => Kind::Image,
        _ => Kind::KeyFrame,
    };
    // The effort for other frames does not depend on this, and neither does the search without any
    // loss.
    let cost = if kind.is_image() && !header.lossless[0] {
        let weight = usual_weights(sequence, &header)[0];
        let cost = quality.usual_cost(&source[0], weight, sequence.info.bit_depth, threads);
        guess_cost(kind, original.jpeg_share.is_some(), cost)
    } else {
        0.0
    };
    let effort = &Effort::new(speed, kind, cost);
    let (others, repeats) = match sources {
        Sources::Nowhere => (None, None),
        Sources::OtherFrames(references, motion) => (Some((references, motion)), None),
        Sources::SameFrame(repeats) => (None, Some(repeats)),
    };
    let references = others.as_ref().map(|&(references, _)| references);
    let primary = header.primary_ref.and_then(|i| references?[i + 1].as_ref());
    let mut cdfs = match primary {
        Some(primary) => primary.reference.cdfs().clone(),
        None => Cdfs::new(header.quantization.base_index),
    };
    let inter = others.map(|(references, motion)| {
        let wanted = effort.references;
        InterContext::new(sequence, &header, references, wanted, motion, &original.luma, threads)
    });
    if let Some(inter) = &inter {
        header.global_motion = inter.camera;
    }
    let copies = repeats.map(|repeats| {
        let superblocks = (size.mi_rows.div_ceil(16), size.mi_cols.div_ceil(16));
        Copies { repeats, finished: Finished::new(superblocks, sequence.shifts(1)) }
    });
    let context = FrameContext {
        sequence,
        header: &header,
        source,
        cdfs: &cdfs,
        quality,
        inter: inter.as_ref(),
        copies: copies.as_ref(),
        jpeg_share: original.jpeg_share,
        progress: original.progress.as_ref(),
        effort,
    };
    let SearchedFrame { planes, grids, tiles } = search_frame(&context, threads);
    let weights = usual_weights(sequence, &header);
    let needs_samples = !sequence.info.still_picture;
    let level_changes = Grid::default();
    let mut filters = Filters {
        sequence,
        source,
        grids,
        weights,
        quality,
        effort,
        threads,
        needs_samples,
        level_changes,
    };
    let mut filtered_header = header.clone();
    let (chosen, planes) = filters.run(&mut filtered_header, context.cdfs, planes);
    let blocks = filters.grids.blocks;
    let context = FrameContext { header: &filtered_header, ..context };
    let written = threads.in_parallel(tiles, |tile| tile.write(&context, &chosen));
    header = filtered_header;
    let (tiles, tile_cdfs): (Vec<_>, Vec<_>) = written.into_iter().unzip();
    if !header.disable_frame_end_update_cdf {
        cdfs.clone_from(&tile_cdfs[header.tiles.context_update_tile]);
    }
    cdfs.reset_counters();

    if let Some(noise) = &quality.noise {
        header.film_grain = FilmGrain {
            seed: header.film_grain.seed,
            ..noise.missing_in(&planes, &original.picture)
        };
    }
    let previous = primary.map(|frame| &*frame.reference.header);
    let content = join_tiles(sequence, &mut header, previous, &tiles);
    let mut data = Vec::new();
    write_obu(ObuKind::Frame, &content, &mut data);
    let motion = Arc::new(FrameMotion::of_blocks(sequence, &header, &blocks));
    let StreamInfo { bit_depth, layout, color, .. } = sequence.info;
    let picture = Arc::new(Picture::from_planes(size, bit_depth, layout, color, planes));
    let ending = Ending { cdfs, segments: None }.into();
    (data, Reference { header: Arc::new(header), picture, motion, ending })
}

/// Puts the header and the tiles of a frame together. `previous` is the header of the primary
/// reference frame, if there is one.
fn join_tiles(
    sequence: &SequenceHeader,
    header: &mut FrameHeader,
    previous: Option<&FrameHeader>,
    tiles: &[Vec<u8>],
) -> Vec<u8> {
    let (last, others) = tiles.split_last().expect("a frame has tiles");
    let largest = others.iter().map(Vec::len).max();
    if let Some(largest) = largest {
        header.tiles.size_bytes = (largest - 1).max(1).ilog2() as usize / 8 + 1;
    }
    let mut writer = BitWriter::default();
    headers::write_frame(&mut writer, header, sequence, previous);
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
