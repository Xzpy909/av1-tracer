//! Puts the parts together: takes packets and gives frames.

use crate::bits::BitReader;
use crate::block::BlockInfo;
use crate::cdf::Cdfs;
use crate::draw::Drawing;
use crate::error::{DecodeError, Result};
use crate::frame::{Frame, Picture, Reference};
use crate::grain::add_grain;
use crate::grid::Grid;
use crate::header::{
    FilmGrain, FrameHeader, FrameType, MotionKind, OperatingPoint, ParsedHeader, References,
    SequenceHeader, StreamInfo,
};
use crate::motion::{project_motion, save_motion, SavedMotion};
use crate::obu::{read_obu, Obu, ObuKind};
use crate::pool::{Pool, Queue};
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::tile::{Decoded, FrameContext, Tile};
use std::sync::Arc;

/// All eight slots for reference frames.
const ALL_SLOTS: u8 = 0xff;

/// Decodes AV1 video.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file. After an
/// error, go on with the next packet. Frames that need the damaged part give errors too, but
/// from the next key frame on everything is fine again.
pub struct Decoder {
    film_grain: bool,
    max_samples: usize,
    /// Whether each packet is an image of an AVIF file. Then only its last frame counts.
    is_image: bool,
    /// Which of the operating points to decode.
    operating_point: usize,
    /// The spatial layer to give out, instead of the highest one.
    spatial_layer: Option<u8>,
    sequence: Option<Arc<SequenceHeader>>,
    references: [Option<Arc<Reference>>; 8],
    /// A frame of which some tiles are still missing.
    current: Option<Current>,
    /// The slots that cannot be used any more if there is an error now, with one bit for each.
    at_risk: u8,
    /// The frames to give out for this packet.
    shown: Vec<Shown>,
    /// How many of them belong to earlier temporal units.
    shown_before: usize,
    /// The number of luma samples in all of them.
    shown_samples: usize,
    /// How many frames this packet had until now.
    frame_count: usize,
    pool: Arc<Pool>,
}

/// A frame to give out.
struct Shown {
    picture: Arc<Picture>,
    grain: FilmGrain,
}

/// A frame that is being decoded.
struct Current {
    setup: Setup,
    spatial_id: u8,
    /// The probabilities to keep.
    final_cdfs: Option<Box<Cdfs>>,
    decoded: Option<Decoded>,
    next_tile: usize,
}

/// What is known about a frame before its tiles are decoded.
struct Setup {
    sequence: Arc<SequenceHeader>,
    header: Arc<FrameHeader>,
    /// The probabilities for the start of each tile.
    cdfs: Cdfs,
    /// The frames that this one refers to, by their numbers. The first is not used.
    references: [Option<Arc<Reference>>; 8],
    scales: [Scale; 8],
    global_warps: [Option<Warp>; 8],
    motion_field: Option<Grid<SavedMotion>>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Decoder {
            film_grain: true,
            max_samples: 16384 * 16384,
            is_image: false,
            operating_point: 0,
            spatial_layer: None,
            sequence: None,
            references: Default::default(),
            current: None,
            at_risk: ALL_SLOTS,
            shown: Vec::new(),
            shown_before: 0,
            shown_samples: 0,
            frame_count: 0,
            pool: Arc::new(Pool::new(default_threads())),
        }
    }

    /// Whether to add film grain to the frames, if the video has some. This is on by default.
    ///
    /// Without it, frames look smoother than they should, but decoding is a bit faster.
    pub fn set_film_grain(&mut self, film_grain: bool) {
        self.film_grain = film_grain;
    }

    /// The largest number of threads to use, by default one per CPU core. The result does not
    /// depend on it. Use 1 if the program already decodes several videos at once.
    ///
    /// Set this before the first packet.
    pub fn set_threads(&mut self, threads: usize) {
        self.pool = Arc::new(Pool::new(threads));
    }

    /// Uses the threads of another decoder.
    pub(crate) fn set_pool(&mut self, pool: Arc<Pool>) {
        self.pool = pool;
    }

    /// Frames with more luma samples than this give an error, and so do packets whose frames have
    /// more than eight times as many together. The default is 16384 * 16384.
    ///
    /// A few bytes are enough to ask for a very large frame, so this keeps damaged files from
    /// using up the memory.
    pub fn set_max_samples(&mut self, max_samples: usize) {
        self.max_samples = max_samples;
    }

    /// Prepares the decoder for the images of an AVIF file, where each packet gives one frame at
    /// most. This also chooses which layers to decode, and which one of them to give out.
    pub(crate) fn set_image(&mut self, operating_point: usize, spatial_layer: Option<u8>) {
        self.is_image = true;
        self.operating_point = operating_point;
        self.spatial_layer = spatial_layer;
    }

    /// Decodes a packet of a video, which is called a temporal unit. Usually this gives one
    /// frame.
    ///
    /// With several threads, the frame may still be in the works, but errors are always found
    /// here. Looking at the samples waits for them. It is fastest to decode a few more packets
    /// before that, so that the threads always have enough to do.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        self.at_risk = ALL_SLOTS;
        (self.shown_before, self.shown_samples, self.frame_count) = (0, 0, 0);
        let result = self.decode_unit(data);
        let shown = std::mem::take(&mut self.shown);
        if let Err(error) = result {
            // Later frames expect something else in these slots.
            self.current = None;
            for (i, slot) in self.references.iter_mut().enumerate() {
                if self.at_risk >> i & 1 == 1 {
                    *slot = None;
                }
            }
            return Err(error);
        }
        let finish = |Shown { picture, grain }| {
            let has_grain = self.film_grain && grain.apply;
            let picture = match has_grain {
                true => add_grain(&picture, &grain, &self.pool),
                false => picture,
            };
            Frame { picture }
        };
        let frames = shown.into_iter().map(finish).collect();
        self.pool.catch_up();
        Ok(frames)
    }

    fn decode_unit(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let (obu, rest) = read_obu(data)?;
            data = rest;
            if self.is_wanted(&obu) {
                self.decode_obu(&obu)?;
            }
        }
        self.check_complete()
    }

    /// Frames never go on in the next temporal unit.
    fn check_complete(&self) -> Result<()> {
        match self.current {
            Some(_) => Err(DecodeError::Invalid("some tiles of a frame are missing")),
            None => Ok(()),
        }
    }

    /// Videos can have layers for different sizes and frame rates. An operating point tells which
    /// of them to decode. The first one has the best quality.
    fn operating_point(&self) -> Option<&OperatingPoint> {
        self.sequence.as_ref()?.operating_points.get(self.operating_point)
    }

    fn is_wanted(&self, obu: &Obu) -> bool {
        let is_general = matches!(obu.kind, ObuKind::SequenceHeader | ObuKind::TemporalDelimiter);
        let is_included = |point: &OperatingPoint| point.contains(obu.temporal_id, obu.spatial_id);
        is_general || !obu.has_layers || self.operating_point().map_or(true, is_included)
    }

    fn decode_obu(&mut self, obu: &Obu) -> Result<()> {
        match obu.kind {
            ObuKind::SequenceHeader => {
                let sequence = SequenceHeader::parse(obu.payload)?;
                if self.operating_point >= sequence.operating_points.len() {
                    return Err(DecodeError::Invalid("the operating point does not exist"));
                }
                if self.sequence.as_deref() != Some(&sequence) {
                    self.sequence = Some(Arc::new(sequence));
                    self.references = Default::default();
                }
            }
            ObuKind::TemporalDelimiter => {
                self.check_complete()?;
                self.shown_before = self.shown.len();
            }
            ObuKind::FrameHeader | ObuKind::RedundantFrameHeader | ObuKind::Frame => {
                if self.current.is_some() {
                    // A copy of the header
                    return Ok(());
                }
                let mut r = BitReader::new(obu.payload);
                self.start_frame(&mut r, obu)?;
                if obu.kind == ObuKind::Frame {
                    r.align();
                    self.decode_tiles(r.remaining_bytes())?;
                }
            }
            ObuKind::TileGroup => self.decode_tiles(obu.payload)?,
            ObuKind::TileList => {
                return Err(DecodeError::Unsupported("large scale tile decoding"));
            }
            ObuKind::Other => {}
        }
        Ok(())
    }

    /// Reads the header of a frame.
    fn start_frame(&mut self, r: &mut BitReader, obu: &Obu) -> Result<()> {
        /// An image can have some hidden frames and layers. A file with more of them would only
        /// take a lot of time.
        const MAX_IMAGE_FRAMES: usize = 64;
        self.frame_count += 1;
        if self.is_image && self.frame_count > MAX_IMAGE_FRAMES {
            return Err(DecodeError::Unsupported("images made of so many frames"));
        }
        let sequence = self.sequence.clone();
        let sequence = sequence.ok_or(DecodeError::Invalid("there is no sequence header"))?;
        let references: References =
            std::array::from_fn(|i| self.references[i].as_ref().map(|r| &*r.header));
        let layers = (obu.temporal_id, obu.spatial_id);
        let mut refresh = ALL_SLOTS;
        let header = FrameHeader::parse(r, &sequence, &references, layers, &mut refresh);
        if header == Err(DecodeError::MissingReference) {
            self.at_risk = refresh;
        }
        let header = match header? {
            ParsedHeader::New(header) => *header,
            ParsedHeader::ShowExisting(slot) => return self.show_again(slot, obu.spatial_id),
        };
        // A key frame that is shown later replaces all others at that time.
        self.at_risk = if header.frame_type == FrameType::Key { ALL_SLOTS } else { refresh };
        if header.size.upscaled_width.saturating_mul(header.size.height) > self.max_samples {
            return Err(DecodeError::Unsupported("the frame is larger than allowed"));
        }
        let setup = Setup::new(sequence, header, &self.references)?;
        self.current = Some(Current {
            setup,
            spatial_id: obu.spatial_id,
            final_cdfs: None,
            decoded: None,
            next_tile: 0,
        });
        Ok(())
    }

    /// Shows a frame that was decoded earlier.
    fn show_again(&mut self, slot: usize, spatial_id: u8) -> Result<()> {
        let Some(reference) = self.references[slot].clone() else {
            self.at_risk = 0;
            return Err(DecodeError::MissingReference);
        };
        self.show(&reference, spatial_id)?;
        if reference.header.frame_type == FrameType::Key {
            self.references = std::array::from_fn(|_| Some(reference.clone()));
        }
        Ok(())
    }

    fn show(&mut self, reference: &Reference, spatial_id: u8) -> Result<()> {
        // Tiny frames take some memory too.
        let samples = |picture: &Picture| (picture.size.width * picture.size.height).max(4096);
        if self.spatial_layer.is_some_and(|layer| layer != spatial_id) {
            return Ok(());
        }
        if self.is_image {
            self.shown.clear();
            self.shown_samples = 0;
        } else if self.operating_point().and_then(|p| p.highest_spatial_layer()) > Some(0) {
            // Only the largest version of each frame counts, and that is the last one.
            for shown in self.shown.drain(self.shown_before..) {
                self.shown_samples -= samples(&shown.picture);
            }
        }
        let (picture, grain) = (reference.picture.clone(), reference.header.film_grain);
        self.shown_samples += samples(&picture);
        if self.shown_samples / 8 > self.max_samples.max(4096) {
            return Err(DecodeError::Unsupported("so many frames in one packet"));
        }
        self.shown.push(Shown { picture, grain });
        Ok(())
    }

    /// Decodes the tiles of a tile group, and finishes the frame if they are the last ones.
    fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let current = self.current.as_mut();
        let current = current.ok_or(DecodeError::Invalid("tiles without a frame header"))?;
        current.decode_tiles(data, self.pool.queue())?;
        if current.next_tile == current.setup.header.tiles.count() {
            if let Some(current) = self.current.take() {
                self.finish_frame(current)?;
            }
        }
        Ok(())
    }

    fn finish_frame(&mut self, current: Current) -> Result<()> {
        let Some(decoded) = current.decoded else { return Ok(()) };
        let spatial_id = current.spatial_id;
        let segments = current.setup.segments(&decoded.blocks);
        let Setup { sequence, header, cdfs, references, scales, global_warps, .. } = current.setup;
        let mut cdfs = match current.final_cdfs {
            Some(cdfs) if !header.disable_frame_end_update_cdf => *cdfs,
            _ => cdfs,
        };
        cdfs.reset_counters();
        let motion = save_motion(&sequence, &header, &decoded.blocks);
        let info = &sequence.info;
        let picture = Arc::new(Picture::new(
            header.size,
            info.bit_depth,
            info.layout,
            info.color,
            sequence.superblock_size().ilog2(),
            self.pool.queue(),
        ));
        let references = references.map(|r| r.map(|r| r.picture.clone()));
        let (drawing, plans) = Drawing::new(
            sequence,
            header.clone(),
            references,
            scales,
            global_warps,
            decoded,
            picture.clone(),
            self.pool.queue().clone(),
        );
        drawing.start(plans, &self.pool);
        self.pool.catch_up();
        let reference = Arc::new(Reference { header, picture, cdfs, segments, motion });
        if reference.header.show_frame {
            self.show(&reference, spatial_id)?;
        }
        for (i, slot) in self.references.iter_mut().enumerate() {
            if reference.header.refresh >> i & 1 == 1 {
                *slot = Some(reference.clone());
            }
        }
        self.at_risk = ALL_SLOTS;
        Ok(())
    }
}

impl Setup {
    /// Collects what is needed from earlier frames.
    fn new(
        sequence: Arc<SequenceHeader>,
        header: FrameHeader,
        slots: &[Option<Arc<Reference>>; 8],
    ) -> Result<Self> {
        let mut references = [const { None }; 8];
        let mut scales = [Scale::NONE; 8];
        let mut global_warps = [None; 8];
        let mut motion_field = None;
        if !header.frame_type.is_intra() {
            for (i, &slot) in header.ref_slots.iter().enumerate() {
                let frame = i + 1;
                let reference = slots[usize::from(slot)].as_ref();
                let reference = reference.ok_or(DecodeError::MissingReference)?;
                references[frame] = Some(reference.clone());
                let (size, source) = (&header.size, &reference.header.size);
                scales[frame] =
                    Scale::new((size.width, size.height), (source.upscaled_width, source.height))
                        .ok_or(DecodeError::Invalid("a reference frame has a different size"))?;
                let motion = &header.global_motion[frame];
                if motion.kind > MotionKind::Translation {
                    global_warps[frame] = Warp::new(motion.params);
                }
            }
            if header.ref_frame_mvs {
                let references = references.each_ref().map(|r| r.as_deref());
                motion_field = Some(project_motion(&sequence, &header, &references));
            }
        }
        let cdfs = match header.primary_ref {
            None => Cdfs::new(header.quantization.base_index),
            Some(primary) => {
                let reference = slots[usize::from(header.ref_slots[primary])].as_ref();
                reference.ok_or(DecodeError::MissingReference)?.cdfs.clone()
            }
        };
        let header = Arc::new(header);
        Ok(Setup { sequence, header, cdfs, references, scales, global_warps, motion_field })
    }

    /// What the tiles need.
    fn context(&self) -> FrameContext<'_> {
        FrameContext {
            sequence: &self.sequence,
            header: &self.header,
            cdfs: &self.cdfs,
            previous_segments: self.previous_segments(),
            scales: self.scales,
            motion_field: self.motion_field.as_ref(),
        }
    }

    /// The segments of the blocks in the frame that most settings are taken from. All are zero
    /// if there are none.
    fn previous_segments(&self) -> Option<&Grid<u8>> {
        let size = &self.header.size;
        let reference = self.references[self.header.primary_ref? + 1].as_ref()?;
        let source = &reference.header.size;
        let has_same_size = (source.mi_rows, source.mi_cols) == (size.mi_rows, size.mi_cols);
        reference.segments.as_ref().filter(|_| self.header.segmentation.enabled && has_same_size)
    }

    /// The segments of the blocks in this frame, for later frames.
    fn segments(&self, blocks: &Grid<BlockInfo>) -> Option<Grid<u8>> {
        if !self.header.segmentation.enabled {
            return None;
        }
        if !self.header.segmentation.update_map {
            return self.previous_segments().cloned();
        }
        let (rows, columns) = (0..self.header.size.mi_rows, 0..self.header.size.mi_cols);
        let mut segments = Grid::new(rows.clone(), columns.clone(), 0);
        for row in rows {
            let output = segments.row_mut(row, columns.clone());
            for (segment, block) in output.iter_mut().zip(blocks.row(row, columns.clone())) {
                *segment = block.segment_id;
            }
        }
        Some(segments)
    }
}

impl Current {
    fn decode_tiles(&mut self, data: &[u8], queue: &Queue) -> Result<()> {
        let header = &self.setup.header;
        let tiles = &header.tiles;
        let mut r = BitReader::new(data);
        let (mut first, mut last) = (0, tiles.count() - 1);
        if tiles.count() > 1 && r.flag()? {
            let bits = tiles.columns_log2 + tiles.rows_log2;
            first = r.bits(bits)? as usize;
            last = r.bits(bits)? as usize;
        }
        r.align();
        if first != self.next_tile || last < first || last >= tiles.count() {
            return Err(DecodeError::Invalid("tiles are out of order"));
        }
        let mut data = r.remaining_bytes();
        let context = self.setup.context();
        for number in first..=last {
            let mut size = data.len();
            if number < last {
                let (head, rest) = data
                    .split_at_checked(tiles.size_bytes)
                    .ok_or(DecodeError::Invalid("a tile is cut off"))?;
                size = head.iter().rev().fold(0, |size, &byte| size << 8 | usize::from(byte)) + 1;
                data = rest;
            }
            if size > data.len() || size == 0 {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let (tile, rest) = data.split_at(size);
            data = rest;
            let (row, column) = (number / tiles.columns(), number % tiles.columns());
            let rows = tiles.row_starts[row]..tiles.row_starts[row + 1];
            let columns = tiles.column_starts[column]..tiles.column_starts[column + 1];
            let decoded =
                self.decoded.get_or_insert_with(|| Decoded::new(context.sequence, header, queue));
            let cdfs = Tile::new(&context, rows, columns, tile, decoded, queue).decode()?;
            if number == tiles.context_update_tile {
                self.final_cdfs = Some(cdfs);
            }
        }
        self.next_tile = last + 1;
        Ok(())
    }
}

/// One thread for each CPU core.
pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |count| count.get())
}

/// Reads what the start of a stream says about the whole video.
pub fn read_info(mut data: &[u8]) -> Result<StreamInfo, DecodeError> {
    while !data.is_empty() {
        let (obu, rest) = read_obu(data)?;
        data = rest;
        if obu.kind == ObuKind::SequenceHeader {
            return Ok(SequenceHeader::parse(obu.payload)?.info);
        }
    }
    Err(DecodeError::Invalid("there is no sequence header"))
}
