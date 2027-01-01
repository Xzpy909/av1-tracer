//! Reading everything that the data of a frame says about its blocks.

use crate::block::BlockInfo;
use crate::cdf::Cdfs;
use crate::draw::Drawing;
use crate::error::{DecodeError, Result};
use crate::frame::{Ending, Picture, Reference};
use crate::grid::Grid;
use crate::header::{FrameHeader, MotionKind, SequenceHeader};
use crate::motion::{FrameMotion, MotionField, SavingRules};
use crate::pool::{Queue, Shared};
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::tile::{Decoded, FrameContext, Tile};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

/// The data of a packet. Other threads need a copy of it.
pub(super) enum PacketData<'a> {
    Borrowed(&'a [u8]),
    Shared(Arc<[u8]>),
}

impl PacketData<'_> {
    pub fn bytes(&self) -> &[u8] {
        match self {
            PacketData::Borrowed(data) => data,
            PacketData::Shared(data) => data,
        }
    }

    pub fn to_shared(&self) -> Arc<[u8]> {
        match self {
            PacketData::Borrowed(data) => Arc::from(*data),
            PacketData::Shared(data) => data.clone(),
        }
    }
}

/// Where a tile is, in the frame and in the data of the packet.
pub(super) struct Place {
    pub number: usize,
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub bytes: Range<usize>,
}

/// What is known about a frame before its tiles are read.
pub(super) struct Setup {
    sequence: Arc<SequenceHeader>,
    /// The frame for later ones.
    pub frame: Arc<Reference>,
    /// The frames that this one refers to, by their numbers. The first is not used.
    references: [Option<Arc<Reference>>; 8],
    scales: [Scale; 8],
    global_warps: [Option<Warp>; 8],
    motion_field: Option<Arc<MotionField>>,
    saving_rules: SavingRules,
}

/// The tiles of a frame that several threads read at the same time.
struct Reading {
    setup: Arc<Setup>,
    data: Arc<[u8]>,
    places: Vec<Place>,
    /// The index of the next one that no thread has started yet.
    next: AtomicUsize,
    results: Shared<Results>,
    queue: Arc<Queue>,
}

/// What has been read so far.
#[derive(Default)]
struct Results {
    decoded: Option<Decoded>,
    final_cdfs: Option<Box<Cdfs>>,
    /// How many tiles are done.
    count: usize,
    /// What is wrong with the first damaged tile, and its index.
    error: Option<(usize, DecodeError)>,
}

impl Setup {
    /// Collects what is needed from earlier frames.
    pub fn new(
        sequence: Arc<SequenceHeader>,
        header: FrameHeader,
        slots: &[Option<Arc<Reference>>; 8],
        queue: &Arc<Queue>,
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
                let field = MotionField::new(&sequence, &header, &references);
                motion_field = Some(Arc::new(field));
            }
        }
        let info = &sequence.info;
        let picture = Picture::new(
            header.size,
            info.bit_depth,
            info.layout,
            info.color,
            sequence.superblock_size().ilog2(),
            queue,
        );
        let saving_rules = SavingRules::new(&sequence, &header);
        let frame = Arc::new(Reference {
            motion: Arc::new(FrameMotion::new(&header, Some(queue.clone()))),
            header: Arc::new(header),
            picture: Arc::new(picture),
            ending: OnceLock::new(),
        });
        Ok(Setup { sequence, frame, references, scales, global_warps, motion_field, saving_rules })
    }

    /// The frame that the probabilities and most settings are taken from.
    fn primary(&self) -> Option<&Reference> {
        self.references[self.frame.header.primary_ref? + 1].as_deref()
    }

    /// Whether the tiles can be read now. They may still have to wait for the motion of earlier
    /// frames, if these are being read at the same time.
    pub fn is_ready(&self) -> bool {
        self.primary().is_none_or(|frame| frame.ending.get().is_some())
    }

    /// The probabilities for the start of each tile.
    fn cdfs(&self) -> Cow<'_, Cdfs> {
        match self.primary() {
            Some(frame) => Cow::Borrowed(frame.cdfs()),
            None => Cow::Owned(Cdfs::new(self.frame.header.quantization.base_index)),
        }
    }

    /// The segments of the blocks in the frame that most settings are taken from. All are zero
    /// if there are none.
    fn previous_segments(&self) -> Option<&Grid<u8>> {
        let header = &self.frame.header;
        let frame = self.primary().filter(|_| header.segmentation.enabled)?;
        let (size, source) = (&header.size, &frame.header.size);
        let has_same_size = (source.mi_rows, source.mi_cols) == (size.mi_rows, size.mi_cols);
        frame.ending.get()?.segments.as_ref().filter(|_| has_same_size)
    }

    /// The segments of the blocks in this frame, for later frames.
    fn segments(&self, blocks: &Grid<BlockInfo>) -> Option<Grid<u8>> {
        let header = &self.frame.header;
        if !header.segmentation.enabled {
            return None;
        }
        if !header.segmentation.update_map {
            return self.previous_segments().cloned();
        }
        let (rows, columns) = (0..header.size.mi_rows, 0..header.size.mi_cols);
        let mut segments = Grid::new(rows.clone(), columns.clone(), 0);
        for row in rows {
            let output = segments.row_mut(row, columns.clone());
            for (segment, block) in output.iter_mut().zip(blocks.row(row, columns.clone())) {
                *segment = block.segment_id;
            }
        }
        Some(segments)
    }

    /// Reads all tiles. Later frames can use this one then, and it can be drawn.
    pub fn read(
        self: &Arc<Self>,
        data: &PacketData,
        places: Vec<Place>,
        queue: &Arc<Queue>,
    ) -> Result<Decoded> {
        let header = &self.frame.header;
        // Other threads can help with the motion, unless they would have to wait for it.
        let field = self.motion_field.clone().filter(|field| field.is_ready());
        if let Some(field) = field.filter(|_| queue.threads() > 1) {
            queue.add_urgent(Box::new(move |_| field.complete()));
        }
        let decoded = Decoded::new(&self.sequence, header, queue);
        let (mut decoded, final_cdfs) = match queue.threads().min(places.len()) {
            0 | 1 => self.read_tiles(data.bytes(), places, decoded, queue)?,
            threads => {
                let reading = Reading {
                    setup: self.clone(),
                    data: data.to_shared(),
                    places,
                    next: AtomicUsize::new(0),
                    results: Shared::new(Results { decoded: Some(decoded), ..Results::default() }),
                    queue: queue.clone(),
                };
                Arc::new(reading).run(threads)?
            }
        };
        let motion = std::mem::take(&mut decoded.motion);
        self.frame.motion.add_rows(&motion, 0..motion.rows().end);
        let mut cdfs = match final_cdfs {
            Some(cdfs) if !header.disable_frame_end_update_cdf => *cdfs,
            _ => self.cdfs().into_owned(),
        };
        cdfs.reset_counters();
        let segments = self.segments(&decoded.blocks);
        self.frame.ending.get_or_init(|| Ending { cdfs, segments });
        Ok(decoded)
    }

    /// Reads tiles one after the other. Gives what they say, and the probabilities to keep if one of
    /// them has these.
    fn read_tiles(
        &self,
        data: &[u8],
        places: Vec<Place>,
        mut decoded: Decoded,
        queue: &Queue,
    ) -> Result<(Decoded, Option<Box<Cdfs>>)> {
        let cdfs = self.cdfs();
        let context = self.context(&cdfs);
        let mut final_cdfs = None;
        for Place { number, rows, columns, bytes } in places {
            let tile = Tile::new(&context, rows, columns, &data[bytes], &mut decoded, queue);
            let cdfs = tile.decode()?;
            if number == self.frame.header.tiles.context_update_tile {
                final_cdfs = Some(cdfs);
            }
        }
        Ok((decoded, final_cdfs))
    }

    /// What the tiles need.
    fn context<'a>(&'a self, cdfs: &'a Cdfs) -> FrameContext<'a> {
        FrameContext {
            sequence: &self.sequence,
            header: &self.frame.header,
            cdfs,
            previous_segments: self.previous_segments(),
            scales: self.scales,
            motion_field: self.motion_field.as_deref(),
            saving_rules: &self.saving_rules,
            saved_motion: &self.frame.motion,
        }
    }

    /// Starts to make the samples. This has to happen in the order of the frames.
    pub fn draw(&self, decoded: Decoded, queue: &Arc<Queue>) {
        let start = match self.sequence.info.bit_depth {
            8 => Drawing::<u8>::start,
            _ => Drawing::<u16>::start,
        };
        start(
            self.sequence.clone(),
            self.frame.header.clone(),
            self.references.each_ref().map(|r| r.as_ref().map(|r| r.picture.clone())),
            self.scales,
            self.global_warps,
            decoded,
            self.frame.picture.clone(),
            queue,
        );
    }
}

impl Reading {
    /// Reads all tiles together with other threads. Gives what they say, and the probabilities to
    /// keep if one of them has these.
    fn run(self: Arc<Self>, threads: usize) -> Result<(Decoded, Option<Box<Cdfs>>)> {
        for _ in 1..threads {
            let reading = self.clone();
            self.queue.add_urgent(Box::new(move |_| reading.work()));
        }
        self.work();
        self.results.wait_for(|results| {
            if results.count < self.places.len() {
                return None;
            }
            Some(match results.error.take() {
                Some((_, error)) => Err(error),
                None => Ok((results.decoded.take()?, results.final_cdfs.take())),
            })
        })
    }

    /// Reads tiles until there are none left to start.
    fn work(&self) {
        /// Lets the others know if this thread panics, so that they do not wait forever.
        struct Guard<'a>(&'a Reading);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.results.fail();
                }
            }
        }
        let _guard = Guard(self);
        let setup = &*self.setup;
        let header = &setup.frame.header;
        let cdfs = setup.cdfs();
        let context = setup.context(&cdfs);
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(place) = self.places.get(index) else { return };
            // The tiles start in their order, so the error is always that of the first damaged one.
            let mut is_needed = true;
            self.results.change(|results| is_needed = results.error.is_none());
            let result = is_needed.then(|| {
                let (rows, columns) = (place.rows.clone(), place.columns.clone());
                let data = &self.data[place.bytes.clone()];
                let (sequence, queue) = (&setup.sequence, &self.queue);
                let mut output =
                    Decoded::for_tile(sequence, header, rows.clone(), columns.clone(), queue);
                let tile = Tile::new(&context, rows, columns, data, &mut output, queue);
                tile.decode().map(|cdfs| (output, cdfs))
            });
            self.results.change(|results| {
                results.count += 1;
                match result {
                    Some(Ok((output, cdfs))) => {
                        if let Some(decoded) = &mut results.decoded {
                            decoded.add_tile(&setup.sequence, output, &self.queue);
                        }
                        if place.number == header.tiles.context_update_tile {
                            results.final_cdfs = Some(cdfs);
                        }
                    }
                    Some(Err(error)) if results.error.as_ref().is_none_or(|e| index < e.0) => {
                        results.error = Some((index, error));
                    }
                    _ => {}
                }
            });
        }
    }
}
