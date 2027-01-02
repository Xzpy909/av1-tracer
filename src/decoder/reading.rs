//! Reading everything that the data of a frame says about its blocks.

use super::rows::Rows;
use crate::cdf::Cdfs;
use crate::draw::{DrawRows, Drawing};
use crate::error::{DecodeError, Result};
use crate::filter::band_offset;
use crate::frame::{Ending, FindTaker, Picture, Reference};
use crate::grid::Grid;
use crate::header::{FrameHeader, MotionKind, SequenceHeader};
use crate::motion::{FrameMotion, MotionField, SavingRules};
use crate::pool::{Queue, Shared};
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::sample::Sample;
use crate::tile::{FrameContext, Tile};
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
    rows: Arc<Rows>,
    data: Arc<[u8]>,
    places: Vec<Place>,
    /// The index of the next one that no thread has started yet.
    next: AtomicUsize,
    results: Shared<Results>,
    queue: Arc<Queue>,
}

/// What has been read so far, apart from the blocks.
#[derive(Default)]
struct Results {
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
        taker: Option<&FindTaker>,
    ) -> Result<Self> {
        let mut references = [const { None }; 8];
        let mut scales = [Scale::NONE; 8];
        let mut global_warps = [None; 8];
        let mut motion_field = None;
        if header.frame_type.has_references() {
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
            (sequence.superblock_size().ilog2(), band_offset(&header)),
            queue,
            taker,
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

    /// The height of the superblocks in units of 4 luma samples.
    pub fn superblock_size(&self) -> usize {
        self.sequence.superblock_size() / 4
    }

    /// Prepares to draw the rows of superblocks. Those of the frames before have to be passed on
    /// first, so without `is_open`, they wait for that.
    pub fn rows(self: &Arc<Self>, is_open: bool, queue: &Arc<Queue>) -> Arc<Rows> {
        let drawing = match self.sequence.info.bit_depth {
            8 => self.drawing::<u8>(queue),
            _ => self.drawing::<u16>(queue),
        };
        Arc::new(Rows::new(self.clone(), drawing, is_open))
    }

    fn drawing<T: Sample>(&self, queue: &Arc<Queue>) -> Arc<dyn DrawRows> {
        Arc::new(Drawing::<T>::new(
            (self.sequence.clone(), self.frame.header.clone()),
            self.references.each_ref().map(|r| r.as_ref().map(|r| r.picture.clone())),
            self.scales,
            self.global_warps,
            self.frame.picture.clone(),
            queue.clone(),
        ))
    }

    /// Reads all tiles, and passes on the rows of superblocks. Later frames can use this one then.
    pub fn read(
        self: &Arc<Self>,
        rows: &Arc<Rows>,
        data: &PacketData,
        places: Vec<Place>,
        queue: &Arc<Queue>,
    ) -> Result<()> {
        let header = &self.frame.header;
        // Other threads can help with the motion, unless they would have to wait for it.
        let field = self.motion_field.clone().filter(|field| field.is_ready());
        if let Some(field) = field.filter(|_| queue.threads() > 1) {
            queue.add_urgent(Box::new(move |_| field.complete()));
        }
        let final_cdfs = match queue.threads().min(places.len()) {
            0 | 1 => self.read_tiles(rows, data.bytes(), places, queue)?,
            threads => {
                let reading = Reading {
                    setup: self.clone(),
                    rows: rows.clone(),
                    data: data.to_shared(),
                    places,
                    next: AtomicUsize::new(0),
                    results: Shared::default(),
                    queue: queue.clone(),
                };
                Arc::new(reading).run(threads)?
            }
        };
        let mut cdfs = match final_cdfs {
            Some(cdfs) if !header.disable_frame_end_update_cdf => *cdfs,
            _ => self.cdfs().into_owned(),
        };
        cdfs.reset_counters();
        let segmentation = &header.segmentation;
        let segments = match segmentation.enabled && !segmentation.update_map {
            true => self.previous_segments().cloned(),
            false => rows.take_segments(),
        };
        self.frame.ending.get_or_init(|| Ending { cdfs, segments });
        Ok(())
    }

    /// Reads tiles one after the other. Gives the probabilities to keep if one of them has these.
    fn read_tiles(
        &self,
        rows: &Rows,
        data: &[u8],
        places: Vec<Place>,
        queue: &Queue,
    ) -> Result<Option<Box<Cdfs>>> {
        let cdfs = self.cdfs();
        let context = self.context(&cdfs);
        let mut final_cdfs = None;
        for place in places {
            let tile = Tile::new(&context, place.rows, place.columns, &data[place.bytes], queue);
            let cdfs = tile.decode(|plan| {
                rows.add(plan);
            })?;
            if place.number == self.frame.header.tiles.context_update_tile {
                final_cdfs = Some(cdfs);
            }
        }
        Ok(final_cdfs)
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
        }
    }
}

impl Reading {
    /// Reads all tiles together with other threads. Gives the probabilities to keep if one of them has
    /// these.
    fn run(self: Arc<Self>, threads: usize) -> Result<Option<Box<Cdfs>>> {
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
                None => Ok(results.final_cdfs.take()),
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
        let cdfs = self.setup.cdfs();
        let context = self.setup.context(&cdfs);
        loop {
            let index = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(place) = self.places.get(index) else { return };
            // The tiles start in their order, so the error is always that of the first damaged one.
            let mut is_needed = true;
            self.results.change(|results| is_needed = results.error.is_none());
            let result = is_needed.then(|| {
                let (rows, columns) = (place.rows.clone(), place.columns.clone());
                let data = &self.data[place.bytes.clone()];
                let tile = Tile::new(&context, rows, columns, data, &self.queue);
                tile.decode(|plan| {
                    // The other tiles should catch up first if this one is ahead.
                    if !self.rows.add(plan) {
                        self.queue.help_if_busy();
                    }
                })
            });
            self.results.change(|results| {
                results.count += 1;
                match result {
                    Some(Ok(cdfs)) => {
                        if place.number == context.header.tiles.context_update_tile {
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
