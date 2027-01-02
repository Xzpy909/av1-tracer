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
use crate::pool::{lock, Queue};
use crate::predict::inter::Scale;
use crate::predict::warp::Warp;
use crate::sample::Sample;
use crate::tile::{FrameContext, Tile};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock};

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

/// The tiles of a frame, which several threads can read at the same time.
///
/// After each row of superblocks, a thread goes on with the tile that is most behind. So all tiles end at
/// nearly the same time, and each row gets complete soon.
struct Tiles {
    places: Vec<Place>,
    /// How many rows of tiles are read at the same time, so that there are enough for all threads.
    /// The others have to wait.
    rows: usize,
    progress: Mutex<Progress>,
}

/// What has been read so far, apart from the blocks.
#[derive(Default)]
struct Progress {
    /// The index of the first tile that no thread has started yet
    next: usize,
    /// The others that are not complete, unless a thread is reading them
    waiting: Vec<(usize, Tile)>,
    /// How many threads are reading one
    readers: usize,
    final_cdfs: Option<Box<Cdfs>>,
    /// What is wrong with the first damaged tile, and its index.
    error: Option<(usize, DecodeError)>,
    /// Whether a thread has panicked.
    has_failed: bool,
}

/// What other threads need to help with the tiles of a frame.
struct Reading {
    setup: Arc<Setup>,
    rows: Arc<Rows>,
    data: Arc<[u8]>,
    tiles: Tiles,
    queue: Arc<Queue>,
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
        let mut picture = Picture::new(
            header.size,
            info.bit_depth,
            info.layout,
            info.color,
            (sequence.superblock_size().ilog2(), band_offset(&header)),
            queue,
            taker,
        );
        if header.intrabc {
            // Later blocks copy parts of it.
            picture.keep(queue);
        }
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
        let threads = queue.threads().min(places.len());
        let tiles = Tiles {
            rows: threads.div_ceil(header.tiles.columns()),
            places,
            progress: Mutex::default(),
        };
        let final_cdfs = if threads > 1 {
            let (setup, rows) = (self.clone(), rows.clone());
            let data = data.to_shared();
            Arc::new(Reading { setup, rows, data, tiles, queue: queue.clone() }).run(threads)?
        } else {
            let cdfs = self.cdfs();
            tiles.read(&self.context(&cdfs), data.bytes(), rows, queue);
            tiles.finish(queue)?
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

impl Tiles {
    /// Reads rows of superblocks as long as there is a tile that no other thread is reading.
    fn read(&self, context: &FrameContext, data: &[u8], rows: &Rows, queue: &Queue) {
        while let Some((index, tile)) = self.take(context.header.tiles.columns()) {
            let place = &self.places[index];
            let data = &data[place.bytes.clone()];
            let mut tile = tile.unwrap_or_else(|| {
                Tile::new(context, place.rows.clone(), place.columns.clone(), data)
            });
            let result = tile.read_row(context, data, queue.plan());
            let result = result.map(|plan| rows.add(plan));
            let is_ahead = matches!(result, Ok(false));
            let mut progress = lock(&self.progress);
            progress.readers -= 1;
            match result {
                Ok(_) if tile.progress() < 1.0 => progress.waiting.push((index, tile)),
                Ok(_) if place.number == context.header.tiles.context_update_tile => {
                    progress.final_cdfs = Some(tile.into_cdfs());
                }
                Err(error) if progress.error.as_ref().is_none_or(|e| index < e.0) => {
                    progress.error = Some((index, error));
                }
                _ => {}
            }
            drop(progress);
            if is_ahead {
                // The other tiles should catch up first.
                queue.help_if_busy();
            }
        }
    }

    /// Takes the tile that is most behind, and what is known from its rows before. There is none if
    /// other threads are reading all that are left.
    fn take(&self, columns: usize) -> Option<(usize, Option<Tile>)> {
        let mut progress = lock(&self.progress);
        let Progress { next, waiting, readers, error, .. } = &mut *progress;
        if let Some((damaged, _)) = error {
            // Only an earlier tile can still change the result. All of them have started.
            waiting.retain(|(index, _)| index < damaged);
            *next = self.places.len();
        }
        // The last rows of tiles are read at the same time. So are the ones before them, and so on.
        let order = |index: usize, progress: f32| {
            let rows_behind = (self.places.len() - 1 - index) / columns;
            (Reverse(rows_behind / self.rows), progress, index)
        };
        let started = waiting.iter().enumerate();
        let started = started.map(|(i, (index, tile))| (order(*index, tile.progress()), Some(i)));
        let new = (*next < self.places.len()).then(|| (order(*next, 0.0), None));
        let first = started.chain(new).min_by(|a, b| a.partial_cmp(b).expect("no order is NaN"))?;
        *readers += 1;
        Some(match first.1 {
            Some(i) => {
                let (index, tile) = waiting.swap_remove(i);
                (index, Some(tile))
            }
            None => {
                *next += 1;
                (*next - 1, None)
            }
        })
    }

    /// Waits for all tiles. Gives the probabilities to keep if one of them has these.
    fn finish(&self, queue: &Queue) -> Result<Option<Box<Cdfs>>> {
        queue.draw_until(|| lock(&self.progress).is_complete(self.places.len()));
        let mut progress = lock(&self.progress);
        assert!(!progress.has_failed, "another thread has panicked");
        match progress.error.take() {
            Some((_, error)) => Err(error),
            None => Ok(progress.final_cdfs.take()),
        }
    }
}

impl Progress {
    /// Whether nothing can change any longer. `count` is the number of tiles.
    fn is_complete(&self, count: usize) -> bool {
        let is_read = self.next == count && self.waiting.is_empty() && self.readers == 0;
        is_read || self.has_failed
    }
}

impl Reading {
    /// Reads all tiles together with other threads.
    fn run(self: Arc<Self>, threads: usize) -> Result<Option<Box<Cdfs>>> {
        for _ in 1..threads {
            let reading = self.clone();
            self.queue.add_urgent(Box::new(move |_| reading.work()));
        }
        self.work();
        self.tiles.finish(&self.queue)
    }

    fn work(&self) {
        /// Lets the thread that waits for the tiles look again, also after a panic.
        struct Guard<'a>(&'a Reading);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let Reading { tiles, queue, .. } = self.0;
                let mut progress = lock(&tiles.progress);
                progress.has_failed |= std::thread::panicking();
                let is_complete = progress.is_complete(tiles.places.len());
                drop(progress);
                if is_complete {
                    queue.wake();
                }
            }
        }
        let _guard = Guard(self);
        let cdfs = self.setup.cdfs();
        self.tiles.read(&self.setup.context(&cdfs), &self.data, &self.rows, &self.queue);
    }
}
