//! Puts the parts together: takes packets and gives frames.

mod ahead;
mod reading;
mod rows;

use crate::bits::BitReader;
use crate::error::{DecodeError, Result};
use crate::frame::{FindTaker, Frame, Picture, Reference};
use crate::grain::add_grain;
use crate::header::{
    FilmGrain, FrameHeader, FrameType, OperatingPoint, ParsedHeader, References, SequenceHeader,
    StreamInfo,
};
use crate::obu::{read_obu, Obu, ObuKind};
use crate::pool::Pool;
use ahead::Ahead;
use reading::{PacketData, Place, Setup};
use std::collections::VecDeque;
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
    /// For images, what can take the samples instead of the frame.
    taker: Option<Box<FindTaker>>,
    state: State,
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
    /// How many calls later than usual `decode` gives the result for a packet.
    delay: usize,
    /// The packets without a result so far.
    pending: VecDeque<Pending>,
    /// Their frames, if several are read at the same time.
    ahead: Option<Ahead>,
    /// Whether something is wrong with one of them. It can only be decoded when it is its turn, and so
    /// can those after it.
    is_blocked: bool,
}

/// What earlier packets leave behind for the next one.
#[derive(Clone, Default)]
struct State {
    sequence: Option<Arc<SequenceHeader>>,
    references: [Option<Arc<Reference>>; 8],
}

/// A packet without a result so far.
struct Pending {
    data: Arc<[u8]>,
    /// This is there if its frames are being read, or were read already.
    started: Option<Started>,
}

struct Started {
    /// The state before the packet.
    before: State,
    shown: Vec<Shown>,
    /// The number of frames in all packets up to this one.
    end: usize,
}

/// A frame to give out.
struct Shown {
    picture: Arc<Picture>,
    grain: FilmGrain,
}

/// A frame whose tiles are being collected.
struct Current {
    setup: Setup,
    spatial_id: u8,
    places: Vec<Place>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Self::with_pool(Arc::new(Pool::new(default_threads())))
    }

    /// The same with the threads of a pool, and with the memory that was used there before.
    pub(crate) fn with_pool(pool: Arc<Pool>) -> Self {
        Decoder {
            film_grain: true,
            max_samples: 16384 * 16384,
            is_image: false,
            operating_point: 0,
            spatial_layer: None,
            taker: None,
            state: State::default(),
            current: None,
            at_risk: ALL_SLOTS,
            shown: Vec::new(),
            shown_before: 0,
            shown_samples: 0,
            frame_count: 0,
            pool,
            delay: 0,
            pending: VecDeque::new(),
            ahead: None,
            is_blocked: false,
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

    /// Frames with more luma samples than this give [`DecodeError::TooLarge`], and so do packets whose
    /// frames have more than eight times as many together. The default is 16384 * 16384.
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

    /// Lets something else have the samples of the last frame in the next packet, if the decoder does
    /// not need them. There must be no other packet after it.
    pub(crate) fn set_taker(&mut self, taker: Option<Box<FindTaker>>) {
        self.taker = taker;
    }

    /// How many packets to read ahead. With several threads, this can make decoding much faster. The
    /// default is 0.
    ///
    /// With a delay of 4, each call of [`decode`](Self::decode) gives the frames of the fourth packet
    /// before the new one, or its error. So the first four calls give nothing, and after the last
    /// packet, [`finish`](Self::finish) gives the rest. The results are the same as without a delay.
    ///
    /// About as many packets as there are threads are enough. More of them only need more memory. Set
    /// this before the first packet.
    pub fn set_delay(&mut self, packets: usize) {
        self.delay = packets;
    }

    /// Decodes a packet of a video, which is called a temporal unit. Usually this gives one
    /// frame.
    ///
    /// With several threads, the frame may still be in the works, but errors are always found
    /// here. Looking at the samples waits for them. It is fastest to decode a few more packets
    /// before that, so that the threads always have enough to do.
    ///
    /// The result can also be that of an earlier packet, see [`set_delay`](Self::set_delay).
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        if self.delay == 0 && self.pending.is_empty() {
            return self.decode_now(&PacketData::Borrowed(data));
        }
        self.pending.push_back(Pending { data: data.into(), started: None });
        self.read_ahead();
        if self.pending.len() > self.delay {
            self.next_result()
        } else {
            Ok(Vec::new())
        }
    }

    /// Gives the results for the last packets, if there is a delay. See
    /// [`set_delay`](Self::set_delay).
    pub fn finish(&mut self) -> Vec<Result<Vec<Frame>, DecodeError>> {
        (0..self.pending.len()).map(|_| self.next_result()).collect()
    }

    /// Lets other threads read the frames of the packets that wait for their turn.
    fn read_ahead(&mut self) {
        if self.is_blocked || self.pool.queue().threads() == 1 {
            return;
        }
        let first = self.pending.iter().position(|packet| packet.started.is_none());
        for index in first.unwrap_or(self.pending.len())..self.pending.len() {
            let data = PacketData::Shared(self.pending[index].data.clone());
            let before = self.state.clone();
            self.ahead.get_or_insert_with(|| Ahead::new(self.pool.queue(), self.delay));
            let result = self.decode_unit(&data);
            let shown = std::mem::take(&mut self.shown);
            if result.is_err() {
                // This gives the error again when it is the packet's turn.
                (self.state, self.current, self.is_blocked) = (before, None, true);
                return;
            }
            let end = self.ahead.as_ref().map_or(0, |ahead| ahead.count());
            self.pending[index].started = Some(Started { before, shown, end });
        }
        self.pool.queue().catch_up();
    }

    /// Gives the result for the first packet that has none so far.
    fn next_result(&mut self) -> Result<Vec<Frame>, DecodeError> {
        let Some(packet) = self.pending.pop_front() else { return Ok(Vec::new()) };
        if let Some((started, ahead)) = packet.started.zip(self.ahead.as_ref()) {
            if ahead.wait_for(started.end) {
                return Ok(self.finish_frames(started.shown));
            }
            self.state = started.before;
        }
        // The packet was not started, or something is wrong with it. So it is decoded as if there were
        // no delay, and those after it start again.
        self.ahead = None;
        self.is_blocked = false;
        self.pending.iter_mut().for_each(|packet| packet.started = None);
        let result = self.decode_now(&PacketData::Shared(packet.data));
        self.read_ahead();
        result
    }

    fn decode_now(&mut self, data: &PacketData) -> Result<Vec<Frame>, DecodeError> {
        let result = self.decode_unit(data);
        let shown = std::mem::take(&mut self.shown);
        if let Err(error) = result {
            // Later frames expect something else in these slots.
            self.current = None;
            for (i, slot) in self.state.references.iter_mut().enumerate() {
                if self.at_risk >> i & 1 == 1 {
                    *slot = None;
                }
            }
            return Err(error);
        }
        Ok(self.finish_frames(shown))
    }

    /// Adds film grain to the frames of a packet.
    fn finish_frames(&self, shown: Vec<Shown>) -> Vec<Frame> {
        let queue = self.pool.queue();
        let finish = |Shown { picture, grain }| {
            let has_grain = self.film_grain && grain.apply;
            let picture = match has_grain {
                true => add_grain(&picture, &grain, queue),
                false => picture,
            };
            Frame { picture }
        };
        let frames = shown.into_iter().map(finish).collect();
        queue.catch_up();
        frames
    }

    fn decode_unit(&mut self, data: &PacketData) -> Result<()> {
        self.at_risk = ALL_SLOTS;
        (self.shown_before, self.shown_samples, self.frame_count) = (0, 0, 0);
        let mut rest = data.bytes();
        while !rest.is_empty() {
            let obu;
            (obu, rest) = read_obu(rest)?;
            if self.is_wanted(&obu) {
                let end = data.bytes().len() - rest.len();
                self.decode_obu(&obu, data, end)?;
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
        self.state.sequence.as_ref()?.operating_points.get(self.operating_point)
    }

    fn is_wanted(&self, obu: &Obu) -> bool {
        let is_general = matches!(obu.kind, ObuKind::SequenceHeader | ObuKind::TemporalDelimiter);
        let is_included = |point: &OperatingPoint| point.contains(obu.temporal_id, obu.spatial_id);
        is_general || !obu.has_layers || self.operating_point().is_none_or(is_included)
    }

    /// Decodes an OBU, which ends at a position in the packet.
    fn decode_obu(&mut self, obu: &Obu, packet: &PacketData, end: usize) -> Result<()> {
        match obu.kind {
            ObuKind::SequenceHeader => {
                let sequence = SequenceHeader::parse(obu.payload)?;
                if self.operating_point >= sequence.operating_points.len() {
                    return Err(DecodeError::Invalid("the operating point does not exist"));
                }
                // Frames can only be predicted from others with the same kind of samples.
                if self.state.sequence.as_deref() != Some(&sequence) {
                    self.state.sequence = Some(Arc::new(sequence));
                    self.state.references = Default::default();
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
                let is_last = obu.kind == ObuKind::Frame && end == packet.bytes().len();
                self.start_frame(&mut r, obu, is_last)?;
                if obu.kind == ObuKind::Frame {
                    r.align();
                    self.add_tiles(r.remaining_bytes(), packet, end)?;
                }
            }
            ObuKind::TileGroup => self.add_tiles(obu.payload, packet, end)?,
            ObuKind::TileList => {
                return Err(DecodeError::Unsupported("large scale tile decoding"));
            }
            ObuKind::Metadata | ObuKind::Other => {}
        }
        Ok(())
    }

    /// Reads the header of a frame. `is_last` tells whether nothing follows in the packet.
    fn start_frame(&mut self, r: &mut BitReader, obu: &Obu, is_last: bool) -> Result<()> {
        /// An image can have some hidden frames and layers. A file with more of them would only
        /// take a lot of time.
        const MAX_IMAGE_FRAMES: usize = 64;
        self.frame_count += 1;
        if self.is_image && self.frame_count > MAX_IMAGE_FRAMES {
            return Err(DecodeError::Unsupported("images made of so many frames"));
        }
        let sequence = self.state.sequence.clone();
        let sequence = sequence.ok_or(DecodeError::Invalid("there is no sequence header"))?;
        let references: References =
            self.state.references.each_ref().map(|r| r.as_ref().map(|r| &*r.header));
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
        if !header.frame_type.is_intra() && !header.frame_type.has_references() {
            const REASON: &str =
                "frames that need others, in a program without the feature `video`";
            return Err(DecodeError::Unsupported(REASON));
        }
        // A key frame that is shown later replaces all others at that time.
        self.at_risk = if header.frame_type == FrameType::Key { ALL_SLOTS } else { refresh };
        if header.size.upscaled_width.saturating_mul(header.size.height) > self.max_samples {
            return Err(DecodeError::TooLarge);
        }
        // Nobody may need the samples again, for film grain or for copies of blocks.
        let has_grain = self.film_grain && header.film_grain.apply;
        let is_final = is_last && header.show_frame && !has_grain && !header.intrabc;
        let taker = self.taker.as_deref().filter(|_| is_final);
        let slots = &self.state.references;
        let setup = Setup::new(sequence, header, slots, self.pool.queue(), taker)?;
        self.current = Some(Current { setup, spatial_id: obu.spatial_id, places: Vec::new() });
        Ok(())
    }

    /// Shows a frame that was decoded earlier.
    fn show_again(&mut self, slot: usize, spatial_id: u8) -> Result<()> {
        let Some(reference) = self.state.references[slot].clone() else {
            self.at_risk = 0;
            return Err(DecodeError::MissingReference);
        };
        self.show(&reference, spatial_id)?;
        if reference.header.frame_type == FrameType::Key {
            self.state.references = std::array::from_fn(|_| Some(reference.clone()));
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
            return Err(DecodeError::TooLarge);
        }
        self.shown.push(Shown { picture, grain });
        Ok(())
    }

    /// Finds the tiles of a tile group, which ends at a position in the packet. Decodes the frame if
    /// they are the last ones.
    fn add_tiles(&mut self, data: &[u8], packet: &PacketData, end: usize) -> Result<()> {
        let current = self.current.as_mut();
        let current = current.ok_or(DecodeError::Invalid("tiles without a frame header"))?;
        current.find_tiles(data, end)?;
        if current.places.len() == current.setup.frame.header.tiles.count() {
            if let Some(current) = self.current.take() {
                self.decode_frame(current, packet)?;
            }
        }
        Ok(())
    }

    fn decode_frame(&mut self, current: Current, packet: &PacketData) -> Result<()> {
        let Current { setup, spatial_id, places } = current;
        let (setup, queue) = (Arc::new(setup), self.pool.queue());
        let frame = setup.frame.clone();
        if let Some(ahead) = &mut self.ahead {
            ahead.add(setup, packet.to_shared(), places);
        } else {
            // Changing between reading and drawing takes time, because both need other things in the
            // caches. So a single thread reads videos frame by frame. Photos would need more memory.
            let is_open = queue.threads() > 1 || setup.frame.header.frame_type.is_intra();
            let rows = setup.rows(is_open, queue);
            setup.read(&rows, packet, places, queue)?;
            rows.open();
            queue.catch_up();
        }
        if frame.header.show_frame {
            self.show(&frame, spatial_id)?;
        }
        for (i, slot) in self.state.references.iter_mut().enumerate() {
            if frame.header.refresh >> i & 1 == 1 {
                *slot = Some(frame.clone());
            }
        }
        self.at_risk = ALL_SLOTS;
        Ok(())
    }
}

impl Current {
    /// Finds the tiles of a tile group, which ends at a position in the packet.
    fn find_tiles(&mut self, data: &[u8], end: usize) -> Result<()> {
        let tiles = &self.setup.frame.header.tiles;
        let mut r = BitReader::new(data);
        let (mut first, mut last) = (0, tiles.count() - 1);
        if tiles.count() > 1 && r.flag()? {
            let bits = tiles.columns_log2 + tiles.rows_log2;
            first = r.bits(bits)? as usize;
            last = r.bits(bits)? as usize;
        }
        r.align();
        if first != self.places.len() || last < first || last >= tiles.count() {
            return Err(DecodeError::Invalid("tiles are out of order"));
        }
        let mut rest = r.remaining_bytes();
        for number in first..=last {
            let mut size = rest.len();
            if number < last {
                let (head, tail) = rest
                    .split_at_checked(tiles.size_bytes)
                    .ok_or(DecodeError::Invalid("a tile is cut off"))?;
                size = head.iter().rev().fold(0, |size, &byte| size << 8 | usize::from(byte)) + 1;
                rest = tail;
            }
            if size > rest.len() || size == 0 {
                return Err(DecodeError::Invalid("a tile is cut off"));
            }
            let start = end - rest.len();
            rest = &rest[size..];
            let (row, column) = (number / tiles.columns(), number % tiles.columns());
            self.places.push(Place {
                number,
                rows: tiles.row_starts[row]..tiles.row_starts[row + 1],
                columns: tiles.column_starts[column]..tiles.column_starts[column + 1],
                bytes: start..start + size,
            });
        }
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
