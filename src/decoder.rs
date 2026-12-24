//! Puts the parts together: takes packets and gives frames.

use crate::bits::BitReader;
use crate::cdf::Cdfs;
use crate::error::{DecodeError, Result};
use crate::frame::{Frame, Picture, Reference};
use crate::grid::Grid;
use crate::header::{FrameHeader, FrameType, ParsedHeader, References, SequenceHeader, StreamInfo};
use crate::obu::{read_obu, Obu, ObuKind};
use crate::tile::{Decoded, FrameContext, Tile};
use std::sync::Arc;

/// Decodes AV1 video.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file. If there
/// is an error, decoding can go on with the next key frame.
#[derive(Default)]
pub struct Decoder {
    sequence: Option<Arc<SequenceHeader>>,
    references: [Option<Arc<Reference>>; 8],
    /// A frame of which some tiles are still missing.
    current: Option<Current>,
    output: Vec<Frame>,
}

/// A frame that is being decoded.
struct Current {
    sequence: Arc<SequenceHeader>,
    header: FrameHeader,
    /// The probabilities for the start of each tile.
    cdfs: Cdfs,
    /// The probabilities to keep.
    final_cdfs: Option<Box<Cdfs>>,
    decoded: Option<Decoded>,
    next_tile: usize,
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes a packet of a video, which is called a temporal unit. Usually this gives one
    /// frame.
    pub fn decode(&mut self, mut data: &[u8]) -> Result<Vec<Frame>> {
        while !data.is_empty() {
            let (obu, rest) = read_obu(data)?;
            data = rest;
            self.decode_obu(&obu)?;
        }
        Ok(std::mem::take(&mut self.output))
    }

    fn decode_obu(&mut self, obu: &Obu) -> Result<()> {
        match obu.kind {
            ObuKind::SequenceHeader => {
                let sequence = SequenceHeader::parse(obu.payload)?;
                if self.sequence.as_deref() != Some(&sequence) {
                    self.sequence = Some(Arc::new(sequence));
                    self.references = Default::default();
                }
            }
            ObuKind::TemporalDelimiter => self.current = None,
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
        let sequence = self.sequence.clone();
        let sequence = sequence.ok_or(DecodeError::Invalid("there is no sequence header"))?;
        let references: References =
            std::array::from_fn(|i| self.references[i].as_ref().map(|r| &r.header));
        let header =
            FrameHeader::parse(r, &sequence, &references, obu.temporal_id, obu.spatial_id)?;
        let header = match header {
            ParsedHeader::New(header) => *header,
            ParsedHeader::ShowExisting(slot) => {
                let reference = self.references[slot].clone();
                let reference = reference.ok_or(DecodeError::Invalid("missing frame to show"))?;
                self.output.push(Frame { picture: reference.picture.clone() });
                if reference.header.frame_type == FrameType::Key {
                    // A key frame that is shown late starts everything anew.
                    self.references = std::array::from_fn(|_| Some(reference.clone()));
                }
                return Ok(());
            }
        };
        let cdfs = match header.primary_ref {
            None => Cdfs::new(header.quantization.base_index),
            Some(primary) => {
                let slot = usize::from(header.ref_slots[primary]);
                let reference = self.references[slot].as_ref();
                reference.ok_or(DecodeError::Invalid("a reference frame is missing"))?.cdfs.clone()
            }
        };
        self.current =
            Some(Current { sequence, header, cdfs, final_cdfs: None, decoded: None, next_tile: 0 });
        Ok(())
    }

    /// Decodes the tiles of a tile group, and finishes the frame if they are the last ones.
    fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let current = self.current.take();
        let mut current = current.ok_or(DecodeError::Invalid("tiles without a frame header"))?;
        current.decode_tiles(data)?;
        if current.next_tile < current.header.tiles.count() {
            self.current = Some(current);
        } else {
            self.finish_frame(current);
        }
        Ok(())
    }

    fn finish_frame(&mut self, current: Current) {
        let Current { sequence, header, cdfs, final_cdfs, decoded, .. } = current;
        let Some(decoded) = decoded else { return };
        let mut cdfs = match final_cdfs {
            Some(cdfs) if !header.disable_frame_end_update_cdf => *cdfs,
            _ => cdfs,
        };
        cdfs.reset_counters();
        let segments = header.segmentation.enabled.then(|| {
            let mut segments = Grid::new(0..header.size.mi_rows, 0..header.size.mi_cols, 0);
            for row in segments.rows() {
                let blocks = decoded.blocks.row(row, 0..header.size.mi_cols);
                for (segment, block) in
                    segments.row_mut(row, 0..header.size.mi_cols).iter_mut().zip(blocks)
                {
                    *segment = block.segment_id;
                }
            }
            segments
        });
        let picture = Arc::new(Picture {
            size: header.size,
            bit_depth: sequence.info.bit_depth,
            layout: sequence.info.layout,
            color: sequence.info.color,
            planes: decoded.planes,
        });
        if header.show_frame {
            self.output.push(Frame { picture: picture.clone() });
        }
        let refresh = header.refresh;
        let reference = Arc::new(Reference { header, picture, cdfs, segments });
        for (i, slot) in self.references.iter_mut().enumerate() {
            if refresh >> i & 1 == 1 {
                *slot = Some(reference.clone());
            }
        }
    }
}

impl Current {
    fn decode_tiles(&mut self, data: &[u8]) -> Result<()> {
        let tiles = &self.header.tiles;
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
        let context = FrameContext {
            sequence: &self.sequence,
            header: &self.header,
            cdfs: &self.cdfs,
            previous_segments: None,
        };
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
            let (decoded, cdfs) = Tile::new(&context, rows, columns, tile).decode()?;
            if number == tiles.context_update_tile {
                self.final_cdfs = Some(cdfs);
            }
            if tiles.count() == 1 {
                self.decoded = Some(decoded);
            } else {
                let size = &self.header.size;
                let frame = self.decoded.get_or_insert_with(|| {
                    Decoded::new(&self.sequence, 0..size.mi_rows, 0..size.mi_cols)
                });
                frame.insert(decoded);
            }
        }
        self.next_tile = last + 1;
        Ok(())
    }
}

/// Reads what the start of a stream says about the whole video.
pub fn read_info(mut data: &[u8]) -> Result<StreamInfo> {
    while !data.is_empty() {
        let (obu, rest) = read_obu(data)?;
        data = rest;
        if obu.kind == ObuKind::SequenceHeader {
            return Ok(SequenceHeader::parse(obu.payload)?.info);
        }
    }
    Err(DecodeError::Invalid("there is no sequence header"))
}
