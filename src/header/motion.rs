//! The parts of the frame header that are about reference frames and their motion.

use super::sequence::SequenceHeader;
use super::References;
use crate::bits::BitReader;
use crate::error::{DecodeError, Result};

/// Reference frames are numbered from 1 to 7, with these names. The numbers 0 and -1 stand for
/// intra prediction and for no reference.
pub(crate) const NONE: i8 = -1;
pub(crate) const INTRA_FRAME: i8 = 0;
pub(crate) const LAST_FRAME: i8 = 1;
pub(crate) const LAST2_FRAME: i8 = 2;
pub(crate) const LAST3_FRAME: i8 = 3;
pub(crate) const GOLDEN_FRAME: i8 = 4;
pub(crate) const BWDREF_FRAME: i8 = 5;
pub(crate) const ALTREF2_FRAME: i8 = 6;
pub(crate) const ALTREF_FRAME: i8 = 7;

/// The slots for reference frames, while they are given to the seven references.
struct Slots {
    /// How far each frame lies after the current one in display order.
    distances: [i32; 8],
    used: [bool; 8],
}

impl Slots {
    fn unused(&self, future: bool) -> impl Iterator<Item = usize> + '_ {
        (0..8).filter(move |&i| !self.used[i] && (self.distances[i] >= 0) == future)
    }

    /// Takes the latest frame of the future or the past. Among equal ones, the last slot wins.
    fn take_latest(&mut self, future: bool) -> Option<u8> {
        let slot = self.unused(future).max_by_key(|&i| self.distances[i])?;
        self.used[slot] = true;
        Some(slot as u8)
    }

    /// Takes the earliest frame of the future or the past. Among equal ones, the first slot wins.
    fn take_earliest(&mut self, future: bool) -> Option<u8> {
        let slot = self.unused(future).min_by_key(|&i| self.distances[i])?;
        self.used[slot] = true;
        Some(slot as u8)
    }
}

/// Works out all seven reference frames from the slots of two of them and the display order.
pub(super) fn infer_references(
    seq: &SequenceHeader,
    references: &References,
    order_hint: u32,
    last: u8,
    golden: u8,
) -> Result<[u8; 7]> {
    let distances = references
        .map(|r| seq.relative_distance(r.map_or(0, |header| header.order_hint), order_hint));
    if distances[usize::from(last)] >= 0 || distances[usize::from(golden)] >= 0 {
        return Err(DecodeError::Invalid("the last reference frame is not in the past"));
    }
    let mut slots = Slots { distances, used: [false; 8] };
    slots.used[usize::from(last)] = true;
    slots.used[usize::from(golden)] = true;

    let mut chosen = [None; 8];
    chosen[LAST_FRAME as usize] = Some(last);
    chosen[GOLDEN_FRAME as usize] = Some(golden);
    chosen[ALTREF_FRAME as usize] = slots.take_latest(true);
    chosen[BWDREF_FRAME as usize] = slots.take_earliest(true);
    chosen[ALTREF2_FRAME as usize] = slots.take_earliest(true);
    for frame in [LAST2_FRAME, LAST3_FRAME, BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME] {
        let slot = &mut chosen[frame as usize];
        if slot.is_none() {
            *slot = slots.take_latest(false);
        }
    }
    let earliest = (0..8).min_by_key(|&i| distances[i]).unwrap_or(0) as u8;
    Ok(std::array::from_fn(|i| chosen[i + 1].unwrap_or(earliest)))
}

/// The two references that blocks in skip mode use, if there are suitable ones.
pub(crate) fn skip_mode_references(
    seq: &SequenceHeader,
    order_hint: u32,
    order_hints: &[u32; 8],
) -> Option<[i8; 2]> {
    if seq.order_hint_bits == 0 {
        return None;
    }
    let mut forward: Option<(i8, u32)> = None;
    let mut backward: Option<(i8, u32)> = None;
    for frame in LAST_FRAME..=ALTREF_FRAME {
        let hint = order_hints[frame as usize];
        let distance = seq.relative_distance(hint, order_hint);
        if distance < 0 {
            if forward.map_or(true, |(_, best)| seq.relative_distance(hint, best) > 0) {
                forward = Some((frame, hint));
            }
        } else if distance > 0
            && backward.map_or(true, |(_, best)| seq.relative_distance(hint, best) < 0)
        {
            backward = Some((frame, hint));
        }
    }
    let (first, first_hint) = forward?;
    let second = match backward {
        Some((second, _)) => second,
        None => {
            // Use the second closest frame of the past instead.
            let mut second: Option<(i8, u32)> = None;
            for frame in LAST_FRAME..=ALTREF_FRAME {
                let hint = order_hints[frame as usize];
                if seq.relative_distance(hint, first_hint) < 0
                    && second.map_or(true, |(_, best)| seq.relative_distance(hint, best) > 0)
                {
                    second = Some((frame, hint));
                }
            }
            second?.0
        }
    };
    Some([first.min(second), first.max(second)])
}

/// The number of fractional bits of the numbers in a warp model.
pub(crate) const WARP_PRECISION: u32 = 16;

/// What kind of motion a model describes, from the simplest to the most general.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum MotionKind {
    #[default]
    Identity,
    Translation,
    /// Rotation, zoom and translation.
    RotationZoom,
    Affine,
}

/// Motion of a whole frame relative to one reference frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GlobalMotion {
    pub kind: MotionKind,
    pub params: [i32; 6],
}

impl Default for GlobalMotion {
    fn default() -> Self {
        let one = 1 << WARP_PRECISION;
        GlobalMotion { kind: MotionKind::Identity, params: [0, 0, one, 0, 0, one] }
    }
}

impl GlobalMotion {
    /// `previous` holds the models of the primary reference frame, or the default.
    pub fn parse(
        r: &mut BitReader,
        previous: &GlobalMotion,
        high_precision_mv: bool,
    ) -> Result<Self> {
        let mut motion = GlobalMotion::default();
        if !r.flag()? {
            return Ok(motion);
        }
        motion.kind = if r.flag()? {
            MotionKind::RotationZoom
        } else if r.flag()? {
            MotionKind::Translation
        } else {
            MotionKind::Affine
        };
        let kind = motion.kind;
        let mut read = |i: usize| read_param(r, kind, i, previous.params[i], high_precision_mv);
        if kind >= MotionKind::RotationZoom {
            motion.params[2] = read(2)?;
            motion.params[3] = read(3)?;
            if kind == MotionKind::Affine {
                motion.params[4] = read(4)?;
                motion.params[5] = read(5)?;
            } else {
                motion.params[4] = -motion.params[3];
                motion.params[5] = motion.params[2];
            }
        }
        motion.params[0] = read(0)?;
        motion.params[1] = read(1)?;
        Ok(motion)
    }
}

fn read_param(
    r: &mut BitReader,
    kind: MotionKind,
    index: usize,
    previous: i32,
    high_precision_mv: bool,
) -> Result<i32> {
    let (value_bits, precision) = match (index, kind) {
        (0 | 1, MotionKind::Translation) => {
            let less = u32::from(!high_precision_mv);
            (9 - less, 3 - less)
        }
        (0 | 1, _) => (12, 6),
        _ => (12, 15),
    };
    let shift = WARP_PRECISION - precision;
    let diagonal = index == 2 || index == 5;
    let one = |bits: u32| if diagonal { 1 << bits } else { 0 };
    let max = 1 << value_bits;
    let reference = (previous >> shift) - one(precision);
    // Damaged streams can hold a previous value out of range.
    let reference = reference.clamp(-max, max);
    let value = read_signed_near(r, -max, max + 1, reference)?;
    Ok((value << shift) + one(WARP_PRECISION))
}

/// Reads a number from `low` to `high - 1` that is likely to be close to `reference`.
fn read_signed_near(r: &mut BitReader, low: i32, high: i32, reference: i32) -> Result<i32> {
    let count = high - low;
    let reference = reference - low;
    let value = read_subexponential(r, count as u32)? as i32;
    let value = if reference << 1 <= count {
        inverse_recenter(reference, value)
    } else {
        count - 1 - inverse_recenter(count - 1 - reference, value)
    };
    Ok(value + low)
}

/// Undoes an order in which the numbers around `reference` come first.
pub(crate) fn inverse_recenter(reference: i32, value: i32) -> i32 {
    if value > 2 * reference {
        value
    } else if value & 1 == 1 {
        reference - ((value + 1) >> 1)
    } else {
        reference + (value >> 1)
    }
}

fn read_subexponential(r: &mut BitReader, count: u32) -> Result<u32> {
    let mut start = 0;
    let mut bits = 3;
    for i in 0.. {
        if i > 1 {
            bits += 1;
        }
        let size = 1 << bits;
        if count <= start + 3 * size {
            return Ok(r.below(count - start)? + start);
        }
        if !r.flag()? {
            return Ok(r.bits(bits)? + start);
        }
        start += size;
    }
    unreachable!("the ranges grow until they reach the count")
}
