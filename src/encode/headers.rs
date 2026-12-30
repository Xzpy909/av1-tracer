//! Writes the headers, in the same order as the code that reads them.

use super::bits::BitWriter;
use crate::header::{
    skip_mode_references, BlockDeltas, Cdef, Choice, ChromaLayout, ChromaPosition, Feature,
    FrameHeader, FrameType, GlobalMotion, LoopFilter, MotionKind, Quantization, Restoration,
    RestorationKind, ScalingCurve, Segmentation, SequenceHeader, StreamInfo, TileInfo, TileLimits,
    TxMode, MAX_SEGMENTS, WARP_PRECISION,
};

/// Primaries, transfer function and matrix of sRGB without a conversion. With these numbers, the
/// full range and the largest color planes go without saying.
pub(super) const SRGB: (u8, u8, u8) = (1, 13, 0);

/// Gives the content of a unit (OBU) with the sequence header. There is no timing information, and
/// there are no layers and no frame numbers.
pub(super) fn write_sequence(sequence: &SequenceHeader) -> Vec<u8> {
    let mut w = BitWriter::default();
    let info = &sequence.info;
    w.bits(u32::from(info.profile), 3);
    w.flag(info.still_picture);
    w.flag(sequence.reduced_still_picture);
    if sequence.reduced_still_picture {
        w.bits(u32::from(info.level), 5);
    } else {
        w.flag(false); // timing_info_present_flag
        w.flag(false); // initial_display_delay_present_flag
        w.bits(0, 5); // operating_points_cnt_minus_1
        w.bits(0, 12); // operating_point_idc
        w.bits(u32::from(info.level), 5);
        if info.level > 7 {
            w.flag(info.high_tier);
        }
    }
    w.bits(sequence.width_bits - 1, 4);
    w.bits(sequence.height_bits - 1, 4);
    w.bits(info.max_width - 1, sequence.width_bits);
    w.bits(info.max_height - 1, sequence.height_bits);
    if !sequence.reduced_still_picture {
        w.flag(false); // frame_id_numbers_present_flag
    }
    w.flag(sequence.superblock_128);
    w.flag(sequence.filter_intra);
    w.flag(sequence.intra_edge_filter);
    if !sequence.reduced_still_picture {
        w.flag(sequence.interintra);
        w.flag(sequence.masked_compound);
        w.flag(sequence.warped_motion);
        w.flag(sequence.dual_filter);
        let has_order_hints = sequence.order_hint_bits > 0;
        w.flag(has_order_hints);
        if has_order_hints {
            w.flag(sequence.distance_weights);
            w.flag(sequence.ref_frame_mvs);
        }
        write_choice(&mut w, sequence.screen_content);
        if sequence.screen_content != Choice::Off {
            write_choice(&mut w, sequence.integer_mv);
        }
        if has_order_hints {
            w.bits(sequence.order_hint_bits - 1, 3);
        }
    }
    w.flag(sequence.superres);
    w.flag(sequence.cdef);
    w.flag(sequence.restoration);
    write_color(&mut w, info);
    if info.layout != ChromaLayout::Monochrome {
        w.flag(sequence.separate_uv_delta_q);
    }
    w.flag(info.film_grain);
    w.finish_with_one()
}

fn write_choice(w: &mut BitWriter, choice: Choice) {
    w.flag(choice == Choice::PerFrame);
    if choice != Choice::PerFrame {
        w.flag(choice == Choice::On);
    }
}

fn write_color(w: &mut BitWriter, info: &StreamInfo) {
    let color = &info.color;
    w.flag(info.bit_depth > 8);
    if info.profile == 2 && info.bit_depth > 8 {
        w.flag(info.bit_depth == 12);
    }
    let is_monochrome = info.layout == ChromaLayout::Monochrome;
    if info.profile != 1 {
        w.flag(is_monochrome);
    }
    let numbers = (color.primaries, color.transfer, color.matrix);
    let is_known = numbers != (2, 2, 2);
    w.flag(is_known);
    if is_known {
        for number in [color.primaries, color.transfer, color.matrix] {
            w.bits(u32::from(number), 8);
        }
    }
    if is_monochrome {
        w.flag(color.full_range);
        return;
    }
    if numbers == SRGB {
        return;
    }
    w.flag(color.full_range);
    if info.profile == 2 && info.bit_depth == 12 {
        w.flag(info.layout != ChromaLayout::Yuv444);
        if info.layout != ChromaLayout::Yuv444 {
            w.flag(info.layout == ChromaLayout::Yuv420);
        }
    }
    if info.layout == ChromaLayout::Yuv420 {
        let position = match color.chroma_position {
            ChromaPosition::Unknown => 0,
            ChromaPosition::Vertical => 1,
            ChromaPosition::Colocated => 2,
        };
        w.bits(position, 2);
    }
}

/// Writes the header of a key frame that is shown right away, or of an inter frame that depends on
/// the ones before. `previous` is the header of the primary reference frame, if there is one.
pub(super) fn write_frame(
    w: &mut BitWriter,
    header: &FrameHeader,
    sequence: &SequenceHeader,
    previous: Option<&FrameHeader>,
) {
    let is_key = header.frame_type == FrameType::Key;
    debug_assert!(is_key && header.show_frame || header.frame_type == FrameType::Inter);
    if !sequence.reduced_still_picture {
        w.flag(false); // show_existing_frame
        w.bits(u32::from(!is_key), 2); // frame_type
        w.flag(header.show_frame);
        if !header.show_frame {
            w.flag(header.showable_frame);
        }
        if !is_key {
            w.flag(header.error_resilient);
        }
    }
    w.flag(header.disable_cdf_update);
    if sequence.screen_content == Choice::PerFrame {
        w.flag(header.screen_content);
    }
    if header.screen_content && sequence.integer_mv == Choice::PerFrame {
        w.flag(header.integer_mv);
    }
    if !sequence.reduced_still_picture {
        w.flag(false); // frame_size_override_flag
    }
    w.bits(header.order_hint, sequence.order_hint_bits);
    if !is_key {
        debug_assert!(!header.error_resilient);
        w.bits(header.primary_ref.unwrap_or(7) as u32, 3);
        w.bits(u32::from(header.refresh), 8);
        w.flag(false); // frame_refs_short_signaling
        for slot in header.ref_slots {
            w.bits(u32::from(slot), 3);
        }
    }
    if sequence.superres {
        w.flag(false); // use_superres
    }
    w.flag(false); // render_and_frame_size_different
    if is_key {
        if header.screen_content {
            w.flag(header.intrabc);
        }
    } else {
        write_motion_settings(w, header, sequence);
    }
    if !sequence.reduced_still_picture && !header.disable_cdf_update {
        w.flag(header.disable_frame_end_update_cdf);
    }

    write_tiles(w, header, sequence);
    write_quantization(w, &header.quantization, sequence);
    write_segmentation(w, &header.segmentation, previous.map(|frame| &frame.segmentation));
    if header.quantization.base_index > 0 {
        write_deltas(w, &header.deltas, header.intrabc);
    }
    if !header.coded_lossless && !header.intrabc {
        write_loop_filter(w, &header.loop_filter, sequence.planes());
        if sequence.cdef {
            write_cdef(w, &header.cdef, sequence.planes());
        }
        if sequence.restoration {
            write_restoration(w, &header.restoration, sequence);
        }
    }
    if !header.coded_lossless {
        w.flag(header.tx_mode == TxMode::Select);
    }
    if !is_key {
        w.flag(header.reference_select);
        let pair = skip_mode_references(sequence, header.order_hint, &header.order_hints);
        if header.reference_select && pair.is_some() {
            w.flag(header.skip_mode.is_some());
        }
        if sequence.warped_motion {
            w.flag(header.warped_motion);
        }
    }
    w.flag(header.reduced_tx_set);
    if !is_key {
        for (name, motion) in header.global_motion.iter().enumerate().skip(1) {
            let previous =
                previous.map_or(GlobalMotion::default(), |frame| frame.global_motion[name]);
            write_global_motion(w, motion, &previous);
        }
    }
    if sequence.info.film_grain {
        write_film_grain(w, header, sequence);
    }
}

/// Writes the motion of a whole frame relative to one reference frame. `previous` is the same for
/// the primary reference frame.
fn write_global_motion(w: &mut BitWriter, motion: &GlobalMotion, previous: &GlobalMotion) {
    w.flag(motion.kind != MotionKind::Identity);
    if motion.kind == MotionKind::Identity {
        return;
    }
    assert!(motion.kind == MotionKind::RotationZoom);
    w.flag(true); // is_rot_zoom
    for (index, precision) in [(2, 15), (3, 15), (0, 6), (1, 6)] {
        let shift = WARP_PRECISION - precision;
        let middle = if index == 2 { 1 << precision } else { 0 };
        let [value, previous] =
            [motion, previous].map(|motion| (motion.params[index] >> shift) - middle);
        write_signed_near(w, value, 1 << 12, previous);
    }
}

/// How many bits it takes to write the motion of a frame.
pub(super) fn count_motion_bits(motion: &GlobalMotion, previous: &GlobalMotion) -> usize {
    let mut writer = BitWriter::default();
    write_global_motion(&mut writer, motion, previous);
    writer.count()
}

/// Writes a number from `-most` to `most` that is likely to be close to `reference`.
fn write_signed_near(w: &mut BitWriter, value: i32, most: i32, reference: i32) {
    let count = 2 * most + 1;
    let (value, reference) = (value + most, reference + most);
    let value = if reference << 1 <= count {
        recenter(reference, value)
    } else {
        recenter(count - 1 - reference, count - 1 - value)
    };
    write_subexponential(w, value as u32, count as u32);
}

/// Orders numbers so that those around `reference` come first.
fn recenter(reference: i32, value: i32) -> i32 {
    if value > 2 * reference {
        value
    } else if value >= reference {
        2 * (value - reference)
    } else {
        2 * (reference - value) - 1
    }
}

/// Writes a number below `count`. Small ones need fewer bits.
fn write_subexponential(w: &mut BitWriter, value: u32, count: u32) {
    let mut start = 0;
    let mut bits = 3;
    for i in 0.. {
        if i > 1 {
            bits += 1;
        }
        let size = 1 << bits;
        if count <= start + 3 * size {
            return w.below(value - start, count - start);
        }
        w.flag(value >= start + size);
        if value < start + size {
            return w.bits(value - start, bits);
        }
        start += size;
    }
}

/// Writes the film grain. Inter frames have the same as their references, with another seed.
fn write_film_grain(w: &mut BitWriter, header: &FrameHeader, sequence: &SequenceHeader) {
    let grain = &header.film_grain;
    w.flag(grain.apply);
    if !grain.apply {
        return;
    }
    w.bits(u32::from(grain.seed), 16);
    if header.frame_type == FrameType::Inter {
        w.flag(false); // update_grain
        w.bits(u32::from(header.ref_slots[0]), 3);
        return;
    }
    let write_curve = |w: &mut BitWriter, curve: &ScalingCurve| {
        w.bits(curve.points().len() as u32, 4);
        for &(brightness, strength) in curve.points() {
            w.bits(u32::from(brightness), 8);
            w.bits(u32::from(strength), 8);
        }
    };
    let has_color = sequence.planes() > 1;
    write_curve(w, &grain.luma_curve);
    if has_color {
        w.flag(false); // chroma_scaling_from_luma
        grain.chroma_curves.iter().for_each(|curve| write_curve(w, curve));
    }
    w.bits(u32::from(grain.scaling_shift) - 8, 2);
    w.bits(grain.lag as u32, 2);
    let count = 2 * grain.lag * (grain.lag + 1);
    let mut write_coefficients = |list: &[i8]| {
        list.iter().for_each(|&value| w.bits((i32::from(value) + 128) as u32, 8));
    };
    write_coefficients(&grain.luma_coefficients[..count]);
    if has_color {
        // The last one is for the luma noise at the same place.
        grain.chroma_coefficients.iter().for_each(|list| write_coefficients(&list[..=count]));
    }
    w.bits(u32::from(grain.coefficient_shift) - 6, 2);
    w.bits(u32::from(grain.grain_shift), 2);
    if has_color {
        for mix in &grain.chroma_mix {
            w.bits((mix.chroma + 128) as u32, 8);
            w.bits((mix.luma + 128) as u32, 8);
            w.bits((mix.offset + 256) as u32, 9);
        }
    }
    w.flag(grain.overlap);
    w.flag(grain.limited_range);
}

/// Writes how blocks can be predicted from other frames.
fn write_motion_settings(w: &mut BitWriter, header: &FrameHeader, sequence: &SequenceHeader) {
    if !header.integer_mv {
        w.flag(header.high_precision_mv);
    }
    w.flag(header.interpolation.is_none());
    if let Some(filter) = header.interpolation {
        w.bits(u32::from(filter), 2);
    }
    w.flag(header.motion_mode_switchable);
    if sequence.ref_frame_mvs {
        w.flag(header.ref_frame_mvs);
    }
}

/// Writes that a frame from one of the slots is shown.
pub(super) fn write_shown_again(slot: usize) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.flag(true); // show_existing_frame
    w.bits(slot as u32, 3);
    w.finish_with_one()
}

fn write_tiles(w: &mut BitWriter, header: &FrameHeader, sequence: &SequenceHeader) {
    let TileInfo { columns_log2, rows_log2, .. } = header.tiles;
    let limits = TileLimits::new(&header.size, sequence.superblock_128);
    w.flag(true); // uniform_tile_spacing_flag
    let mut write_increments = |min: u32, max: u32, value: u32| {
        (min..value).for_each(|_| w.flag(true));
        if value < max {
            w.flag(false);
        }
    };
    write_increments(limits.min_columns_log2, limits.max_columns_log2, columns_log2);
    write_increments(limits.min_rows_log2(columns_log2), limits.max_rows_log2, rows_log2);
    if columns_log2 + rows_log2 > 0 {
        w.bits(header.tiles.context_update_tile as u32, columns_log2 + rows_log2);
        w.bits(header.tiles.size_bytes as u32 - 1, 2);
    }
}

fn write_quantization(w: &mut BitWriter, q: &Quantization, sequence: &SequenceHeader) {
    let write_delta = |w: &mut BitWriter, delta: i8| {
        w.flag(delta != 0);
        if delta != 0 {
            w.signed(i32::from(delta), 7);
        }
    };
    w.bits(u32::from(q.base_index), 8);
    write_delta(w, q.dc_delta[0]);
    if sequence.planes() > 1 {
        let separate = (q.dc_delta[1], q.ac_delta[1]) != (q.dc_delta[2], q.ac_delta[2]);
        if sequence.separate_uv_delta_q {
            w.flag(separate);
        }
        for plane in if separate { 1..3 } else { 1..2 } {
            write_delta(w, q.dc_delta[plane]);
            write_delta(w, q.ac_delta[plane]);
        }
    }
    w.flag(q.matrix_levels.is_some());
    if let Some([y, u, v]) = q.matrix_levels {
        w.bits(u32::from(y), 4);
        w.bits(u32::from(u), 4);
        if sequence.separate_uv_delta_q {
            w.bits(u32::from(v), 4);
        }
    }
}

/// Segments can only differ in the quantizer, and no block takes its segment from another frame.
fn write_segmentation(
    w: &mut BitWriter,
    segmentation: &Segmentation,
    previous: Option<&Segmentation>,
) {
    w.flag(segmentation.enabled);
    if !segmentation.enabled {
        return;
    }
    if let Some(previous) = previous {
        let is_known = segmentation.has_same_features(previous);
        w.flag(true); // segmentation_update_map
        w.flag(false); // segmentation_temporal_update
        w.flag(!is_known); // segmentation_update_data
        if is_known {
            return;
        }
    }
    for segment in 0..MAX_SEGMENTS as u8 {
        let quantizer = segmentation.feature(segment, Feature::Quantizer);
        w.flag(quantizer.is_some());
        if let Some(change) = quantizer {
            w.signed(change, 9);
        }
        w.bits(0, 7); // feature_enabled for all others
    }
}

fn write_deltas(w: &mut BitWriter, deltas: &BlockDeltas, intrabc: bool) {
    w.flag(deltas.quantizer);
    if !deltas.quantizer {
        return;
    }
    w.bits(u32::from(deltas.quantizer_shift), 2);
    if !intrabc {
        w.flag(deltas.loop_filter);
        if deltas.loop_filter {
            w.bits(u32::from(deltas.loop_filter_shift), 2);
            w.flag(deltas.loop_filter_multi);
        }
    }
}

/// The strengths for the reference frames and modes always stay as they are.
fn write_loop_filter(w: &mut BitWriter, filter: &LoopFilter, planes: usize) {
    let levels = filter.levels.map(u32::from);
    w.bits(levels[0], 6);
    w.bits(levels[1], 6);
    if planes > 1 && (levels[0] > 0 || levels[1] > 0) {
        w.bits(levels[2], 6);
        w.bits(levels[3], 6);
    }
    w.bits(u32::from(filter.sharpness), 3);
    w.flag(filter.delta_enabled);
    if filter.delta_enabled {
        w.flag(false); // loop_filter_delta_update
    }
}

fn write_cdef(w: &mut BitWriter, cdef: &Cdef, planes: usize) {
    w.bits(u32::from(cdef.damping) - 3, 2);
    w.bits(u32::from(cdef.bits), 2);
    for (luma, chroma) in cdef.luma.iter().zip(&cdef.chroma).take(1 << cdef.bits) {
        for strength in [luma, chroma].into_iter().take(planes.min(2)) {
            w.bits(u32::from(strength.primary), 4);
            // There is no strength of 3.
            w.bits(u32::from(strength.secondary.min(3)), 2);
        }
    }
}

fn write_restoration(w: &mut BitWriter, planes: &[Restoration; 3], sequence: &SequenceHeader) {
    let planes = &planes[..sequence.planes()];
    for plane in planes {
        w.bits(
            match plane.kind {
                RestorationKind::None => 0,
                RestorationKind::Switchable => 1,
                RestorationKind::Wiener => 2,
                RestorationKind::SelfGuided => 3,
            },
            2,
        );
    }
    let is_used = |plane: &Restoration| plane.kind != RestorationKind::None;
    if !planes.iter().any(is_used) {
        return;
    }
    let size = planes[0].unit_size_log2;
    if !sequence.superblock_128 {
        w.flag(size > 6);
    }
    if size > 6 {
        w.flag(size > 7);
    }
    if sequence.info.layout == ChromaLayout::Yuv420 && planes[1..].iter().any(is_used) {
        w.flag(planes[1].unit_size_log2 < size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::encode::{key_frame_header, sequence_header};
    use crate::header::{CdefStrength, ColorInfo, FrameSize, ParsedHeader};

    const COLOR: ColorInfo = ColorInfo {
        primaries: 9,
        transfer: 16,
        matrix: 9,
        full_range: true,
        chroma_position: ChromaPosition::Unknown,
    };

    #[test]
    fn sequence_headers_can_be_read_again() {
        use ChromaLayout::*;
        for (width, height) in [(1, 1), (7, 300), (1920, 1080), (65536, 65536)] {
            for bit_depth in [8, 10, 12] {
                for layout in [Monochrome, Yuv420, Yuv422, Yuv444] {
                    let size = FrameSize::new(width, height);
                    let sequence = sequence_header(&size, bit_depth, layout, COLOR);
                    let data = write_sequence(&sequence);
                    assert_eq!(SequenceHeader::parse(&data), Ok(sequence));
                }
            }
        }
        let unknown = ColorInfo::default();
        let vertical = ColorInfo { chroma_position: ChromaPosition::Vertical, ..unknown };
        let srgb = ColorInfo { primaries: 1, transfer: 13, matrix: 0, ..COLOR };
        for (color, layout) in [(unknown, Yuv420), (vertical, Yuv420), (srgb, Yuv444)] {
            let sequence = sequence_header(&FrameSize::new(64, 64), 8, layout, color);
            assert_eq!(SequenceHeader::parse(&write_sequence(&sequence)), Ok(sequence));
        }
    }

    /// Writes the header of a frame, and makes sure that the decoder reads the same.
    fn check(header: &FrameHeader, sequence: &SequenceHeader) {
        let mut writer = BitWriter::default();
        write_frame(&mut writer, header, sequence, None);
        let data = writer.finish();
        let mut reader = BitReader::new(&data);
        let parsed = FrameHeader::parse(&mut reader, sequence, &[None; 8], (0, 0), &mut 0);
        assert_eq!(parsed, Ok(ParsedHeader::New(Box::new(header.clone()))));
        assert!(reader.remaining_bytes().is_empty());
    }

    #[test]
    fn camera_motion_can_be_read_again() {
        let mut motions = vec![GlobalMotion::default()];
        let values = [-4096, -4095, -300, -7, -1, 0, 1, 8, 1000, 4096];
        for (i, value) in values.into_iter().enumerate() {
            let [right, down, turn] = [3, 5, 8].map(|step| values[(i + step) % values.len()] * 2);
            let scale = (1 << WARP_PRECISION) + 2 * value;
            let params = [right * 512, down * 512, scale, turn, -turn, scale];
            motions.push(GlobalMotion { kind: MotionKind::RotationZoom, params });
        }
        for motion in &motions {
            for previous in &motions {
                let mut writer = BitWriter::default();
                write_global_motion(&mut writer, motion, previous);
                let count = writer.count();
                assert_eq!(count_motion_bits(motion, previous), count);
                writer.bits(0b101, 3);
                let data = writer.finish();
                assert_eq!(data.len(), (count + 3).div_ceil(8));
                let mut reader = BitReader::new(&data);
                assert_eq!(GlobalMotion::parse(&mut reader, previous, true), Ok(*motion));
                assert_eq!(reader.bits(3), Ok(0b101));
            }
        }
    }

    #[test]
    fn frame_headers_can_be_read_again() {
        let layout = ChromaLayout::Yuv420;
        for (width, height) in [(1, 1), (4096, 64), (4097, 64), (4096, 2368), (65536, 65536)] {
            let size = FrameSize::new(width, height);
            let mut sequence = sequence_header(&size, 10, layout, COLOR);
            sequence.separate_uv_delta_q = width % 2 == 0;
            let mut header = key_frame_header(&sequence, size, 1);
            if header.tiles.count() > 1 {
                header.tiles.size_bytes = 3;
                header.tiles.context_update_tile = 1;
            }
            check(&header, &sequence);
            header.quantization = Quantization {
                base_index: 200,
                dc_delta: [-5, 63, 63],
                ac_delta: [0, -64, -64],
                matrix_levels: Some([1, 15, 15]),
            };
            header.loop_filter.levels = [0, 5, 63, 1];
            header.loop_filter.sharpness = 7;
            header.cdef = Cdef { damping: 6, bits: 1, ..Cdef::default() };
            header.cdef.luma[0] = CdefStrength { primary: 15, secondary: 4 };
            header.cdef.luma[1] = CdefStrength { primary: 0, secondary: 2 };
            header.cdef.chroma[1] = CdefStrength { primary: 7, secondary: 1 };
            header.tx_mode = TxMode::Select;
            header.reduced_tx_set = true;
            header.segmentation = Segmentation::with_quantizers(&[-255, -3, 0, 1, 255]);
            header.deltas = BlockDeltas { quantizer: true, ..BlockDeltas::default() };
            check(&header, &sequence);
            header.deltas.loop_filter = true;
            check(&header, &sequence);
            (header.deltas.loop_filter_shift, header.deltas.loop_filter_multi) = (3, true);
            check(&header, &sequence);
            use RestorationKind::{SelfGuided, Switchable, Wiener};
            let off = RestorationKind::None;
            for sizes in [(6, 6), (7, 7), (8, 8), (7, 6), (8, 7)] {
                // Color planes can only have another size if they are filtered.
                let kinds: &[_] = match sizes.0 == sizes.1 {
                    true => &[(Wiener, off, off), (off, SelfGuided, Switchable)],
                    false => &[(off, SelfGuided, Switchable), (Wiener, Wiener, off)],
                };
                for &(luma, u, v) in kinds {
                    header.restoration = [(luma, sizes.0), (u, sizes.1), (v, sizes.1)]
                        .map(|(kind, unit_size_log2)| Restoration { kind, unit_size_log2 });
                    check(&header, &sequence);
                }
            }
        }
    }

    #[test]
    fn frame_headers_for_text_can_be_read_again() {
        let size = FrameSize::new(700, 500);
        let mut sequence = sequence_header(&size, 8, ChromaLayout::Yuv444, COLOR);
        sequence.screen_content = Choice::PerFrame;
        for tx_mode in [TxMode::Largest, TxMode::Select] {
            let usual = FrameHeader { tx_mode, ..key_frame_header(&sequence, size, 100) };
            check(&usual, &sequence);
            let with_palettes = FrameHeader { screen_content: true, ..usual };
            check(&with_palettes, &sequence);
            // The header says nothing about filters if there are copies.
            let loop_filter = LoopFilter::default();
            check(&FrameHeader { intrabc: true, loop_filter, ..with_palettes }, &sequence);
        }
    }

    #[test]
    fn segments_can_be_read_again() {
        let usual = Segmentation::with_quantizers(&[-255, -3, 0, 1, 255]);
        let other = Segmentation::with_quantizers(&[-254, -3]);
        let none = Segmentation::default();
        let previous = [None, Some(&none), Some(&other), Some(&usual)];
        let sizes = previous.map(|previous| {
            for segmentation in [&usual, &other, &none] {
                let mut writer = BitWriter::default();
                write_segmentation(&mut writer, segmentation, previous);
                let data = writer.finish();
                let mut reader = BitReader::new(&data);
                assert_eq!(Segmentation::parse(&mut reader, previous), Ok(*segmentation));
            }
            let mut writer = BitWriter::default();
            write_segmentation(&mut writer, &usual, previous);
            writer.finish().len()
        });
        assert_eq!(sizes[3], 1);
        assert!(sizes[..3].iter().all(|&size| size > 10));
    }
}
