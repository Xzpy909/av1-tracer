//! How likely each value of each symbol is. The decoder adapts these numbers as it goes.

use crate::tables::coeff_cdfs::COEFFS;
use crate::tables::mode_cdfs::MODES;

/// A row with the probabilities of one symbol, or a collection of such rows.
trait Rows {
    /// Does something with each row.
    fn for_each(&mut self, work: &mut impl FnMut(&mut [u16]));
}

impl<const N: usize> Rows for [u16; N] {
    fn for_each(&mut self, work: &mut impl FnMut(&mut [u16])) {
        work(self);
    }
}

impl<T: Rows, const N: usize> Rows for [T; N] {
    fn for_each(&mut self, work: &mut impl FnMut(&mut [u16])) {
        self.iter_mut().for_each(|rows| rows.for_each(work));
    }
}

macro_rules! rows {
    ($(#[$doc:meta])* $name:ident { $($field:ident: $type:ty,)* }) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub(crate) struct $name {
            $(pub $field: $type,)*
        }

        impl Rows for $name {
            fn for_each(&mut self, work: &mut impl FnMut(&mut [u16])) {
                $(self.$field.for_each(work);)*
            }
        }
    };
}

rows! {
    /// Symbols that describe blocks. The names are those of the syntax elements in the
    /// specification.
    ModeCdfs {
        intra_frame_y_mode: [[[u16; 14]; 5]; 5],
        y_mode: [[u16; 14]; 4],
        uv_mode_without_cfl: [[u16; 14]; 13],
        uv_mode_with_cfl: [[u16; 15]; 13],
        angle_delta: [[u16; 8]; 8],
        intrabc: [u16; 3],
        partition_8: [[u16; 5]; 4],
        partition_16_to_64: [[[u16; 11]; 4]; 3],
        partition_128: [[u16; 9]; 4],
        segment_id: [[u16; 9]; 3],
        segment_id_predicted: [[u16; 3]; 3],
        tx_depth_8: [[u16; 3]; 3],
        tx_depth_16_to_64: [[[u16; 4]; 3]; 3],
        txfm_split: [[u16; 3]; 21],
        filter_intra: [[u16; 3]; 22],
        filter_intra_mode: [u16; 6],
        interp_filter: [[u16; 4]; 16],
        motion_mode: [[u16; 4]; 22],
        new_mv: [[u16; 3]; 6],
        zero_mv: [[u16; 3]; 2],
        ref_mv: [[u16; 3]; 6],
        drl_mode: [[u16; 3]; 3],
        compound_mode: [[u16; 9]; 8],
        is_inter: [[u16; 3]; 4],
        comp_mode: [[u16; 3]; 5],
        skip_mode: [[u16; 3]; 3],
        skip: [[u16; 3]; 3],
        comp_ref_type: [[u16; 3]; 5],
        uni_comp_ref: [[[u16; 3]; 3]; 3],
        comp_ref: [[[u16; 3]; 3]; 3],
        comp_bwd_ref: [[[u16; 3]; 2]; 3],
        single_ref: [[[u16; 3]; 6]; 3],
        mv: [MvCdfs; 2],
        palette_y_mode: [[[u16; 3]; 3]; 7],
        palette_uv_mode: [[u16; 3]; 2],
        palette_y_size: [[u16; 8]; 7],
        palette_uv_size: [[u16; 8]; 7],
        palette_y_color: [[[u16; 9]; 5]; 7],
        palette_uv_color: [[[u16; 9]; 5]; 7],
        delta_q: [u16; 5],
        delta_lf: [u16; 5],
        delta_lf_multi: [[u16; 5]; 4],
        intra_tx_type_1: [[[u16; 8]; 13]; 2],
        intra_tx_type_2: [[[u16; 6]; 13]; 3],
        inter_tx_type_1: [[u16; 17]; 2],
        inter_tx_type_2: [u16; 13],
        inter_tx_type_3: [[u16; 3]; 4],
        use_obmc: [[u16; 3]; 22],
        inter_intra: [[u16; 3]; 3],
        inter_intra_mode: [[u16; 5]; 3],
        wedge_inter_intra: [[u16; 3]; 22],
        wedge_index: [[u16; 17]; 22],
        comp_group_idx: [[u16; 3]; 6],
        compound_idx: [[u16; 3]; 6],
        compound_type: [[u16; 3]; 22],
        cfl_sign: [u16; 9],
        cfl_alpha: [[u16; 17]; 6],
        use_wiener: [u16; 3],
        use_sgrproj: [u16; 3],
        restoration_type: [u16; 4],
    }
}

rows! {
    /// Symbols of motion vectors.
    MvCdfs {
        joint: [u16; 5],
        components: [MvComponentCdfs; 2],
    }
}

rows! {
    /// Symbols of the vertical or horizontal part of a motion vector.
    MvComponentCdfs {
        sign: [u16; 3],
        class: [u16; 12],
        class0_bit: [u16; 3],
        class0_fr: [[u16; 5]; 2],
        class0_hp: [u16; 3],
        bits: [[u16; 3]; 10],
        fr: [u16; 5],
        hp: [u16; 3],
    }
}

rows! {
    /// Symbols of transform coefficients.
    CoeffCdfs {
        all_zero: [[[u16; 3]; 13]; 5],
        eob_pt_16: [[[u16; 6]; 2]; 2],
        eob_pt_32: [[[u16; 7]; 2]; 2],
        eob_pt_64: [[[u16; 8]; 2]; 2],
        eob_pt_128: [[[u16; 9]; 2]; 2],
        eob_pt_256: [[[u16; 10]; 2]; 2],
        eob_pt_512: [[u16; 11]; 2],
        eob_pt_1024: [[u16; 12]; 2],
        eob_extra: [[[[u16; 3]; 9]; 2]; 5],
        dc_sign: [[[u16; 3]; 3]; 2],
        coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
        coeff_base: [[[[u16; 5]; 42]; 2]; 5],
        coeff_br: [[[[u16; 5]; 21]; 2]; 5],
    }
}

/// The probabilities of all symbols.
#[derive(Clone)]
pub(crate) struct Cdfs {
    pub modes: ModeCdfs,
    pub coeffs: CoeffCdfs,
}

impl Cdfs {
    /// The numbers to start with, given the quantizer index of the frame.
    pub fn new(base_index: u8) -> Self {
        let set = match base_index {
            0..=20 => 0,
            21..=60 => 1,
            61..=120 => 2,
            _ => 3,
        };
        Cdfs { modes: MODES.clone(), coeffs: COEFFS[set].clone() }
    }

    fn for_each(&mut self, mut work: impl FnMut(&mut [u16])) {
        self.modes.for_each(&mut work);
        self.coeffs.for_each(&mut work);
    }

    /// Sets the number at the end of each row, which counts how often it was used, to zero.
    pub fn reset_counters(&mut self) {
        self.for_each(|row| row[row.len() - 1] = 0);
    }

    /// Where the numbers start in memory.
    pub fn address(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    /// The place of a row that starts at an address, for [`to_list`](Self::to_list).
    #[inline(always)]
    pub fn place(row: &[u16], address: usize) -> usize {
        (row.as_ptr().addr() - address) / size_of::<u16>()
    }

    /// Copies all numbers into a list, in the order that they have in memory.
    pub fn to_list(&self) -> Vec<u16> {
        let mut list = vec![0; size_of::<Self>() / size_of::<u16>()];
        let mut copy = Box::new(self.clone());
        let address = copy.address();
        copy.for_each(|row| list[Self::place(row, address)..][..row.len()].copy_from_slice(row));
        list
    }

    /// Takes all numbers from such a list.
    pub fn take_from(&mut self, list: &[u16]) {
        let address = self.address();
        self.for_each(|row| row.copy_from_slice(&list[Self::place(row, address)..][..row.len()]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_have_all_numbers() {
        let cdfs = Cdfs::new(0);
        let list = cdfs.to_list();
        let row = &cdfs.coeffs.coeff_br[4][1][20];
        assert_eq!(list[Cdfs::place(row, cdfs.address())..][..row.len()], *row);

        let mut others = Cdfs::new(255);
        assert!(others.to_list() != list);
        others.take_from(&list);
        assert!(others.to_list() == list);
        assert_eq!(others.coeffs.coeff_br, cdfs.coeffs.coeff_br);
        assert_eq!(others.modes.skip, cdfs.modes.skip);
    }

    /// Symbols with four values need this, see [`Four`](crate::symbol::Four).
    #[test]
    fn parts_are_neither_0_nor_everything() {
        for base_index in [0, 50, 100, 255] {
            let mut count = 0;
            let mut check = |row: &[u16]| {
                assert!(row[..3].iter().all(|part| (1..1 << 15).contains(part)), "{row:?}");
                count += 1;
            };
            let mut cdfs = Cdfs::new(base_index);
            let palettes = [&cdfs.modes.palette_y_color, &cdfs.modes.palette_uv_color];
            palettes.iter().flat_map(|rows| &rows[2]).for_each(|row| check(row));
            cdfs.for_each(|row| {
                if row.len() == 5 {
                    check(row);
                }
            });
            assert!(count > 600, "{count}");
        }
    }
}
