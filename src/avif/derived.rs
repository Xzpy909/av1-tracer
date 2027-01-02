//! Images that are put together from other finished images: overlays, and grids whose tiles are not just
//! AV1 images.

use super::boxes::{Item, Meta, Property, Reader};
use super::color::Alpha;
use super::raster::Raster;
use super::{check_transforms, finish_raster, Grid, Kept};
use super::{Image, MainImage, Options, Pixels, Settings};
use crate::error::{DecodeError, Result};
use crate::frame::Frame;
use crate::header::ColorInfo;
use crate::sample::Sample;

/// How many images can be inside of each other. More would hardly make sense, and an image that
/// contains itself has no end.
pub(super) const MAX_DEPTH: usize = 5;

/// How much work an image can take. A tiny file can use the same parts again and again, and so ask
/// for more than any computer can do.
pub(super) struct Budget {
    pixels: usize,
    bytes: usize,
}

impl Budget {
    pub fn new(meta: &Meta, options: &Options) -> Self {
        /// The parts can overlap, but only a few times.
        const MAX_LAYERS: usize = 4;
        /// Tiny images are always fine, even if they count as larger ones.
        const MIN_PIXELS: usize = 1 << 20;
        /// How often the data of the file can be used.
        const MAX_REUSE: usize = 16;
        Budget {
            pixels: options.max_pixels.saturating_mul(MAX_LAYERS).max(MIN_PIXELS),
            bytes: meta.file_size().saturating_mul(MAX_REUSE),
        }
    }

    pub fn add_pixels(&mut self, width: usize, height: usize) -> Result<()> {
        // Tiny images take some time too.
        let pixels = width.saturating_mul(height).max(4096);
        let rest = self.pixels.checked_sub(pixels);
        self.pixels = rest.ok_or(DecodeError::TooLarge)?;
        Ok(())
    }

    fn add_bytes(&mut self, bytes: usize) -> Result<()> {
        let rest = self.bytes.checked_sub(bytes);
        self.bytes = rest.ok_or(DecodeError::Unsupported("images that use so much data again"))?;
        Ok(())
    }
}

/// How images are put on a canvas.
struct Overlay {
    /// Red, green, blue and alpha with 16 bits.
    background: [u16; 4],
    width: usize,
    height: usize,
    /// The left and top edge of each image.
    places: Vec<[i64; 2]>,
}

impl Overlay {
    fn parse(data: &[u8], count: usize) -> Result<Self> {
        let mut r = Reader::new(data);
        if r.u8()? != 0 {
            return Err(DecodeError::Unsupported("the version of the overlay"));
        }
        let size = if r.u8()? & 1 == 1 { 4 } else { 2 };
        let background = [r.u16()?, r.u16()?, r.u16()?, r.u16()?];
        let (width, height) = (r.number(size)? as usize, r.number(size)? as usize);
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("the overlay has no size"));
        }
        let mut place = || {
            let value = r.number(size)?;
            Ok(if size == 2 { i64::from(value as i16) } else { i64::from(value as i32) })
        };
        let places = (0..count).map(|_| Ok([place()?, place()?])).collect::<Result<_>>()?;
        Ok(Overlay { background, width, height, places })
    }
}

/// How the parts of an image are put together.
enum Layout {
    Grid(Grid),
    Overlay(Overlay),
}

impl Layout {
    fn size(&self) -> (usize, usize) {
        match self {
            Layout::Grid(grid) => (grid.width, grid.height),
            Layout::Overlay(overlay) => (overlay.width, overlay.height),
        }
    }
}

impl<'m, 'a> MainImage<'m, 'a> {
    /// Whether the image consists of others that have to be finished first. Usual grids do not,
    /// because their tiles can be put together before the conversion to RGB.
    pub(super) fn is_composed(&self) -> bool {
        let is_simple = |&id: &u32| {
            let Ok(tile) = self.meta.item(id) else { return true };
            let mut properties = self.meta.properties(tile);
            &tile.kind == b"av01"
                && !properties.any(|property| matches!(property, Property::Transform(_)))
        };
        match &self.item.kind {
            b"iovl" => true,
            b"grid" => !self.meta.references(b"dimg", self.item.id).iter().all(is_simple),
            _ => false,
        }
    }

    /// Whether the finished image has transparency.
    pub(super) fn has_alpha(&self) -> Result<bool> {
        /// No real image has so many parts.
        const MAX_PARTS: usize = 1 << 18;
        self.find_alpha(0, &mut { MAX_PARTS })
    }

    fn find_alpha(&self, depth: usize, rest: &mut usize) -> Result<bool> {
        let count = self.meta.references(b"dimg", self.item.id).len() + 1;
        *rest = rest
            .checked_sub(count)
            .ok_or(DecodeError::Unsupported("images made of so many parts"))?;
        if self.alpha().is_some() {
            return Ok(true);
        }
        if !self.is_composed() {
            return Ok(false);
        }
        let (layout, parts) = self.layout(depth)?;
        if let Layout::Overlay(overlay) = layout {
            return Ok(overlay.background[3] < u16::MAX);
        }
        for part in parts {
            if MainImage::from_item(self.meta, part)?.find_alpha(depth + 1, rest)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Reads how the parts are put together.
    fn layout(&self, depth: usize) -> Result<(Layout, Vec<&'m Item<'a>>)> {
        if depth >= MAX_DEPTH {
            return Err(DecodeError::Unsupported("images inside of each other so many times"));
        }
        let parts = self.meta.references(b"dimg", self.item.id).iter();
        let parts = parts.map(|&id| self.meta.item(id)).collect::<Result<Vec<_>>>()?;
        if parts.is_empty() {
            return Err(DecodeError::Invalid("the image has no parts"));
        }
        let data = self.meta.data(self.item)?;
        let layout = match &self.item.kind {
            b"grid" => {
                let grid = Grid::parse(&data)?;
                if parts.len() != grid.rows * grid.columns {
                    return Err(DecodeError::Invalid("the image has a wrong number of tiles"));
                }
                Layout::Grid(grid)
            }
            _ => Layout::Overlay(Overlay::parse(&data, parts.len())?),
        };
        Ok((layout, parts))
    }

    /// Decodes all parts one after the other, and puts them together.
    pub(super) fn compose(
        &self,
        options: &Options,
        kept: &Kept,
        depth: usize,
        budget: &mut Budget,
    ) -> Result<Image> {
        let (layout, parts) = self.layout(depth)?;
        let (width, height) = layout.size();
        if width.saturating_mul(height) > options.max_pixels {
            return Err(DecodeError::TooLarge);
        }
        budget.add_pixels(width, height)?;
        let alpha = self.alpha_item().map(|item| self.decode_item(item, options, kept, None));
        let alpha = alpha.transpose()?;
        if let Some(alpha) = &alpha {
            budget.add_pixels(alpha.width(), alpha.height())?;
        }
        // The changes to a part always belong to the picture.
        let options_for_parts = Options { apply_transforms: true, ..options.clone() };
        let mut parts = parts.into_iter().map(|part| {
            let part = MainImage::from_item(self.meta, part)?;
            if !part.is_composed() {
                budget.add_bytes(part.data_size()?)?;
            }
            part.decode_part(&options_for_parts, kept, depth + 1, budget)
        });
        let first = parts.next().ok_or(DecodeError::Invalid("the image has no parts"))??;
        let facts = Image {
            pixels: Pixels::U8(Vec::new()),
            icc_profile: first.icc_profile.clone(),
            ..first
        };
        let parts = std::iter::once(Ok(first)).chain(parts);
        if facts.bit_depth == 8 {
            self.compose_with(&layout, &facts, parts, alpha.as_ref(), options, Pixels::U8)
        } else {
            self.compose_with(&layout, &facts, parts, alpha.as_ref(), options, Pixels::U16)
        }
    }

    /// The size of the compressed data of an image that is not composed.
    fn data_size(&self) -> Result<usize> {
        let size = |item: &Item| Ok(self.meta.data(item)?.len());
        match &self.item.kind {
            b"grid" => {
                let tiles = self.meta.references(b"dimg", self.item.id);
                tiles.iter().map(|&id| size(self.meta.item(id)?)).sum()
            }
            _ => size(self.item),
        }
    }

    /// `first` is the first part without its pixels. The result has the same bit depth.
    fn compose_with<T: Sample>(
        &self,
        layout: &Layout,
        first: &Image,
        parts: impl Iterator<Item = Result<Image>>,
        alpha: Option<&Frame>,
        options: &Options,
        wrap: fn(Vec<T>) -> Pixels,
    ) -> Result<Image> {
        let transforms: Vec<_> = self.transforms().filter(|_| options.apply_transforms).collect();
        check_transforms(&transforms)?;
        let (width, height) = layout.size();
        let mut canvas = Canvas::<T>::new(width, height, first.bit_depth);
        let (mut is_gray, mut has_alpha) = (true, false);
        if let Layout::Overlay(overlay) = layout {
            canvas.fill(overlay.background);
            let [red, green, blue, alpha] = overlay.background;
            (is_gray, has_alpha) = (red == green && green == blue, alpha < u16::MAX);
        }
        for (i, part) in parts.enumerate() {
            let part = part?;
            if !has_same_colors(&part, first) {
                return Err(DecodeError::Unsupported("images made of parts with different colors"));
            }
            is_gray &= part.channels < 3;
            match layout {
                Layout::Grid(grid) => {
                    let (tile_width, tile_height) = (part.width as usize, part.height as usize);
                    if (part.width, part.height) != (first.width, first.height) {
                        return Err(DecodeError::Invalid("the tiles do not fit together"));
                    }
                    if part.premultiplied_alpha != first.premultiplied_alpha {
                        return Err(DecodeError::Unsupported(
                            "tiles with different kinds of alpha",
                        ));
                    }
                    let fits = |count: usize, tile: usize, whole: usize| {
                        tile * count >= whole && tile * (count - 1) < whole
                    };
                    if !fits(grid.columns, tile_width, width)
                        || !fits(grid.rows, tile_height, height)
                    {
                        return Err(DecodeError::Invalid(
                            "the tiles do not fit the size of the image",
                        ));
                    }
                    let (row, column) = (i / grid.columns, i % grid.columns);
                    let place = [column * tile_width, row * tile_height].map(|place| place as i64);
                    canvas.put(&part, place, false);
                    has_alpha |= part.channels % 2 == 0;
                }
                Layout::Overlay(overlay) => canvas.put(&part, overlay.places[i], true),
            }
        }

        let is_overlay = matches!(layout, Layout::Overlay(_));
        let mut premultiplied_alpha = !is_overlay && first.premultiplied_alpha;
        if let Some(alpha) = alpha {
            canvas.set_alpha(&Alpha::new(alpha)?);
            has_alpha = true;
            premultiplied_alpha = self.is_premultiplied();
        }
        let (color, icc_profile) = self.colors()?;
        let settings = Settings {
            color: color.unwrap_or(first.color),
            icc_profile: icc_profile.or_else(|| first.icc_profile.clone()),
            transforms,
            premultiplied_alpha,
            threads: options.threads,
        };
        let raster = canvas.finish(is_gray && !options.rgba, has_alpha || options.rgba);
        finish_raster(raster, settings, first.bit_depth as u8, wrap)
    }

    /// The image with the transparency of the whole image.
    fn alpha_item(&self) -> Option<&'m Item<'a>> {
        let id = self.chain.iter().find_map(|item| self.meta.alpha(item.id))?;
        self.meta.item(id).ok()
    }
}

/// Whether the colors of two images mean the same. Without information, they are those of normal
/// screens.
fn has_same_colors(a: &Image, b: &Image) -> bool {
    let numbers = |color: &ColorInfo| {
        let known = |number: u8, usual: u8| if number == 2 { usual } else { number };
        (known(color.primaries, 1), known(color.transfer, 13))
    };
    a.icc_profile == b.icc_profile
        && (a.icc_profile.is_some() || numbers(&a.color) == numbers(&b.color))
}

/// The picture that the parts are put on. It has four channels.
struct Canvas<T> {
    raster: Raster<T>,
    bit_depth: u32,
}

impl<T: Sample> Canvas<T> {
    fn new(width: usize, height: usize, bit_depth: u32) -> Self {
        let samples = vec![T::default(); width * height * 4];
        Canvas { raster: Raster { width, height, channels: 4, samples }, bit_depth }
    }

    fn max(&self) -> u32 {
        (1 << self.bit_depth) - 1
    }

    /// Fills everything with a color that has 16 bits.
    fn fill(&mut self, color: [u16; 4]) {
        let max = self.max();
        let color = color.map(|sample| T::new(scale(sample, 0xffff, max).into()));
        self.raster.samples.chunks_exact_mut(4).for_each(|pixel| pixel.copy_from_slice(&color));
    }

    /// Puts an image at a place, which can be partly or completely outside. With `blend`, the canvas
    /// shows through where the image is transparent.
    fn put(&mut self, image: &Image, place: [i64; 2], blend: bool) {
        match &image.pixels {
            Pixels::U8(samples) => self.put_samples(image, samples, place, blend),
            Pixels::U16(samples) => self.put_samples(image, samples, place, blend),
        }
    }

    fn put_samples<S: Copy + Into<u16>>(
        &mut self,
        image: &Image,
        samples: &[S],
        [left, top]: [i64; 2],
        blend: bool,
    ) {
        // The part of the image that is on the canvas
        let find = |start: i64, size: u32, whole: usize| {
            let first = (-start).clamp(0, i64::from(size));
            let end = (whole as i64 - start).clamp(first, i64::from(size));
            (first as usize..end as usize, start.max(0) as usize)
        };
        let (columns, to_x) = find(left, image.width, self.raster.width);
        let (rows, to_y) = find(top, image.height, self.raster.height);
        if columns.is_empty() || rows.is_empty() {
            return;
        }
        let (channels, width) = (image.channels as usize, image.width as usize);
        let (own_max, max) = ((1u32 << image.bit_depth) - 1, self.max());
        for (y, row) in rows.enumerate() {
            let from =
                &samples[(row * width + columns.start) * channels..][..columns.len() * channels];
            let to = ((to_y + y) * self.raster.width + to_x) * 4;
            let to = &mut self.raster.samples[to..to + columns.len() * 4];
            for (to, from) in to.chunks_exact_mut(4).zip(from.chunks_exact(channels)) {
                let sample = |i: usize| scale(from[i].into(), own_max, max);
                let alpha = if channels % 2 == 0 { sample(channels - 1) } else { max as u16 };
                let color = if channels < 3 { [sample(0); 3] } else { [0, 1, 2].map(sample) };
                if !blend || u32::from(alpha) == max {
                    let [red, green, blue] = color;
                    to.copy_from_slice(
                        &[red, green, blue, alpha].map(|value| T::new(value.into())),
                    );
                } else if alpha > 0 || image.premultiplied_alpha {
                    let below = [to[0], to[1], to[2], to[3]].map(T::to_u16);
                    let pixel = mix(below, color, alpha, max, image.premultiplied_alpha);
                    to.copy_from_slice(&pixel.map(|value| T::new(value.into())));
                }
            }
        }
    }

    /// Leaves out the channels that are not needed.
    fn finish(self, is_gray: bool, has_alpha: bool) -> Raster<T> {
        let channels: &[usize] = match (is_gray, has_alpha) {
            (false, true) => return self.raster,
            (false, false) => &[0, 1, 2],
            (true, true) => &[0, 3],
            (true, false) => &[0],
        };
        let pixels = self.raster.samples.chunks_exact(4);
        let samples = pixels.flat_map(|pixel| channels.iter().map(|&channel| pixel[channel]));
        Raster { channels: channels.len(), samples: samples.collect(), ..self.raster }
    }

    /// Replaces the transparency.
    fn set_alpha(&mut self, alpha: &Alpha) {
        let Raster { width, height, .. } = self.raster;
        let mut line = vec![T::default(); width];
        for (y, row) in self.raster.samples.chunks_exact_mut(width * 4).enumerate() {
            alpha.fill(y, height, self.bit_depth as u8, &mut line);
            row.chunks_exact_mut(4).zip(&line).for_each(|(pixel, &alpha)| pixel[3] = alpha);
        }
    }
}

/// Changes the largest value of a sample.
fn scale(sample: u16, from: u32, to: u32) -> u16 {
    if from == to {
        return sample;
    }
    ((u64::from(sample) * u64::from(to) + u64::from(from / 2)) / u64::from(from)) as u16
}

/// Puts a color with transparency on another one. The result is not multiplied by its alpha.
fn mix(below: [u16; 4], color: [u16; 3], alpha: u16, max: u32, is_premultiplied: bool) -> [u16; 4] {
    let max = u64::from(max);
    let (alpha, below_alpha) = (u64::from(alpha), u64::from(below[3]));
    // Everything is multiplied by the square of the largest value.
    let rest = (max - alpha) * below_alpha;
    let sum = alpha * max + rest;
    let mut pixel = [0; 4];
    if sum == 0 {
        return pixel;
    }
    for (c, output) in pixel[..3].iter_mut().enumerate() {
        let own = u64::from(color[c]) * if is_premultiplied { max * max } else { alpha * max };
        let color = (own + u64::from(below[c]) * rest + sum / 2) / sum;
        *output = color.min(max) as u16;
    }
    pixel[3] = ((sum + max / 2) / max) as u16;
    pixel
}
