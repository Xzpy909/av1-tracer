//! Decodes and encodes AVIF images: files that hold pictures compressed with AV1.
//!
//! ```
//! use av1_tracer::avif::{self, Pixels};
//!
//! # let file = include_bytes!("../../tests/data/photo.avif");
//! let image = avif::decode(file)?;
//! println!("{} x {}, {} channels", image.width, image.height, image.channels);
//! match image.pixels {
//!     Pixels::U8(samples) => println!("the first sample is {}", samples[0]),
//!     Pixels::U16(samples) => println!("the first of {} bits is {}", image.bit_depth, samples[0]),
//! }
//! # Ok::<(), av1_tracer::DecodeError>(())
//! ```
//!
//! [`Animation`] decodes animated images, and [`encode`] makes files. A [`GainMap`] turns an image
//! into its version for HDR screens. [`jpeg`] reads photos with everything that belongs to them.

mod animation;
mod boxes;
pub(crate) mod color;
mod derived;
mod encode;
mod from_rgb;
mod gain_map;
pub mod jpeg;
pub(crate) mod light;
mod profile;
mod raster;
mod write;

use crate::decoder::{default_threads, Decoder};
use crate::error::{DecodeError, Result};
use crate::frame::{AnyTaker, FindTaker, Frame, Picture};
use crate::header::{ChromaLayout, ColorInfo, FrameSize};
use crate::obu::{read_obu, ObuKind};
use crate::sample::Sample;
use crate::threads::in_parallel;
use boxes::{Colors, Item, Kind, Meta, Property, Reader, Transform};
use color::{Alpha, Direct};
use derived::Budget;
use gain_map::Facts;
use raster::Raster;
use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

/// A plane of an image.
type Samples = crate::grid::Grid<u16>;

pub use crate::encode::{ImageContent, ImageFormat, ImageProgress};
pub use animation::{Animation, AnimationFrame, Frames};
pub use encode::{encode, encode_with_progress, EncodeOptions};
pub use gain_map::{GainMap, GainMapChannel, GainMapOptions};

/// Settings for [`decode_with`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Options {
    /// The largest number of pixels to accept, by default 2^28 (268 megapixels). Larger images give
    /// [`DecodeError::TooLarge`].
    ///
    /// The size is in the header, so a tiny damaged file can ask for a lot of memory.
    pub max_pixels: usize,
    /// Convert images with more than 8 bits per sample to 8 bits. Off by default.
    pub eight_bit: bool,
    /// Rotate, flip and crop the image as the file says. On by default.
    pub apply_transforms: bool,
    /// How to enlarge the color planes, which are often smaller than the image.
    pub upsampling: Upsampling,
    /// Largest number of threads to use, by default one per CPU core. Use 1 if the program already
    /// decodes several files at once. The result does not depend on it.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            max_pixels: 1 << 28,
            eight_bit: false,
            apply_transforms: true,
            upsampling: Upsampling::default(),
            threads: default_threads(),
        }
    }
}

/// How to enlarge the color planes to the size of the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Upsampling {
    /// Mixes the color samples around each pixel.
    #[default]
    Bilinear,
    /// Repeats the color samples. This is faster, but the edges of colored areas look like stairs.
    Nearest,
}

/// The samples of an [`Image`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pixels {
    /// For images with 8 bits per sample.
    U8(Vec<u8>),
    /// For images with 10 or 12 bits per sample. The largest value is `(1 << bit_depth) - 1`. To
    /// encode them, there can be up to 16 bits.
    U16(Vec<u16>),
}

/// An image that was decoded, or one to encode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// 1 for gray, or 3 for red, green and blue. If there is transparency (alpha), it comes last, so
    /// this is 2 or 4 then.
    pub channels: u32,
    /// The number of bits per sample.
    pub bit_depth: u32,
    /// The samples of each pixel follow each other, and so do the rows, without gaps.
    pub pixels: Pixels,
    /// Whether the colors are already multiplied by alpha.
    pub premultiplied_alpha: bool,
    /// The meaning of the colors. The pixels are RGB with these primaries and this transfer
    /// function. They are not converted to the colors of a screen.
    pub color: ColorInfo,
    /// The ICC color profile. If there is one, use it instead of `color`.
    pub icc_profile: Option<Vec<u8>>,
}

impl Image {
    /// An image to encode, with 8 bits per sample and the usual colors of screens (sRGB). `samples`
    /// has the channels of each pixel, row by row and without gaps.
    pub fn srgb(width: u32, height: u32, channels: u32, samples: Vec<u8>) -> Self {
        Image {
            width,
            height,
            channels,
            bit_depth: 8,
            pixels: Pixels::U8(samples),
            premultiplied_alpha: false,
            color: ColorInfo::SRGB,
            icc_profile: None,
        }
    }
}

/// What a file says about its image. This is known without decoding it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    /// The width in pixels, after rotating and cropping.
    pub width: u32,
    /// The height in pixels, after rotating and cropping.
    pub height: u32,
    /// The number of bits per sample.
    pub bit_depth: u32,
    /// Whether there is transparency.
    pub has_alpha: bool,
    /// Whether the file also holds an animation, which [`Animation`] decodes.
    pub is_animated: bool,
    /// Whether there is a gain map for HDR screens, which [`decode_gain_map`] decodes.
    pub has_gain_map: bool,
    /// The meaning of the colors, if the file says it outside of the AV1 data.
    pub color: Option<ColorInfo>,
    /// The ICC color profile.
    pub icc_profile: Option<Vec<u8>>,
}

/// Decodes the main image of a file. For animations this is usually the first frame.
pub fn decode(file: &[u8]) -> Result<Image, DecodeError> {
    decode_with(file, &Options::default())
}

/// Decodes the main image of a file with other settings.
pub fn decode_with(file: &[u8], options: &Options) -> Result<Image, DecodeError> {
    if let Some(meta) = find_meta(file)? {
        return MainImage::find(&meta)?.decode(options);
    }
    let animation = Animation::open_with(file, options)?;
    let first = animation.frames().next();
    Ok(first.ok_or(DecodeError::Invalid("the animation has no frames"))??.image)
}

/// Decodes the gain map of the main image, which leads to a version for other screens. Gives nothing
/// if the file has none.
pub fn decode_gain_map(file: &[u8]) -> Result<Option<GainMap>, DecodeError> {
    decode_gain_map_with(file, &Options::default())
}

/// Decodes the gain map with other settings. They are about the map as an image, so use the same
/// value of [`Options::apply_transforms`] as for the main image.
pub fn decode_gain_map_with(
    file: &[u8],
    options: &Options,
) -> Result<Option<GainMap>, DecodeError> {
    let Some(meta) = find_meta(file)? else { return Ok(None) };
    let main = MainImage::find(&meta)?;
    let Some((tone_map, map)) = main.gain_map() else { return Ok(None) };
    meta.check_properties(tone_map)?;
    let Facts { channels, base_headroom, alternate_headroom, has_base_primaries } =
        Facts::parse(&meta.data(tone_map)?)?;
    let image = MainImage::from_item(&meta, map)?.decode(options)?;
    let alternate = MainImage::from_item(&meta, tone_map)?;
    let (color, icc_profile) = alternate.colors()?;
    let bit_depth = meta.properties(tone_map).find_map(|property| match property {
        Property::Bits(bit_depth) => Some(u32::from(*bit_depth)),
        _ => None,
    });
    let gain_map = GainMap {
        channels,
        base_headroom,
        alternate_headroom,
        has_base_primaries,
        color: color.unwrap_or_default(),
        icc_profile,
        bit_depth: bit_depth.unwrap_or(image.bit_depth),
        image,
    };
    gain_map.check().map_err(DecodeError::Invalid)?;
    Ok(Some(gain_map))
}

/// Reads the size and other facts about the main image, without decoding it.
pub fn read_info(file: &[u8]) -> Result<ImageInfo, DecodeError> {
    let animation = Animation::open(file);
    let Some(meta) = find_meta(file)? else { return Ok(animation?.info()) };
    let is_animated = animation.is_ok_and(|animation| animation.frame_count() > 1);
    Ok(ImageInfo { is_animated, ..MainImage::find(&meta)?.info()? })
}

/// Reads the Exif data of the main image, such as the settings of the camera.
///
/// It begins with the letters `II` or `MM`, as programs for Exif data expect it. Ignore the
/// orientation in it: AVIF files store that somewhere else, and [`decode`] has already applied it.
pub fn read_exif(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    let Some(meta) = find_meta(file)? else { return Ok(None) };
    let Some(item) = find_description(&meta, |item| &item.kind == b"Exif") else {
        return Ok(None);
    };
    let data = meta.data(item)?;
    let mut r = Reader::new(&data);
    let skipped = r.u32()?;
    r.bytes(skipped as usize)?;
    Ok(Some(r.rest().to_vec()))
}

/// Reads the XMP data of the main image, which is XML text.
pub fn read_xmp(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    let Some(meta) = find_meta(file)? else { return Ok(None) };
    let is_xmp = |item: &Item| &item.kind == b"mime" && item.content_type == b"application/rdf+xml";
    let item = find_description(&meta, is_xmp);
    item.map(|item| Ok(meta.data(item)?.into_owned())).transpose()
}

/// Finds metadata that belongs to the main image.
fn find_description<'m, 'a>(
    meta: &'m Meta<'a>,
    is_wanted: impl Fn(&Item) -> bool,
) -> Option<&'m Item<'a>> {
    let mut items = meta.items().filter(|item| is_wanted(item));
    items.find(|item| meta.references(b"cdsc", item.id).contains(&meta.primary))
}

/// Finds a box at the outermost level of a file.
fn find_box<'a>(file: &'a [u8], wanted: &Kind) -> Result<Option<Reader<'a>>> {
    let mut r = Reader::new(file);
    if !matches!(r.next_box(), Ok((kind, _)) if &kind == b"ftyp") {
        return Err(DecodeError::Invalid("this is not an AVIF file"));
    }
    while !r.is_empty() {
        let (kind, content) = r.next_box()?;
        if &kind == wanted {
            return Ok(Some(content));
        }
    }
    Ok(None)
}

/// Reads the list of images of a file. Files with nothing but an animation do not have one.
fn find_meta(file: &[u8]) -> Result<Option<Meta<'_>>> {
    find_box(file, b"meta")?.map_or(Ok(None), |content| Meta::parse(file, content))
}

/// The main image of a file, or another one of its images, and what the file says about it.
struct MainImage<'m, 'a> {
    meta: &'m Meta<'a>,
    /// The image itself.
    item: &'m Item<'a>,
    /// Images that only stand for another one with other properties, from the outside to the inside.
    /// The last one is `item`.
    chain: Vec<&'m Item<'a>>,
}

impl<'m, 'a> MainImage<'m, 'a> {
    fn find(meta: &'m Meta<'a>) -> Result<Self> {
        Self::from_item(meta, meta.item(meta.primary)?)
    }

    fn from_item(meta: &'m Meta<'a>, mut item: &'m Item<'a>) -> Result<Self> {
        /// More would hardly make sense.
        const MAX_CHAIN: usize = 5;
        let mut chain = vec![item];
        while &item.kind == b"iden" {
            let &[source] = meta.references(b"dimg", item.id) else {
                return Err(DecodeError::Invalid("a derived image needs exactly one source"));
            };
            item = meta.item(source)?;
            chain.push(item);
            if chain.len() > MAX_CHAIN {
                return Err(DecodeError::Unsupported("images derived from each other many times"));
            }
        }
        for item in &chain {
            meta.check_properties(item)?;
        }
        Ok(MainImage { meta, item, chain })
    }

    /// All properties of the image. The outer images come first.
    fn properties(&self) -> impl Iterator<Item = &'m Property<'a>> + '_ {
        self.chain.iter().flat_map(|item| self.meta.properties(item))
    }

    /// The first tile or part, or the image itself if it is not put together from others.
    fn first_tile(&self) -> Result<&'m Item<'a>> {
        let mut item = self.item;
        for _ in 0..derived::MAX_DEPTH {
            match (&item.kind, self.meta.references(b"dimg", item.id)) {
                (b"grid" | b"iovl" | b"iden", &[first, ..]) => item = self.meta.item(first)?,
                _ => break,
            }
        }
        Ok(item)
    }

    /// The color information for the image, or for its first tile.
    fn colors(&self) -> Result<(Option<ColorInfo>, Option<Vec<u8>>)> {
        let tile = self.first_tile()?;
        let properties = || self.properties().chain(self.meta.properties(tile));
        let numbers = properties().find_map(|property| match property {
            Property::Colors(Colors::Numbers(color)) => Some(*color),
            _ => None,
        });
        let profile = properties().find_map(|property| match property {
            Property::Colors(Colors::IccProfile(profile)) => Some(profile.to_vec()),
            _ => None,
        });
        Ok((numbers, profile))
    }

    /// Changes to the picture by all images of the chain, in the order in which they are applied.
    fn transforms(&self) -> impl Iterator<Item = &'m Transform> + '_ {
        self.transforms_of(&self.chain)
    }

    fn transforms_of<'c>(
        &self,
        chain: &'c [&'m Item<'a>],
    ) -> impl Iterator<Item = &'m Transform> + 'c {
        let meta = self.meta;
        let properties = chain.iter().rev().flat_map(|item| meta.properties(item));
        properties.filter_map(|property| match property {
            Property::Transform(transform) => Some(transform),
            _ => None,
        })
    }

    /// The width and height that the file tells, after all changes.
    fn size(&self) -> Result<(usize, usize)> {
        let sizes = self.chain.iter().map(|item| {
            self.meta.properties(item).find_map(|property| match property {
                &Property::Size(width, height) if width > 0 && height > 0 => Some((width, height)),
                _ => None,
            })
        });
        let size = sizes.enumerate().find_map(|(i, size)| Some((i, size?)));
        let (i, (width, height)) =
            size.ok_or(DecodeError::Invalid("the size of the image is missing"))?;
        // The size of a derived image already includes the changes to its source.
        let mut transforms = self.transforms_of(&self.chain[..=i]);
        transforms.try_fold((width as usize, height as usize), |(width, height), transform| {
            transform.new_size(width, height)
        })
    }

    /// The images that hold the transparency: one, or one for each tile.
    fn alpha(&self) -> Option<Layers<'m, 'a>> {
        let whole = self.chain.iter().find_map(|item| self.meta.alpha(item.id));
        if let Some(alpha) = whole {
            return self.meta.item(alpha).ok().map(Layers::Item);
        }
        if &self.item.kind != b"grid" {
            return None;
        }
        let tiles = self.meta.references(b"dimg", self.item.id);
        let alpha = |&tile: &u32| self.meta.item(self.meta.alpha(tile)?).ok();
        let tiles: Option<Vec<_>> = tiles.iter().map(alpha).collect();
        tiles.filter(|tiles| !tiles.is_empty()).map(Layers::Tiles)
    }

    /// What leads to the version for other screens: the image that stands for this version, and the
    /// gain map.
    fn gain_map(&self) -> Option<(&'m Item<'a>, &'m Item<'a>)> {
        self.meta.gain_map(&self.chain)
    }

    fn info(&self) -> Result<ImageInfo> {
        let (width, height) = self.size()?;
        let (color, icc_profile) = self.colors()?;
        let config = self.meta.properties(self.first_tile()?).find_map(|property| match property {
            Property::Av1Config(config) => Some(config),
            _ => None,
        });
        let config = config.ok_or(DecodeError::Invalid("the AV1 configuration is missing"))?;
        let bit_depth = match &color {
            Some(color) => color::rgb_depth(config.layout, config.bit_depth, color),
            None => config.bit_depth,
        };
        Ok(ImageInfo {
            width: width as u32,
            height: height as u32,
            bit_depth: u32::from(bit_depth),
            has_alpha: self.has_alpha()?,
            is_animated: false,
            has_gain_map: self.gain_map().is_some(),
            color,
            icc_profile,
        })
    }

    fn decode(&self, options: &Options) -> Result<Image> {
        self.decode_part(options, 0, &mut Budget::new(self.meta, options))
    }

    /// Decodes the image. `depth` tells how many others it is a part of.
    fn decode_part(&self, options: &Options, depth: usize, budget: &mut Budget) -> Result<Image> {
        if self.is_composed() {
            return self.compose(options, depth, budget);
        }
        let alpha = self.alpha();
        let (color, icc_profile) = self.colors()?;
        // Without transparency, the pixels can be made while the frame is drawn.
        let direct = Arc::new(OnceLock::new());
        let taker = alpha.is_none().then(|| find_direct(color, options, direct.clone()));
        // The color planes and the alpha plane are independent.
        let parts = [Some((Layers::Item(self.item), taker)), alpha.map(|alpha| (alpha, None))];
        let decode = |(part, taker)| match part {
            Layers::Item(item) => self.decode_item(item, options, taker),
            Layers::Tiles(tiles) => self.decode_grid(self.item, &tiles, options),
        };
        let parts = parts.into_iter().flatten().collect();
        let mut frames = in_parallel(options.threads, parts, decode).into_iter();
        let frame = frames.next().ok_or(DecodeError::Invalid("the image has no data"))??;
        let alpha = frames.next().transpose()?;
        for frame in [Some(&frame), alpha.as_ref()].into_iter().flatten() {
            budget.add_pixels(frame.width(), frame.height())?;
        }
        let color = color.unwrap_or(frame.color());
        let transforms: Vec<_> = self.transforms().filter(|_| options.apply_transforms).collect();
        let premultiplied_alpha = self.is_premultiplied();
        let threads = options.threads;
        let settings = Settings { color, icc_profile, transforms, premultiplied_alpha, threads };
        if let Some(direct) = direct.get() {
            return direct.finish(&frame, settings);
        }
        finish(&frame, alpha.as_ref(), settings, options)
    }

    /// Whether the colors are already multiplied by the alpha image that belongs to them.
    fn is_premultiplied(&self) -> bool {
        self.chain.iter().any(|item| {
            let alpha = self.meta.alpha(item.id);
            alpha.is_some_and(|id| self.meta.references(b"prem", item.id).contains(&id))
        })
    }

    /// Decodes an image that is stored as AV1, or as a grid of such images. `taker` may take the
    /// samples of the frame.
    fn decode_item(
        &self,
        item: &Item,
        options: &Options,
        taker: Option<Box<FindTaker>>,
    ) -> Result<Frame> {
        match &item.kind {
            b"av01" => {
                let data = self.meta.data(item)?;
                decode_av1(self.meta, item, &data, options.max_pixels, options.threads, taker)
            }
            b"grid" => {
                let tiles = self.meta.references(b"dimg", item.id).iter();
                let tiles = tiles.map(|&id| self.meta.item(id)).collect::<Result<Vec<_>>>()?;
                self.decode_grid(item, &tiles, options)
            }
            _ => Err(DecodeError::Unsupported("this kind of image")),
        }
    }

    /// Decodes tiles, and puts them together as `grid` says.
    fn decode_grid(&self, grid: &Item, tiles: &[&Item], options: &Options) -> Result<Frame> {
        self.meta.check_properties(grid)?;
        let data = self.meta.data(grid)?;
        let grid = Grid::parse(&data)?;
        if tiles.len() != grid.rows * grid.columns {
            return Err(DecodeError::Invalid("the image has a wrong number of tiles"));
        }
        if grid.width.saturating_mul(grid.height) > options.max_pixels {
            return Err(DecodeError::TooLarge);
        }
        if tiles.iter().any(|tile| &tile.kind != b"av01") {
            return Err(DecodeError::Unsupported("tiles that are not AV1 images"));
        }
        // Tiles for the colors do not come here then, but those for the transparency do.
        let mut properties = tiles.iter().flat_map(|tile| self.meta.properties(tile));
        if properties.any(|property| matches!(property, Property::Transform(_))) {
            return Err(DecodeError::Unsupported("tiles that are turned"));
        }
        let mut whole = None;
        let mut first: Option<Frame> = None;
        let mut data = tiles.iter().zip(self.meta.tile_data(tiles)?).enumerate();
        // Reading a tile takes one thread, so it is best to decode some at the same time. Not all
        // of them, because this keeps their samples in memory.
        let count = options.threads.clamp(1, 16).min(tiles.len());
        let threads = options.threads.div_ceil(count);
        loop {
            let group: Vec<_> = data.by_ref().take(count).collect();
            if group.is_empty() {
                break;
            }
            let decode = |(i, (tile, data)): (usize, (&&Item, Cow<[u8]>))| {
                (i, decode_av1(self.meta, tile, &data, options.max_pixels, threads, None))
            };
            for (i, tile) in in_parallel(count, group, decode) {
                let tile = tile?;
                let first = first.get_or_insert_with(|| tile.clone());
                let format = |frame: &Frame| {
                    (frame.width(), frame.height(), frame.bit_depth(), frame.layout())
                };
                if format(&tile) != format(first) {
                    return Err(DecodeError::Invalid("the tiles of the image do not fit together"));
                }
                grid.check_tile(first)?;
                let size = FrameSize::new(grid.width, grid.height);
                let whole = whole.get_or_insert_with(|| empty_planes(size, first.layout()));
                let (row, column) = (i / grid.columns, i % grid.columns);
                let mut buffer = Vec::new();
                for (plane, output) in tile.planes().zip(whole) {
                    let (top, left) = (row * plane.height(), column * plane.width());
                    let width = plane.width().min(output.columns().end - left);
                    let rows = plane.height().min(output.rows().end - top);
                    for y in 0..rows {
                        let samples = plane.read_row(y, &mut buffer);
                        output
                            .row_mut(top + y, left..left + width)
                            .copy_from_slice(&samples[..width]);
                    }
                }
            }
        }
        let (Some(planes), Some(first)) = (whole, first) else {
            return Err(DecodeError::Invalid("the image has no tiles"));
        };
        let size = FrameSize::new(grid.width, grid.height);
        let (depth, layout, color) = (first.bit_depth(), first.layout(), first.color());
        Ok(Frame { picture: Arc::new(Picture::from_planes(size, depth, layout, color, planes)) })
    }
}

/// Makes room for the samples of an image.
fn empty_planes(size: FrameSize, layout: ChromaLayout) -> Vec<Samples> {
    let planes = (0..layout.planes()).map(|plane| {
        let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
        let (width, height) = size.plane_size(shift_x, shift_y);
        Samples::new(0..height, 0..width, 0)
    });
    planes.collect()
}

/// The images for the transparency.
enum Layers<'m, 'a> {
    Item(&'m Item<'a>),
    /// Tiles in the same places as those of the main image.
    Tiles(Vec<&'m Item<'a>>),
}

/// How tiles are put together.
struct Grid {
    rows: usize,
    columns: usize,
    /// The size of the whole image. The last tiles may go beyond it.
    width: usize,
    height: usize,
}

impl Grid {
    fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        if r.u8()? != 0 {
            return Err(DecodeError::Unsupported("the version of the grid"));
        }
        let size = if r.u8()? & 1 == 1 { 4 } else { 2 };
        let (rows, columns) = (usize::from(r.u8()?) + 1, usize::from(r.u8()?) + 1);
        let (width, height) = (r.number(size)? as usize, r.number(size)? as usize);
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("the grid has no size"));
        }
        Ok(Grid { rows, columns, width, height })
    }

    /// Tiles have to cover the image, and no tile may be completely outside of it. Two tiles cannot
    /// share a color sample.
    fn check_tile(&self, tile: &Frame) -> Result<()> {
        let (shift_x, shift_y) = match tile.layout() {
            ChromaLayout::Monochrome => (0, 0),
            layout => layout.shifts(),
        };
        let fits = |count: usize, tile: usize, whole: usize, shift: usize| {
            let covers = tile * count >= whole && tile * (count - 1) < whole;
            covers && (count == 1 || tile >> shift << shift == tile)
        };
        if fits(self.columns, tile.width(), self.width, shift_x)
            && fits(self.rows, tile.height(), self.height, shift_y)
        {
            Ok(())
        } else {
            Err(DecodeError::Invalid("the tiles do not fit the size of the image"))
        }
    }
}

/// Decodes the data of an image that is stored as AV1. `taker` may take the samples of the frame.
fn decode_av1(
    meta: &Meta,
    item: &Item,
    data: &[u8],
    max_pixels: usize,
    threads: usize,
    taker: Option<Box<FindTaker>>,
) -> Result<Frame> {
    meta.check_properties(item)?;
    let mut decoder = Decoder::new();
    decoder.set_max_samples(max_pixels);
    decoder.set_threads(threads);
    let (mut operating_point, mut layer, mut headers) = (0, None, &[][..]);
    for property in meta.properties(item) {
        match *property {
            Property::OperatingPoint(index) => operating_point = usize::from(index),
            Property::Layer(index) => layer = u8::try_from(index).ok(),
            Property::Av1Config(config) => headers = config.obus,
            _ => {}
        }
    }
    decoder.set_image(operating_point, layer);
    if !has_sequence_header(data) {
        decoder.decode(headers)?;
    }
    decoder.set_taker(taker);
    decoder.decode(data)?.pop().ok_or(DecodeError::Invalid("the image has no visible frame"))
}

/// Whether the data can be decoded without the headers from another place.
fn has_sequence_header(mut data: &[u8]) -> bool {
    while let Ok((obu, rest)) = read_obu(data) {
        if obu.kind == ObuKind::SequenceHeader {
            return true;
        }
        data = rest;
        if data.is_empty() {
            break;
        }
    }
    false
}

/// What to do with a decoded frame.
struct Settings<'a> {
    color: ColorInfo,
    icc_profile: Option<Vec<u8>>,
    transforms: Vec<&'a Transform>,
    premultiplied_alpha: bool,
    threads: usize,
}

/// An image that is made while its frame is drawn.
enum DirectImage {
    Bytes(Arc<Direct<u8>>),
    Shorts(Arc<Direct<u16>>, u8),
}

/// Prepares to make the pixels of an image while its frame is drawn. They come to `output` if this is
/// possible for the frame.
fn find_direct(
    color: Option<ColorInfo>,
    options: &Options,
    output: Arc<OnceLock<DirectImage>>,
) -> Box<FindTaker> {
    let options = options.clone();
    Box::new(move |picture| {
        let color = color.unwrap_or(picture.color);
        let format = Format::new(picture.layout, picture.bit_depth, &color, &options);
        fn taker<T: Sample>(direct: &Arc<Direct<T>>, picture: &Picture) -> AnyTaker {
            match picture.bit_depth {
                8 => AnyTaker::Bytes(direct.clone()),
                _ => AnyTaker::Shorts(direct.clone()),
            }
        }
        let (image, taker) = if format.bit_depth == 8 {
            let direct = Arc::new(Direct::new(picture, &color, &format).ok()?);
            let taker = taker(&direct, picture);
            (DirectImage::Bytes(direct), taker)
        } else {
            let direct = Arc::new(Direct::new(picture, &color, &format).ok()?);
            let taker = taker(&direct, picture);
            (DirectImage::Shorts(direct, format.bit_depth), taker)
        };
        output.set(image).ok().map(|()| taker)
    })
}

impl DirectImage {
    /// Waits until the image is there.
    fn finish(&self, frame: &Frame, settings: Settings) -> Result<Image> {
        check_transforms(&settings.transforms)?;
        match self {
            DirectImage::Bytes(direct) => {
                frame.picture.wait_until(|| direct.is_finished());
                finish_raster(direct.take_raster(), settings, 8, Pixels::U8)
            }
            DirectImage::Shorts(direct, bit_depth) => {
                frame.picture.wait_until(|| direct.is_finished());
                finish_raster(direct.take_raster(), settings, *bit_depth, Pixels::U16)
            }
        }
    }
}

/// Makes an image from the decoded planes.
fn finish(
    frame: &Frame,
    alpha: Option<&Frame>,
    settings: Settings,
    options: &Options,
) -> Result<Image> {
    let format = Format::new(frame.layout(), frame.bit_depth(), &settings.color, options);
    if format.bit_depth == 8 {
        finish_with(frame, alpha, settings, format, Pixels::U8)
    } else {
        finish_with(frame, alpha, settings, format, Pixels::U16)
    }
}

#[derive(Clone, Copy, Debug)]
struct Format {
    bit_depth: u8,
    upsampling: Upsampling,
    threads: usize,
}

impl Format {
    /// The one for planes of this kind.
    fn new(layout: ChromaLayout, bit_depth: u8, color: &ColorInfo, options: &Options) -> Self {
        let depth = color::rgb_depth(layout, bit_depth, color);
        let bit_depth = if options.eight_bit { 8 } else { depth };
        Format { bit_depth, upsampling: options.upsampling, threads: options.threads }
    }
}

fn finish_with<T: Sample>(
    frame: &Frame,
    alpha: Option<&Frame>,
    settings: Settings,
    format: Format,
    wrap: fn(Vec<T>) -> Pixels,
) -> Result<Image> {
    check_transforms(&settings.transforms)?;
    let alpha = alpha.map(Alpha::new).transpose()?;
    let raster: Raster<T> = color::to_rgb(frame, alpha, &settings.color, &format)?;
    finish_raster(raster, settings, format.bit_depth, wrap)
}

fn check_transforms(transforms: &[&Transform]) -> Result<()> {
    /// Images need one of each kind at most. Each one takes time.
    const MAX_TRANSFORMS: usize = 16;
    if transforms.len() > MAX_TRANSFORMS {
        return Err(DecodeError::Unsupported("so many rotations and other changes"));
    }
    Ok(())
}

/// Turns and crops the finished pixels.
fn finish_raster<T: Sample>(
    raster: Raster<T>,
    settings: Settings,
    bit_depth: u8,
    wrap: fn(Vec<T>) -> Pixels,
) -> Result<Image> {
    let Settings { color, icc_profile, transforms, premultiplied_alpha, threads } = settings;
    let raster = raster.apply(&transforms, threads)?;
    Ok(Image {
        width: raster.width as u32,
        height: raster.height as u32,
        channels: raster.channels as u32,
        bit_depth: u32::from(bit_depth),
        pixels: wrap(raster.samples),
        premultiplied_alpha,
        color,
        icc_profile,
    })
}
