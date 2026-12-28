//! Gain maps: what to do with a picture for normal screens to get the one for HDR screens
//! (ISO 21496-1).

use super::boxes::Reader;
use super::encode::check_image;
use super::light::{Light, Matrix};
use super::profile::{find_color, Profile};
use super::raster::Sample;
use super::{Image, Pixels};
use crate::decoder::default_threads;
use crate::error::{DecodeError, EncodeError, Result};
use crate::header::ColorInfo;
use crate::threads::{in_parallel, Threads};
use std::ops::Range;
use std::sync::Arc;

/// A small picture that tells how much brighter or darker each place of an image is in another
/// version of it.
///
/// With it, one file holds a picture for normal screens and one for HDR screens. Programs that do
/// not know gain maps show the image itself, which is called the base. The others can make the
/// alternate version, or anything between the two, as the screen allows.
///
/// Brightness is measured as headroom: how much brighter than normal white the brightest parts are,
/// as a power of two. Normal screens have a headroom of 0, and one that can show white four times as
/// bright has 2.
///
/// ```
/// use av1_tracer::avif::{self, EncodeOptions, GainMap, GainMapOptions, Image, Pixels};
/// use av1_tracer::ColorInfo;
///
/// // The same gray for all pixels, and a version for HDR screens with twice as much light
/// let normal = Image::srgb(8, 8, 3, vec![200; 8 * 8 * 3]);
/// let hdr = Image {
///     bit_depth: 10,
///     pixels: Pixels::U16(vec![617; 8 * 8 * 3]),
///     color: ColorInfo::HDR,
///     ..normal.clone()
/// };
/// let mut options = EncodeOptions::default();
/// options.gain_map = Some(GainMap::new(&normal, &hdr, &GainMapOptions::default())?);
/// let file = avif::encode(&normal, &options)?;
///
/// let image = avif::decode(&file)?;
/// let gain_map = avif::decode_gain_map(&file)?.expect("the file has a gain map");
/// let for_this_screen = gain_map.apply(&image, 1.5)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct GainMap {
    /// The map as an image, with 1 or 3 channels. It covers the whole base, but can have fewer
    /// pixels. The colors of this image have no meaning.
    pub image: Image,
    /// What the samples of the map mean for red, green and blue.
    pub channels: [GainMapChannel; 3],
    /// The headroom that the base is made for. Screens with less than that show the base as it is
    /// if it is the darker version.
    pub base_headroom: f64,
    /// The headroom that the alternate version is made for.
    pub alternate_headroom: f64,
    /// Whether the map is used on colors with the primaries of the base, and not on those of the
    /// alternate version.
    pub has_base_primaries: bool,
    /// The colors of the alternate version.
    pub color: ColorInfo,
    /// The ICC color profile of the alternate version.
    pub icc_profile: Option<Vec<u8>>,
    /// How many bits per sample the alternate version should have.
    pub bit_depth: u32,
}

/// What the samples of a [`GainMap`] mean for a color channel.
///
/// The light of the version for HDR screens is that of the other one, multiplied by a power of two.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainMapChannel {
    /// The power that the sample 0 stands for.
    pub min: f64,
    /// The power that the largest sample stands for.
    pub max: f64,
    /// The powers between them are stored with this gamma. With 1, they are evenly spaced.
    pub gamma: f64,
    /// A little light that is added to the base before it is multiplied.
    pub base_offset: f64,
    /// A little light that is removed after that.
    pub alternate_offset: f64,
}

/// Settings for [`GainMap::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct GainMapOptions {
    /// How many pixels of the image share one of the map, across and down. The default is 2.
    pub reduction: u32,
    /// Whether red, green and blue have their own values. This is on by default. Without it, the map
    /// needs less data, but both versions have the same hues.
    pub has_color: bool,
    /// Largest number of threads to use, by default one per CPU core. The result does not depend on
    /// it.
    pub threads: usize,
}

impl Default for GainMapOptions {
    fn default() -> Self {
        GainMapOptions { reduction: 2, has_color: true, threads: default_threads() }
    }
}

/// The light to add to both versions. Without it, tiny differences in black would need large
/// powers.
const OFFSET: f32 = 1.0 / 64.0;
/// The largest headroom to tell. Screens with this much always show the whole range of a picture.
const MAX_HEADROOM: f32 = 4.0;
/// Each thread does so many rows of the map at once.
const ROWS: usize = 16;

/// The widest range of powers for a map with 8 bits per sample. Then a step of the map changes the
/// light by 1.1 %, about as much as a step of an HDR image with 10 bits. Other programs handle 8 bits
/// best, and the files are smaller.
const MAX_RANGE_FOR_8_BITS: f32 = 4.0;

impl GainMap {
    /// Compares two versions of the same picture. The base is the one that programs show if they do
    /// not know gain maps, so it is usually the one for normal screens.
    ///
    /// Both must have the same size, and [`Image::color`] or an ICC profile must say what their colors
    /// mean. Profiles that have tables for whole colors are not supported, unless they also have the
    /// numbers of a [`ColorInfo`]. Premultiplied alpha is not supported either.
    pub fn new(
        base: &Image,
        alternate: &Image,
        options: &GainMapOptions,
    ) -> Result<Self, EncodeError> {
        check_image(base)?;
        check_image(alternate)?;
        if (base.width, base.height) != (alternate.width, alternate.height) {
            return Err(EncodeError::Invalid("both versions of the image must have the same size"));
        }
        if options.reduction == 0 {
            return Err(EncodeError::Invalid("the gain map cannot be larger than the image"));
        }
        let Meaning { light: base_light, .. } =
            Meaning::of(base).map_err(EncodeError::Unsupported)?;
        let Meaning { light: alternate_light, color, icc_profile } =
            Meaning::of(alternate).map_err(EncodeError::Unsupported)?;
        // With the wider primaries, no color of either version is negative.
        let has_base_primaries = !alternate_light.is_wider_than(&base_light);
        let common = if has_base_primaries { &base_light } else { &alternate_light };
        let comparison = Comparison {
            sources: [
                Source::new(base, &base_light, common),
                Source::new(alternate, &alternate_light, common),
            ],
            weights: (!options.has_color).then(|| common.weights()),
            size: [base.width, base.height].map(|size| size as usize),
            map_size: [base.width, base.height]
                .map(|size| size.div_ceil(options.reduction) as usize),
        };

        let [width, height] = comparison.map_size;
        let bands = (0..height).step_by(ROWS).map(|y| y..(y + ROWS).min(height)).collect();
        let bands = in_parallel(options.threads, bands, |rows| comparison.compare(rows));
        let mut powers = Vec::with_capacity(width * height);
        let mut highlights = [(); 2].map(|()| Highlights::default());
        for (band, others) in bands {
            powers.extend(band);
            highlights.iter_mut().zip(&others).for_each(|(all, others)| all.add(others));
        }
        let [base_headroom, alternate_headroom] = highlights.map(|all| all.headroom());
        if base_headroom == alternate_headroom {
            return Err(EncodeError::Invalid(
                "one version of the image must be brighter than the other and than normal white",
            ));
        }
        if alternate_headroom < base_headroom {
            // The map always tells how to get to the brighter version.
            powers.iter_mut().for_each(|pixel| *pixel = pixel.map(|power| -power));
        }
        let ranges = [0, 1, 2].map(|channel| {
            let powers = powers.iter().map(|pixel| pixel[channel]);
            let ends = (f32::INFINITY, f32::NEG_INFINITY);
            powers.fold(ends, |(min, max), power| (min.min(power), max.max(power)))
        });
        Ok(GainMap {
            image: draw(&powers, ranges, comparison.map_size, options.has_color),
            channels: ranges.map(|(min, max)| GainMapChannel {
                min: min.into(),
                max: max.into(),
                gamma: 1.0,
                base_offset: OFFSET.into(),
                alternate_offset: OFFSET.into(),
            }),
            base_headroom,
            alternate_headroom,
            has_base_primaries,
            color,
            icc_profile: icc_profile.map(<[u8]>::to_vec),
            bit_depth: alternate.bit_depth,
        })
    }

    /// Makes the version of an image for a screen with a certain headroom. `base` is the image that
    /// the map belongs to.
    ///
    /// A headroom of 0 gives the picture for normal screens, and [`f64::INFINITY`] the one with the
    /// whole range. The result has the colors of the version for HDR screens, or those of the other
    /// one if the screen cannot show more than that. ICC profiles cannot describe light beyond normal
    /// white. So if the colors of a brighter alternate version come from a profile, the result has PQ,
    /// and the primaries of BT.2020 unless a [`ColorInfo`] can tell those of the profile. The limits for
    /// profiles and premultiplied alpha are the same as for [`new`](Self::new).
    pub fn apply(&self, base: &Image, headroom: f64) -> Result<Image, DecodeError> {
        self.apply_with(base, headroom, default_threads())
    }

    /// The same as [`apply`](Self::apply) with a limited number of threads. The result does not
    /// depend on it.
    pub fn apply_with(
        &self,
        base: &Image,
        headroom: f64,
        threads: usize,
    ) -> Result<Image, DecodeError> {
        self.check().map_err(DecodeError::Invalid)?;
        check_image(base).map_err(|_| DecodeError::Invalid("the image has a wrong format"))?;
        if headroom.is_nan() {
            return Err(DecodeError::Invalid("the headroom of the screen is not a number"));
        }
        let (from, to) = (self.base_headroom, self.alternate_headroom);
        let weight = ((headroom.clamp(from.min(to), from.max(to)) - from) / (to - from)) as f32;
        if weight == 0.0 {
            return Ok(base.clone());
        }
        let own = Meaning::of(base).map_err(DecodeError::Unsupported)?;
        let mut alternate = Meaning::new(&self.color, self.icc_profile.as_deref())
            .map_err(DecodeError::Unsupported)?;
        if alternate.icc_profile.is_none() && alternate.color.primaries == 2 {
            alternate.light = own.light.clone();
            alternate.color.primaries = match own.icc_profile {
                Some(_) => ColorInfo::HDR.primaries,
                None => own.color.primaries,
            };
        }
        let is_bright = headroom > from.min(to);
        // Only the colors of the brighter version have room for something in between.
        let is_alternate = is_bright == (to > from);
        let (target, mut bit_depth) = match is_alternate {
            true => (&alternate, self.bit_depth),
            false => (&own, base.bit_depth),
        };
        let (mut color, mut icc_profile) = (target.color, target.icc_profile);
        if is_bright {
            bit_depth = bit_depth.max(10);
            let has_profile = self.icc_profile.as_ref().is_some_and(|profile| !profile.is_empty());
            if is_alternate && icc_profile.is_some() {
                icc_profile = None;
                color = ColorInfo { matrix: color.matrix, ..ColorInfo::HDR };
            } else if is_alternate && has_profile && !matches!(color.transfer, 16 | 18)
                || icc_profile.is_none() && color.transfer == 2
            {
                color.transfer = ColorInfo::HDR.transfer;
            }
        }
        let output = Meaning::new(&color, icc_profile).map_err(DecodeError::Unsupported)?.light;
        let common = if self.has_base_primaries { &own.light } else { &alternate.light };
        let application = Application {
            source: Source::new(base, &own.light, common),
            map: &self.image,
            columns: neighbors(self.image.width as usize, base.width as usize),
            rows: neighbors(self.image.height as usize, base.height as usize),
            channels: self.channels.map(|channel| Curve::new(&channel)),
            // The map always tells how to get to the brighter version.
            weight: if to > from { weight } else { -weight },
            conversion: common.conversion(&output),
            output,
            max: ((1u32 << bit_depth) - 1) as f32,
        };
        let pixels = match bit_depth {
            8 => Pixels::U8(application.run(threads)),
            _ => Pixels::U16(application.run(threads)),
        };
        let channels = if base.channels % 2 == 0 { 4 } else { 3 };
        let icc_profile = icc_profile.map(<[u8]>::to_vec);
        Ok(Image { channels, bit_depth, pixels, color, icc_profile, ..without_pixels(base) })
    }

    /// Tells what is wrong with the facts about the map.
    pub(super) fn check(&self) -> Result<(), &'static str> {
        let numbers = self.channels.iter().flat_map(|channel| {
            let GainMapChannel { min, max, gamma, base_offset, alternate_offset } = *channel;
            [min, max, gamma, base_offset, alternate_offset]
        });
        let headrooms = [self.base_headroom, self.alternate_headroom];
        if !numbers.chain(headrooms).all(f64::is_finite) {
            return Err("a number of the gain map is not finite");
        }
        if self.channels.iter().any(|channel| channel.gamma <= 0.0 || channel.min > channel.max) {
            return Err("the gain map has a wrong range or gamma");
        }
        if headrooms.iter().any(|&headroom| headroom < 0.0) || headrooms[0] == headrooms[1] {
            return Err("both versions of the image have the same headroom, or a negative one");
        }
        if !(8..=16).contains(&self.bit_depth) {
            return Err("the version of the image that a gain map leads to has a wrong bit depth");
        }
        check_image(&self.image).map_err(|_| "the gain map has a wrong format")
    }

    /// The facts about the map as they are stored in the item `tmap`.
    pub(super) fn to_bytes(&self) -> Vec<u8> {
        let channels = match self.channels {
            [red, green, blue] if red == green && green == blue => &self.channels[..1],
            _ => &self.channels[..],
        };
        // The versions of the item, of what is needed to read it, and of what has written it
        let mut output = vec![0; 5];
        output.push(u8::from(channels.len() > 1) << 7 | u8::from(self.has_base_primaries) << 6);
        let mut write = |value: f64, max: u32| {
            let (numerator, denominator) = fraction(value, max);
            output.extend((numerator as u32).to_be_bytes());
            output.extend(denominator.to_be_bytes());
        };
        write(self.base_headroom, u32::MAX);
        write(self.alternate_headroom, u32::MAX);
        for channel in channels {
            write(channel.min, i32::MAX as u32);
            write(channel.max, i32::MAX as u32);
            write(channel.gamma, u32::MAX);
            write(channel.base_offset, i32::MAX as u32);
            write(channel.alternate_offset, i32::MAX as u32);
        }
        output
    }
}

/// What the item `tmap` says about a gain map.
pub(super) struct Facts {
    pub channels: [GainMapChannel; 3],
    pub base_headroom: f64,
    pub alternate_headroom: f64,
    pub has_base_primaries: bool,
}

impl Facts {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let (version, needed_version, _writer) = (r.u8()?, r.u16()?, r.u16()?);
        if version != 0 || needed_version != 0 {
            return Err(DecodeError::Unsupported("the version of the gain map"));
        }
        let flags = r.u8()?;
        Facts::parse_numbers(r, flags, None)
    }

    /// Reads the same facts from a JPEG file, where the first version is left out.
    pub fn parse_jpeg(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let (needed_version, _writer) = (r.u16()?, r.u16()?);
        if needed_version != 0 {
            return Err(DecodeError::Unsupported("the version of the gain map"));
        }
        let flags = r.u8()?;
        // Older files can have the same denominator for all numbers.
        let denominator = if flags >> 3 & 1 == 1 { Some(r.u32()?) } else { None };
        Facts::parse_numbers(r, flags, denominator)
    }

    fn parse_numbers(mut r: Reader, flags: u8, denominator: Option<u32>) -> Result<Self> {
        let mut number = |is_signed: bool| {
            let numerator = r.u32()?;
            let denominator = denominator.map_or_else(|| r.u32(), Ok)?;
            if denominator == 0 {
                return Err(DecodeError::Invalid("a number of the gain map is divided by zero"));
            }
            let numerator =
                if is_signed { f64::from(numerator as i32) } else { f64::from(numerator) };
            Ok(numerator / f64::from(denominator))
        };
        let (base_headroom, alternate_headroom) = (number(false)?, number(false)?);
        let mut channel = || {
            Ok(GainMapChannel {
                min: number(true)?,
                max: number(true)?,
                gamma: number(false)?,
                base_offset: number(true)?,
                alternate_offset: number(true)?,
            })
        };
        let first = channel()?;
        let channels = if flags >> 7 == 1 { [first, channel()?, channel()?] } else { [first; 3] };
        let has_base_primaries = flags >> 6 & 1 == 1;
        Ok(Facts { channels, base_headroom, alternate_headroom, has_base_primaries })
    }
}

/// The fraction that is closest to a number, with a numerator of at most `max`.
fn fraction(value: f64, max: u32) -> (i64, u32) {
    let limit = f64::from(max);
    let sign = if value < 0.0 { -1 } else { 1 };
    let value = value.abs().min(limit);
    // Each step of the continued fraction comes closer.
    let (mut last, mut best) = ((1.0, 0.0), (value.floor(), 1.0));
    let mut rest = value.fract();
    while rest > 0.0 && best.0 / best.1 != value {
        let whole = (1.0 / rest).floor();
        rest = (1.0 / rest).fract();
        let next = (whole * best.0 + last.0, whole * best.1 + last.1);
        if next.0 > limit || next.1 > f64::from(u32::MAX) {
            break;
        }
        (last, best) = (best, next);
    }
    (sign * best.0 as i64, best.1 as u32)
}

/// What the colors of an image mean.
#[derive(Clone)]
struct Meaning<'a> {
    light: Light,
    color: ColorInfo,
    /// The ICC profile, if `color` does not say the same.
    icc_profile: Option<&'a [u8]>,
}

impl<'a> Meaning<'a> {
    /// Finds out what the colors of an image mean, or why they cannot be used.
    fn of(image: &'a Image) -> Result<Self, &'static str> {
        if image.premultiplied_alpha && image.channels % 2 == 0 {
            return Err("gain maps for premultiplied alpha");
        }
        Self::new(&image.color, image.icc_profile.as_deref())
    }

    /// The ICC profile counts if there is one.
    fn new(color: &ColorInfo, icc_profile: Option<&'a [u8]>) -> Result<Self, &'static str> {
        let Some(profile) = icc_profile.filter(|profile| !profile.is_empty()) else {
            let light = Light::new(color).ok_or("gain maps for these colors")?;
            return Ok(Meaning { light, color: *color, icc_profile: None });
        };
        if let Some(known) = find_color(profile) {
            return Self::new(&ColorInfo { matrix: color.matrix, ..known }, None);
        }
        let parsed = Profile::parse(profile).ok_or("gain maps for this ICC profile")?;
        let light = Light::from_profile(parsed);
        Ok(Meaning { light, color: *color, icc_profile: Some(profile) })
    }
}

/// Copies everything but the pixels and the ICC profile.
fn without_pixels(image: &Image) -> Image {
    Image { pixels: Pixels::U8(Vec::new()), icc_profile: None, ..*image }
}

/// An image whose pixels are needed as light.
struct Source<'a> {
    image: &'a Image,
    light: &'a Light,
    /// The light for each sample of red, green and blue.
    tables: [Arc<[f32]>; 3],
    /// How to get to the primaries that the map is used with.
    conversion: Option<Matrix>,
}

impl<'a> Source<'a> {
    fn new(image: &'a Image, light: &'a Light, common: &Light) -> Self {
        let (tables, conversion) = (light.tables(image.bit_depth), light.conversion(common));
        Source { image, light, tables, conversion }
    }

    /// The light of the pixels in a row, with the primaries of the image.
    fn row(&self, y: usize) -> Vec<[f32; 3]> {
        let (width, channels) = (self.image.width as usize, self.image.channels as usize);
        let range = y * width * channels..(y + 1) * width * channels;
        match &self.image.pixels {
            Pixels::U8(samples) => self.convert(&samples[range], channels),
            Pixels::U16(samples) => self.convert(&samples[range], channels),
        }
    }

    fn convert<T: Copy + Into<usize>>(&self, samples: &[T], channels: usize) -> Vec<[f32; 3]> {
        let [red_light, green_light, blue_light] = &self.tables;
        let pixels = samples.chunks_exact(channels).map(|pixel| {
            let rgb = match *pixel {
                [red, green, blue, ..] => {
                    [red_light[red.into()], green_light[green.into()], blue_light[blue.into()]]
                }
                _ => {
                    let gray = pixel[0].into();
                    [red_light[gray], green_light[gray], blue_light[gray]]
                }
            };
            self.light.finish(rgb)
        });
        pixels.collect()
    }

    /// Changes light to the primaries that the map is used with.
    #[inline]
    fn to_common(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.conversion.as_ref().map_or(rgb, |matrix| matrix.apply(rgb)).map(|light| light.max(0.0))
    }
}

/// How often there are pixels with more light than normal white. Each number stands for a hundredth
/// of a power of two.
#[derive(Clone, Debug)]
struct Highlights([u64; Self::COUNT]);

impl Default for Highlights {
    fn default() -> Self {
        Highlights([0; Self::COUNT])
    }
}

impl Highlights {
    const COUNT: usize = MAX_HEADROOM as usize * 100 + 1;

    fn add_pixel(&mut self, rgb: [f32; 3]) {
        let light = rgb.into_iter().fold(1.0, f32::max);
        // A tiny bit more than white comes from rounding.
        let place = if light > 1.001 { (light.log2() * 100.0).ceil() as usize } else { 0 };
        self.0[place.min(Self::COUNT - 1)] += 1;
    }

    fn add(&mut self, other: &Highlights) {
        self.0.iter_mut().zip(other.0).for_each(|(count, other)| *count += other);
    }

    /// The headroom that is enough for nearly all pixels. Without the exceptions, a single bright dot
    /// would make the picture darker on all screens that cannot show it.
    fn headroom(&self) -> f64 {
        let mut exceptions = self.0.iter().sum::<u64>() / 2000;
        for (place, &count) in self.0.iter().enumerate().rev() {
            let Some(rest) = exceptions.checked_sub(count) else { return place as f64 / 100.0 };
            exceptions = rest;
        }
        0.0
    }
}

/// Two versions of a picture to compare.
struct Comparison<'a> {
    /// The base and the alternate version.
    sources: [Source<'a>; 2],
    /// How much red, green and blue count, if they do not get their own values.
    weights: Option<[f32; 3]>,
    size: [usize; 2],
    map_size: [usize; 2],
}

impl Comparison<'_> {
    /// Finds how much brighter the alternate version is, as a power of two for each pixel of some
    /// rows of the map. Also finds how bright both versions are.
    fn compare(&self, rows: Range<usize>) -> (Vec<[f32; 3]>, [Highlights; 2]) {
        let [width, height] = self.size;
        let [map_width, map_height] = self.map_size;
        let mut highlights = [(); 2].map(|()| Highlights::default());
        let mut powers = Vec::with_capacity(rows.len() * map_width);
        let columns: Vec<_> =
            (0..map_width).map(|x| x * width / map_width..(x + 1) * width / map_width).collect();
        for y in rows {
            let own_rows = y * height / map_height..(y + 1) * height / map_height;
            let mut sums = vec![[0.0; 3]; map_width];
            for y in own_rows.clone() {
                let [base, alternate] = [0, 1].map(|i| {
                    let mut row = self.sources[i].row(y);
                    for pixel in &mut row {
                        highlights[i].add_pixel(*pixel);
                        *pixel = self.sources[i].to_common(*pixel);
                        if let Some(weights) = self.weights {
                            *pixel = [(0..3).map(|c| weights[c] * pixel[c]).sum(); 3];
                        }
                    }
                    row
                });
                for (sum, columns) in sums.iter_mut().zip(&columns) {
                    for x in columns.clone() {
                        for c in 0..3 {
                            sum[c] += ((alternate[x][c] + OFFSET) / (base[x][c] + OFFSET)).log2();
                        }
                    }
                }
            }
            powers.extend(sums.iter().zip(&columns).map(|(sum, columns)| {
                let count = (columns.len() * own_rows.len()) as f32;
                sum.map(|sum| sum / count)
            }));
        }
        (powers, highlights)
    }
}

/// Stores the powers as an image. Each channel has its own range.
fn draw(
    powers: &[[f32; 3]],
    ranges: [(f32, f32); 3],
    [width, height]: [usize; 2],
    has_color: bool,
) -> Image {
    let is_wide = ranges.iter().any(|(low, high)| high - low > MAX_RANGE_FOR_8_BITS);
    let max = if is_wide { 1023.0 } else { 255.0 };
    let channels = if has_color { 3 } else { 1 };
    let samples = powers.iter().flat_map(|pixel| {
        (0..channels).map(|c| {
            let (low, high) = ranges[c];
            let share = if high > low { (pixel[c] - low) / (high - low) } else { 0.0 };
            (share * max).round()
        })
    });
    let (bit_depth, pixels) = match is_wide {
        true => (10, Pixels::U16(samples.map(|sample| sample as u16).collect())),
        false => (8, Pixels::U8(samples.map(|sample| sample as u8).collect())),
    };
    Image {
        width: width as u32,
        height: height as u32,
        channels: channels as u32,
        bit_depth,
        pixels,
        premultiplied_alpha: false,
        color: ColorInfo { full_range: true, ..ColorInfo::default() },
        icc_profile: None,
    }
}

/// Two samples of the map next to a pixel, and how much the second one counts.
type Neighbors = (usize, usize, f32);

/// Finds the samples of the map for all pixels of a row or column. The map is stretched over the
/// whole image.
fn neighbors(map_size: usize, size: usize) -> Vec<Neighbors> {
    let scale = map_size as f64 / size as f64;
    let neighbors = (0..size).map(|i| {
        let place = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (map_size - 1) as f64);
        let first = place as usize;
        (first, (first + 1).min(map_size - 1), place.fract() as f32)
    });
    neighbors.collect()
}

/// What the samples of a channel stand for, with the precision that is needed here.
struct Curve {
    min: f32,
    range: f32,
    /// The power that makes the values evenly spaced, unless they are already.
    gamma: Option<f32>,
    base_offset: f32,
    alternate_offset: f32,
}

impl Curve {
    fn new(channel: &GainMapChannel) -> Self {
        Curve {
            min: channel.min as f32,
            range: (channel.max - channel.min) as f32,
            gamma: (channel.gamma != 1.0).then_some(1.0 / channel.gamma as f32),
            base_offset: channel.base_offset as f32,
            alternate_offset: channel.alternate_offset as f32,
        }
    }

    /// Changes the light of a sample. `value` is that of the map, from 0 to 1.
    #[inline]
    fn apply(&self, light: f32, value: f32, weight: f32) -> f32 {
        let value = self.gamma.map_or(value, |gamma| value.powf(gamma));
        let power = (self.min + self.range * value) * weight;
        (light + self.base_offset) * power.exp2() - self.alternate_offset
    }
}

/// A map to apply to an image.
struct Application<'a> {
    source: Source<'a>,
    map: &'a Image,
    columns: Vec<Neighbors>,
    rows: Vec<Neighbors>,
    channels: [Curve; 3],
    weight: f32,
    /// How to get to the primaries of the output.
    conversion: Option<Matrix>,
    output: Light,
    /// The largest sample of the output.
    max: f32,
}

impl Application<'_> {
    fn run<T: Sample>(&self, threads: usize) -> Vec<T> {
        let base = self.source.image;
        let (width, height) = (base.width as usize, base.height as usize);
        let own_channels = base.channels as usize;
        let has_alpha = own_channels % 2 == 0;
        let channels = if has_alpha { 4 } else { 3 };
        let mut output = vec![T::default(); width * height * channels];
        let finish = |sample: f32| T::from_u16((sample * self.max + 0.5) as u16);
        let base_max = ((1u32 << base.bit_depth) - 1) as f32;
        Threads::new(threads).fill_rows(&mut output, width * channels, ROWS, |y, line| {
            let map = self.map_row(y);
            let pixels = self.source.row(y).into_iter().zip(&self.columns).enumerate();
            for (output, (x, (rgb, &(left, right, share)))) in
                line.chunks_exact_mut(channels).zip(pixels)
            {
                let mut rgb = self.source.to_common(rgb);
                for c in 0..3 {
                    let value = map[left][c] + (map[right][c] - map[left][c]) * share;
                    rgb[c] = self.channels[c].apply(rgb[c], value, self.weight);
                }
                let rgb = self.conversion.as_ref().map_or(rgb, |matrix| matrix.apply(rgb));
                output[..3].copy_from_slice(&self.output.samples(rgb).map(finish));
                if has_alpha {
                    let place = (y * width + x + 1) * own_channels - 1;
                    output[3] = finish(f32::from(sample(&base.pixels, place)) / base_max);
                }
            }
        });
        output
    }

    /// The values of the map for a row of the image, from 0 to 1.
    fn map_row(&self, y: usize) -> Vec<[f32; 3]> {
        let (width, channels) = (self.map.width as usize, self.map.channels as usize);
        let (top, bottom, share) = self.rows[y];
        let scale = 1.0 / ((1u32 << self.map.bit_depth) - 1) as f32;
        let value = |x: usize, c: usize| {
            let [top, bottom] = [top, bottom]
                .map(|y| f32::from(sample(&self.map.pixels, (y * width + x) * channels + c)));
            (top + (bottom - top) * share) * scale
        };
        let is_gray = channels < 3;
        (0..width).map(|x| [0, 1, 2].map(|c| value(x, if is_gray { 0 } else { c }))).collect()
    }
}

fn sample(pixels: &Pixels, place: usize) -> u16 {
    match pixels {
        Pixels::U8(samples) => samples[place].into(),
        Pixels::U16(samples) => samples[place],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractions() {
        let fraction = |value: f64| super::fraction(value, i32::MAX as u32);
        assert_eq!(fraction(0.0), (0, 1));
        assert_eq!(fraction(1.0 / 64.0), (1, 64));
        assert_eq!(fraction(-0.3), (-3, 10));
        assert_eq!(fraction(1e12), (i32::MAX.into(), 1));
        assert_eq!(fraction(1e-12), (0, 1));
        for value in [std::f64::consts::PI, -2.618_034, 1234.5678, f64::from(0.1f32), 7e-5] {
            let (numerator, denominator) = fraction(value);
            let error = (numerator as f64 / f64::from(denominator) - value).abs();
            assert!(error < 1e-9 * value.abs().max(1.0), "{value}: {numerator}/{denominator}");
        }
    }

    #[test]
    fn neighbors_of_pixels() {
        // Two samples for four pixels: the outer pixels are beyond the centers of the samples.
        assert_eq!(neighbors(2, 4), [(0, 1, 0.0), (0, 1, 0.25), (0, 1, 0.75), (1, 1, 0.0)]);
        assert_eq!(neighbors(1, 3), [(0, 0, 0.0); 3]);
        assert_eq!(neighbors(3, 3), [(0, 1, 0.0), (1, 2, 0.0), (2, 2, 0.0)]);
        assert_eq!(neighbors(4, 2), [(0, 1, 0.5), (2, 3, 0.5)]);
    }

    #[test]
    fn stored_facts() {
        let channel = GainMapChannel {
            min: -0.5,
            max: 2.0,
            gamma: 1.0,
            base_offset: 1.0 / 64.0,
            alternate_offset: 1.0 / 32.0,
        };
        let mut gain_map = GainMap {
            image: Image::srgb(1, 1, 1, vec![0]),
            channels: [channel; 3],
            base_headroom: 0.0,
            alternate_headroom: 1.5,
            has_base_primaries: true,
            color: ColorInfo::HDR,
            icc_profile: None,
            bit_depth: 10,
        };
        let data = gain_map.to_bytes();
        let numbers = [0, 1, 3, 2, -1, 2, 2, 1, 1, 1, 1, 64, 1, 32];
        let numbers = numbers.iter().flat_map(|number: &i32| number.to_be_bytes());
        assert_eq!(data, [0, 0, 0, 0, 0, 0x40].into_iter().chain(numbers).collect::<Vec<_>>());

        gain_map.channels[1].max = 3.0;
        gain_map.has_base_primaries = false;
        let mut data = gain_map.to_bytes();
        assert_eq!((data.len(), data[5]), (6 + 16 + 3 * 40, 0x80));
        assert!(Facts::parse(&data[..data.len() - 1]).is_err());
        // A later version can add something at the end.
        data[4] = 9;
        data.push(1);
        let facts = Facts::parse(&data).unwrap();
        assert_eq!(facts.channels, gain_map.channels);
        assert_eq!((facts.base_headroom, facts.alternate_headroom), (0.0, 1.5));
        assert!(!facts.has_base_primaries);
        // But not if it says that programs have to know it.
        data[2] = 1;
        assert!(matches!(Facts::parse(&data), Err(DecodeError::Unsupported(_))));
    }
}
