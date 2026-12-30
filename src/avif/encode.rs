//! Encodes AVIF images.

use super::from_rgb::{alpha_plane, exact_color, is_gray, stored_color, to_planes, Format};
use super::write::{write_file, NewItem, NewProperty};
use super::{GainMap, Image, Pixels};
use crate::decoder::default_threads;
use crate::encode::{
    check_grain, check_speed, count_superblocks, encode_image, step_size, ImageFormat,
    ImageProgress, ImageSettings, DEFAULT_SPEED,
};
use crate::error::EncodeError;
use crate::frame::{all_bits, Picture};
use crate::grid::Grid;
use crate::header::{ChromaLayout, ColorInfo, FrameSize, StreamInfo};
use crate::threads::Threads;

/// Settings for [`encode`].
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EncodeOptions {
    /// From 0 for the smallest file to 100 for the best picture. The default is 80.
    ///
    /// With 100, the file has exactly the same pixels as the image. Most photos are much larger then
    /// than with 99.
    /// Something can still get lost if the image has more than 12 bits per sample, or if
    /// [`bit_depth`](Self::bit_depth) or [`layout`](Self::layout) ask for less than it has.
    /// [`ImageFormat::is_lossless`](super::ImageFormat::is_lossless) tells which it is.
    ///
    /// Transparency is stored with a higher quality, because errors at the edges of objects are
    /// easy to see.
    pub quality: u8,
    /// Whether the file must have exactly the same pixels as the image. This is the same as a quality
    /// of 100, but it is an error if the image or the other options do not allow it.
    pub lossless: bool,
    /// How to store the colors. Without a choice, gray images are stored without color, and all
    /// others with [`ChromaLayout::Yuv444`]. [`ChromaLayout::Yuv420`] gives smaller files, but it
    /// blurs the edges of colored areas.
    pub layout: Option<ChromaLayout>,
    /// How many bits each sample has in the file: 8, 10 or 12. By default there are as many as the
    /// image has, or 12 if it has more. With 10 instead of 8, less is lost by rounding, and photos
    /// get about 5 % smaller at the same quality. This is not the default, because many other
    /// decoders round 10 bits down when they show an image with 8, and lose most of that again.
    pub bit_depth: Option<u8>,
    /// How fast to encode, from 0 to 10. With 0, files get as small as possible, and each step needs
    /// less time and a bit more data for the same quality. The default is 2.
    pub speed: u8,
    /// How much of the noise that gets lost comes back, in percent. The file only describes it, and
    /// decoders add new noise that looks alike. With 100, it is about as strong as in the image. This
    /// keeps skies, walls and skin from looking too smooth, for about 150 bytes. The best scores of
    /// measures that compare pixels need 0, which is the default. Images without any loss keep their
    /// own noise.
    pub film_grain: u8,
    /// How to turn the image into another version, usually for HDR screens. Programs that do not know
    /// gain maps show the image itself. Below a quality of 100, the map gets a lower quality than the
    /// image, because its errors are much harder to see.
    pub gain_map: Option<GainMap>,
    /// Exif data, such as the settings of the camera. It begins with the letters `II` or `MM`,
    /// like the data from [`read_exif`](super::read_exif).
    ///
    /// Programs ignore the orientation in it, so turn the pixels before you encode them.
    pub exif: Option<Vec<u8>>,
    /// XMP data, which is XML text.
    pub xmp: Option<Vec<u8>>,
    /// Largest number of threads to use, by default one per CPU core. Use 1 if the program already
    /// encodes several files at once. The result does not depend on it.
    pub threads: usize,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            quality: 80,
            lossless: false,
            layout: None,
            bit_depth: None,
            speed: DEFAULT_SPEED,
            film_grain: 0,
            gain_map: None,
            exif: None,
            xmp: None,
            threads: default_threads(),
        }
    }
}

/// Encodes an image as an AVIF file.
///
/// The image can have more kinds of channels and bit depths than decoded ones, see [`Image`]. If it
/// is completely opaque, the file has no transparency.
///
/// ```
/// use av1_tracer::avif::{self, EncodeOptions, Image};
///
/// // Two rows of three pixels
/// let red = [255, 0, 0];
/// let white = [255, 255, 255];
/// let samples = [red, white, red, white, red, white].concat();
/// let image = Image::srgb(3, 2, 3, samples);
///
/// let mut options = EncodeOptions::default();
/// options.quality = 90;
/// let file = avif::encode(&image, &options)?;
/// assert_eq!(avif::read_info(&file).unwrap().width, 3);
/// # Ok::<(), av1_tracer::EncodeError>(())
/// ```
pub fn encode(image: &Image, options: &EncodeOptions) -> Result<Vec<u8>, EncodeError> {
    encode_with_progress(image, options, &ImageProgress::default())
}

/// The same as [`encode`], but another thread can see how far it is. Each image needs a new
/// [`ImageProgress`].
pub fn encode_with_progress(
    image: &Image,
    options: &EncodeOptions,
    progress: &ImageProgress,
) -> Result<Vec<u8>, EncodeError> {
    check(image, options)?;
    match &image.pixels {
        Pixels::U8(samples) => encode_samples(samples, image, options, progress),
        Pixels::U16(samples) => encode_samples(samples, image, options, progress),
    }
}

/// Makes sure that everything has a size that is possible.
fn check(image: &Image, options: &EncodeOptions) -> Result<(), EncodeError> {
    check_image(image)?;
    if let Some(gain_map) = &options.gain_map {
        gain_map.check().map_err(EncodeError::Invalid)?;
    }
    if options.quality > 100 {
        return Err(EncodeError::Invalid("the quality must be from 0 to 100"));
    }
    check_speed(options.speed)?;
    check_grain(options.film_grain)?;
    if options.bit_depth.is_some_and(|bit_depth| ![8, 10, 12].contains(&bit_depth)) {
        return Err(EncodeError::Invalid("a file must have 8, 10 or 12 bits per sample"));
    }
    Ok(())
}

/// Makes sure that an image has all of its samples, and that each has a possible value.
pub(super) fn check_image(image: &Image) -> Result<(), EncodeError> {
    let (count, depths) = match &image.pixels {
        Pixels::U8(samples) => (samples.len(), 8..=8),
        Pixels::U16(samples) => (samples.len(), 8..=16),
    };
    let [width, height, channels] = [image.width, image.height, image.channels].map(u64::from);
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err(EncodeError::Invalid("the width and height must be from 1 to 65536"));
    }
    if !(1..=4).contains(&channels) {
        return Err(EncodeError::Invalid("an image must have 1 to 4 channels"));
    }
    if count as u64 != width * height * channels {
        return Err(EncodeError::Invalid("the image has the wrong number of samples"));
    }
    if !depths.contains(&image.bit_depth) {
        return Err(EncodeError::Invalid("the bit depth does not fit the type of the samples"));
    }
    if let Pixels::U16(samples) = &image.pixels {
        if u32::from(all_bits(samples)) >> image.bit_depth != 0 {
            return Err(EncodeError::Invalid("a sample is too large for the bit depth"));
        }
    }
    Ok(())
}

fn encode_samples<T: Copy + Default + PartialEq + Into<f32> + Sync>(
    samples: &[T],
    image: &Image,
    options: &EncodeOptions,
    progress: &ImageProgress,
) -> Result<Vec<u8>, EncodeError> {
    let Image { width, height, .. } = *image;
    let exif = options.exif.as_deref().map(find_exif).transpose()?;
    let own_depth = stored_depth(image);
    let bit_depth = options.bit_depth.unwrap_or(own_depth);
    let icc_profile = image.icc_profile.as_deref().filter(|profile| !profile.is_empty());
    let is_gray = is_gray(samples, image.channels as usize);
    let layout = options.layout.unwrap_or_else(|| {
        // Not all programs accept a profile for RGB if there is no color.
        let has_gray_profile = icc_profile.is_none_or(|p| p.get(16..20) == Some(b"GRAY"));
        match (is_gray, has_gray_profile) {
            (true, true) => ChromaLayout::Monochrome,
            (true, false) => ChromaLayout::Yuv420,
            (false, _) => ChromaLayout::Yuv444,
        }
    });
    let is_exact = is_exact(image, options, options.layout, options.bit_depth, is_gray);
    if options.lossless && !is_exact {
        return Err(EncodeError::Unsupported(match image.bit_depth {
            13.. => "more than 12 bits per sample without any loss",
            _ if u32::from(bit_depth) < image.bit_depth => {
                "fewer bits than in the image without any loss"
            }
            _ => "smaller color planes without any loss",
        }));
    }
    // Gray images with a profile for RGB get empty color planes.
    let layout = match layout {
        ChromaLayout::Yuv420 if is_exact => ChromaLayout::Yuv444,
        layout => layout,
    };
    let threads = &Threads::new(options.threads);
    let encode_planes = |planes: Vec<Grid<u16>>, format: &Format, quality: u8, film_grain: u8| {
        // The quality means the same if there are more bits in the file than in the image.
        let step = (!is_exact).then(|| step(quality, own_depth.min(bit_depth)));
        let settings = ImageSettings { step, speed: options.speed, film_grain };
        encode_planes(image, planes, format, &settings, threads, progress)
    };

    let color = ColorInfo { full_range: true, ..ColorInfo::default() };
    let alpha_format = Format { layout: ChromaLayout::Monochrome, bit_depth, color };
    let alpha = alpha_plane(samples, image, &alpha_format, threads);
    let has_alpha = alpha.is_some();
    let superblocks = count_superblocks(width as usize, height as usize);
    let map_superblocks = options.gain_map.as_ref().map_or(0, |GainMap { image, .. }| {
        count_superblocks(image.width as usize, image.height as usize)
    });
    let has_gain_map = options.gain_map.is_some();
    let format = ImageFormat { layout, bit_depth, has_alpha, has_gain_map, is_lossless: is_exact };
    progress.start(format, superblocks * (1 + usize::from(has_alpha)) + map_superblocks);

    let color = match is_exact {
        true => exact_color(&image.color, is_gray),
        false => stored_color(&image.color),
    };
    let format = Format { layout, bit_depth, color };
    let planes = to_planes(samples, image, &format, threads);
    let (info, data) = encode_planes(planes, &format, options.quality, options.film_grain)?;
    let mut properties = image_properties(image, &info);
    properties.extend(icc_profile.map(NewProperty::icc_profile));
    properties.push(NewProperty::color(&format.color));
    let mut items = vec![NewItem::new(b"av01", data, properties)];

    if let Some(alpha) = alpha {
        let quality = (options.quality + 100) / 2;
        let (info, data) = encode_planes(vec![alpha], &alpha_format, quality, 0)?;
        let mut properties = image_properties(image, &info);
        properties.push(NewProperty::is_alpha());
        if image.premultiplied_alpha {
            items[0].references.push((*b"prem", vec![1]));
        }
        items.push(NewItem {
            references: vec![(*b"auxl", vec![0])],
            ..NewItem::new(b"av01", data, properties)
        });
    }

    if let Some(gain_map) = &options.gain_map {
        // This item stands for the other version of the image. It is made of the image and the map.
        let mut properties = vec![
            NewProperty::size(width, height),
            NewProperty::channels(3, gain_map.bit_depth as u8),
        ];
        let icc_profile = gain_map.icc_profile.as_deref().filter(|profile| !profile.is_empty());
        properties.extend(icc_profile.map(NewProperty::icc_profile));
        properties.push(NewProperty::color(&gain_map.color));
        let references = vec![(*b"dimg", vec![0, items.len() + 1])];
        let item = NewItem::new(b"tmap", gain_map.to_bytes(), properties);
        items.push(NewItem { references, ..item });
        items.push(match &gain_map.image.pixels {
            Pixels::U8(samples) => encode_map(samples, gain_map, options, threads, progress)?,
            Pixels::U16(samples) => encode_map(samples, gain_map, options, threads, progress)?,
        });
    }

    let references = vec![(*b"cdsc", vec![0])];
    if let Some(exif) = exif {
        // The number in front is how many bytes to skip before the Exif data begins.
        let data = [&[0; 4], exif].concat();
        let references = references.clone();
        items.push(NewItem { references, ..NewItem::new(b"Exif", data, Vec::new()) });
    }
    if let Some(xmp) = &options.xmp {
        let content_type = b"application/rdf+xml";
        let item = NewItem::new(b"mime", xmp.clone(), Vec::new());
        items.push(NewItem { references, content_type, ..item });
    }
    write_file(&items, &info)
}

/// Encodes the image of a gain map. It has its own number of bits.
fn encode_map<T: Copy + Default + PartialEq + Into<f32> + Sync>(
    samples: &[T],
    gain_map: &GainMap,
    options: &EncodeOptions,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<NewItem, EncodeError> {
    let image = &gain_map.image;
    let is_gray = is_gray(samples, image.channels as usize);
    let layout = match options.layout {
        _ if is_gray => ChromaLayout::Monochrome,
        None | Some(ChromaLayout::Monochrome) => ChromaLayout::Yuv444,
        Some(layout) => layout,
    };
    let is_exact = is_exact(image, options, Some(layout), None, is_gray);
    let bit_depth = stored_depth(image);
    // The file must not say anything about the primaries and the transfer function of a map.
    let color = ColorInfo { matrix: image.color.matrix, ..ColorInfo::default() };
    let color = if is_exact { exact_color(&color, is_gray) } else { stored_color(&color) };
    let format = Format { layout, bit_depth, color };
    let planes = to_planes(samples, image, &format, threads);
    // Beyond this, more data for the map brings much less than more data for the image.
    let quality = (u32::from(options.quality) * 3 / 4) as u8;
    let step = (!is_exact).then(|| step(quality, bit_depth));
    let settings = ImageSettings { step, speed: options.speed, film_grain: 0 };
    let (info, data) = encode_planes(image, planes, &format, &settings, threads, progress)?;
    let mut properties = image_properties(image, &info);
    properties.push(NewProperty::color(&color));
    Ok(NewItem { is_hidden: true, ..NewItem::new(b"av01", data, properties) })
}

fn encode_planes(
    image: &Image,
    planes: Vec<Grid<u16>>,
    &Format { layout, bit_depth, color }: &Format,
    settings: &ImageSettings,
    threads: &Threads,
    progress: &ImageProgress,
) -> Result<(StreamInfo, Vec<u8>), EncodeError> {
    let size = FrameSize::new(image.width as usize, image.height as usize);
    let picture = Picture::from_planes(size, bit_depth, layout, color, planes);
    encode_image(picture, settings, threads, progress)
}

/// The bits per sample of an image, as far as a file can store them.
fn stored_depth(image: &Image) -> u8 {
    match image.bit_depth {
        ..=8 => 8,
        9 | 10 => 10,
        _ => 12,
    }
}

/// Whether the file will have exactly the same pixels as an image that is stored with this layout and
/// bit depth.
fn is_exact(
    image: &Image,
    options: &EncodeOptions,
    layout: Option<ChromaLayout>,
    bit_depth: Option<u8>,
    is_gray: bool,
) -> bool {
    let has_all_colors = match layout {
        None | Some(ChromaLayout::Yuv444) => true,
        Some(ChromaLayout::Monochrome) => is_gray,
        Some(_) => false,
    };
    let has_all_bits = image.bit_depth <= bit_depth.unwrap_or(12).into();
    (options.lossless || options.quality == 100) && has_all_colors && has_all_bits
}

/// Checks how Exif data begins, and leaves out the letters that JPEG files have in front of it.
fn find_exif(data: &[u8]) -> Result<&[u8], EncodeError> {
    let exif = data.strip_prefix(b"Exif\0\0").unwrap_or(data);
    if exif.starts_with(b"II*\0") || exif.starts_with(b"MM\0*") {
        Ok(exif)
    } else {
        Err(EncodeError::Invalid("the Exif data does not begin with `II` or `MM`"))
    }
}

/// What a file says about each image.
fn image_properties(image: &Image, info: &StreamInfo) -> Vec<NewProperty> {
    vec![
        NewProperty::size(image.width, image.height),
        NewProperty::channels(info.layout.planes(), info.bit_depth),
        NewProperty::av1_config(info),
    ]
}

/// How large the steps between levels are for a quality from 0 to 100, in samples with 8 bits. The
/// finest ones depend on the number of bits.
fn step(quality: u8, bit_depth: u8) -> f32 {
    let quantizer = (u32::from(100 - quality.min(100)) * 255 + 50) / 100;
    step_size(quantizer.max(1) as u8, bit_depth)
}
