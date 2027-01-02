//! Reads JPEG photos, so that they can become AVIF files with everything that belongs to them. This
//! includes the gain maps for HDR screens that phones store in such files.
//!
//! ```no_run
//! use av1_tracer::avif::{self, jpeg, EncodeOptions};
//!
//! let photo = std::fs::read("photo.jpg")?;
//! let mut options = EncodeOptions::default();
//! options.gain_map = jpeg::decode_gain_map(&photo)?;
//! options.exif = jpeg::read_exif(&photo)?;
//! options.xmp = jpeg::read_xmp(&photo)?;
//! let file = avif::encode(&jpeg::decode(&photo)?, &options)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod gain_map;
mod headers;
mod pixels;
mod scan;

use super::profile::find_color;
use super::raster::Raster;
use super::{GainMap, Image, Options, Pixels, Upsampling};
use crate::error::{DecodeError, Result};
use crate::header::{ChromaLayout, ColorInfo};
use headers::Headers;
use scan::Coefficients;

/// What a JPEG file says about its image. This is known without decoding it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct JpegInfo {
    /// The width in pixels, after turning the image as the Exif data says.
    pub width: u32,
    /// The height in pixels, after turning the image.
    pub height: u32,
    /// How the colors are stored. An AVIF file with more color samples than this gets larger, but
    /// not better. For layouts that AV1 does not have, this is [`ChromaLayout::Yuv444`].
    pub layout: ChromaLayout,
    /// Whether there is a gain map for HDR screens, which [`decode_gain_map`] decodes.
    pub has_gain_map: bool,
}

/// Whether a file begins like a JPEG file.
pub fn is_jpeg(file: &[u8]) -> bool {
    file.starts_with(&[0xff, 0xd8, 0xff])
}

/// Reads the size and other facts about the image, without decoding it.
pub fn read_info(file: &[u8]) -> Result<JpegInfo, DecodeError> {
    let headers = Headers::read(file)?;
    let frame = headers.frame()?;
    let (mut size, mut layout) = ((frame.width, frame.height), frame.layout());
    if headers.orientation() > 4 {
        size = (size.1, size.0);
        if layout == ChromaLayout::Yuv422 {
            // The color planes have half the height then, and AV1 cannot store this.
            layout = ChromaLayout::Yuv444;
        }
    }
    let has_gain_map = gain_map::find(file)?.is_some();
    Ok(JpegInfo { width: size.0 as u32, height: size.1 as u32, layout, has_gain_map })
}

/// Decodes the image of a JPEG file. It has 3 channels, or 1 if the file has no colors.
/// [`Options::rgba`] can change that.
///
/// Pictures for printing (CMYK), and those with arithmetic coding, more than 8 bits or without any
/// loss are not supported.
pub fn decode(file: &[u8]) -> Result<Image, DecodeError> {
    decode_with(file, &Options::default())
}

/// Decodes the image of a JPEG file with other settings.
///
/// If the image is encoded with the layout of [`JpegInfo::layout`], [`Upsampling::Nearest`] keeps the
/// color samples of the file. Otherwise they get blurred a bit.
pub fn decode_with(file: &[u8], options: &Options) -> Result<Image, DecodeError> {
    let headers = Headers::read(file)?;
    let image = decode_image(file, &headers, options)?;
    let icc_profile = headers.icc_profile();
    let color = match &icc_profile {
        Some(profile) => {
            find_color(profile).unwrap_or(ColorInfo { full_range: true, ..ColorInfo::default() })
        }
        None => ColorInfo::SRGB,
    };
    turn(Image { color, icc_profile, ..image }, headers.orientation(), options)
}

/// Decodes the gain map of a photo, which leads to a version for HDR screens. Gives nothing if the
/// file has none.
///
/// Photos from Android phones (Ultra HDR) and iPhones have one, and so have files from other programs
/// that follow ISO 21496-1 or its predecessor from Adobe.
pub fn decode_gain_map(file: &[u8]) -> Result<Option<GainMap>, DecodeError> {
    decode_gain_map_with(file, &Options::default())
}

/// Decodes the gain map with other settings. Use the same value of [`Options::apply_transforms`] as
/// for the image.
pub fn decode_gain_map_with(
    file: &[u8],
    options: &Options,
) -> Result<Option<GainMap>, DecodeError> {
    let Some(found) = gain_map::find(file)? else { return Ok(None) };
    let options = &Options { upsampling: Upsampling::Bilinear, rgba: false, ..options.clone() };
    let map = decode_image(found.file, &found.headers, options)?;
    let main = Headers::read(file)?;
    // The map lies on the image as it is stored.
    let map = turn(map, main.orientation(), options)?;
    let gain_map = found.finish(map, main.icc_profile().as_deref())?;
    gain_map.check().map_err(DecodeError::Invalid)?;
    Ok(Some(gain_map))
}

/// Reads the Exif data, such as the settings of the camera. It begins with the letters `II` or `MM`.
///
/// The orientation in it is always the normal one, because [`decode`] has already turned the image.
pub fn read_exif(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    Ok(Headers::read(file)?.upright_exif())
}

/// Reads the XMP data, which is XML text. If there is too much for one part of the file, the rest of
/// it is left out.
pub fn read_xmp(file: &[u8]) -> Result<Option<Vec<u8>>, DecodeError> {
    Ok(Headers::read(file)?.xmp.map(<[u8]>::to_vec))
}

/// Decodes an image without its colors having a meaning yet.
fn decode_image(file: &[u8], headers: &Headers, options: &Options) -> Result<Image> {
    let frame = headers.frame()?;
    if frame.width * frame.height > options.max_pixels {
        return Err(DecodeError::TooLarge);
    }
    let coefficients = Coefficients::read(file, &frame)?;
    let mut samples = pixels::draw(&coefficients, &frame, headers.has_rgb(&frame), options);
    let mut channels = if frame.components.len() == 1 { 1 } else { 3 };
    if options.rgba {
        let pixels = samples.chunks_exact(channels);
        samples = pixels.flat_map(|p| [p[0], p[channels / 2], p[channels - 1], 255]).collect();
        channels = 4;
    }
    Ok(Image::srgb(frame.width as u32, frame.height as u32, channels as u32, samples))
}

/// Turns an image as the Exif data says.
fn turn(image: Image, orientation: u8, options: &Options) -> Result<Image> {
    let transforms = headers::transforms(orientation);
    let Pixels::U8(samples) = image.pixels else { unreachable!("JPEG files have 8 bits here") };
    let mut raster = Raster {
        width: image.width as usize,
        height: image.height as usize,
        channels: image.channels as usize,
        samples,
    };
    if options.apply_transforms {
        let transforms: Vec<_> = transforms.iter().collect();
        raster = raster.apply(&transforms, options.threads)?;
    }
    let (width, height) = (raster.width as u32, raster.height as u32);
    Ok(Image { width, height, pixels: Pixels::U8(raster.samples), ..image })
}
