//! Why a video could not be decoded or encoded.

use std::fmt;

/// Why a video could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The data is not AV1, or it is damaged. The text says what is wrong.
    Invalid(&'static str),
    /// The data may be fine, but it uses something this crate does not handle. The text says what.
    Unsupported(&'static str),
    /// The image or the frame is larger than the program allows. The limits are
    /// [`Options::max_pixels`](crate::avif::Options::max_pixels) and
    /// [`Decoder::set_max_samples`](crate::Decoder::set_max_samples).
    TooLarge,
    /// The frame needs an earlier one that is not there. Either that one was damaged, or decoding
    /// started in the middle of a video.
    MissingReference,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Invalid(what) => write!(f, "invalid data: {what}"),
            DecodeError::Unsupported(what) => write!(f, "not supported: {what}"),
            DecodeError::TooLarge => write!(f, "larger than allowed"),
            DecodeError::MissingReference => write!(f, "an earlier frame is missing"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Why something could not be encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EncodeError {
    /// The settings or the frames are not possible in AV1. The text says what is wrong.
    Invalid(&'static str),
    /// AV1 allows this, but the encoder does not do it. The text says what.
    Unsupported(&'static str),
}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EncodeError::Invalid(what) => write!(f, "cannot be encoded: {what}"),
            EncodeError::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for EncodeError {}

pub(crate) type Result<T, E = DecodeError> = std::result::Result<T, E>;
