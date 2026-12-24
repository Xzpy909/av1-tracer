//! Why a video could not be decoded.

use std::fmt;

/// Why a video could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The data is not AV1, or it is damaged. The text says what is wrong.
    Invalid(&'static str),
    /// The data may be fine, but it uses something this crate does not handle. The text says what.
    Unsupported(&'static str),
    /// The frame needs an earlier one that is not there. Either that one was damaged, or decoding
    /// started in the middle of a video.
    MissingReference,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Invalid(what) => write!(f, "invalid AV1 data: {what}"),
            DecodeError::Unsupported(what) => write!(f, "unsupported AV1 data: {what}"),
            DecodeError::MissingReference => write!(f, "an earlier frame is missing"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub(crate) type Result<T, E = DecodeError> = std::result::Result<T, E>;
