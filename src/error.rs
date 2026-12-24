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
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::Invalid(what) => write!(f, "invalid AV1 data: {what}"),
            DecodeError::Unsupported(what) => write!(f, "unsupported AV1 data: {what}"),
        }
    }
}

impl std::error::Error for DecodeError {}

pub(crate) type Result<T> = std::result::Result<T, DecodeError>;
