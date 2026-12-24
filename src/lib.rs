//! An AV1 video decoder in pure Rust, with no dependencies and no unsafe code.

mod bits;
mod block;
mod cdf;
mod decoder;
mod error;
mod filter;
mod frame;
mod grain;
mod grid;
mod header;
mod motion;
mod obu;
mod predict;
mod stream;
mod symbol;
mod tables;
mod tile;
mod transform;

pub use decoder::{read_info, Decoder};
pub use error::DecodeError;
pub use frame::{Frame, Plane};
pub use header::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};
pub use stream::StreamReader;
