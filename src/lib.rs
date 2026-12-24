//! An AV1 video and AVIF image decoder in pure Rust, with no dependencies and no unsafe code.
//!
//! For images and animations, see [`avif`].
//!
//! [`Decoder`] takes the packets of a video and gives frames. For files that hold nothing but AV1,
//! such as `.ivf` and `.obu`, [`StreamReader`] finds the packets. For MP4, Matroska and WebM they
//! come from a demuxer.
//!
//! ```
//! use av1_tracer::{Decoder, DecodeError, StreamReader};
//!
//! fn print_frames(file: &[u8]) -> Result<(), DecodeError> {
//!     let mut decoder = Decoder::new();
//!     for packet in StreamReader::new(file)? {
//!         for frame in decoder.decode(&packet?)? {
//!             println!("{}x{}, {} bits", frame.width(), frame.height(), frame.bit_depth());
//!             for plane in frame.planes() {
//!                 for row in plane.rows() {
//!                     // `row` is a slice with the samples, as `u16` for all bit depths.
//!                     assert_eq!(row.len(), plane.width());
//!                 }
//!             }
//!         }
//!     }
//!     Ok(())
//! }
//! # print_frames(include_bytes!("../tests/data/inter.ivf")).unwrap();
//! ```
//!
//! Damaged files give errors, never a panic. After an error in a video, decoding can go on with the next
//! packet.

pub mod avif;
mod bits;
mod block;
mod cdf;
mod decoder;
mod draw;
mod error;
mod filter;
mod frame;
mod grain;
mod grid;
mod header;
mod motion;
mod obu;
mod pool;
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
