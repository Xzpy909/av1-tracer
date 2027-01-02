//! An AV1 video and AVIF image decoder and encoder in pure Rust, with no dependencies. Unsafe code is
//! only used for vector instructions, in two places for threads, and for one loop in assembly.
//!
//! For images and animations, see [`avif`]. It can also encode images.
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
//!
//! [`Encoder`] turns frames into packets, and [`IvfWriter`] puts these into a file.
//!
//! Programs that only read pictures can leave out the feature `video`, which is there by default. This
//! makes them smaller, but frames that are predicted from others are not supported then.

pub mod avif;
mod bits;
mod block;
mod canvas;
mod cdf;
mod decoder;
mod draw;
mod encode;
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
mod sample;
mod simd;
mod stream;
mod symbol;
mod tables;
mod threads;
mod tile;
mod transform;

pub use decoder::{read_info, Decoder};
pub use encode::{
    Analysis, ContentLight, DolbyVision, EncodedFrame, Encoder, EncoderSettings, FirstPass,
    Hdr10Plus, MasteringDisplay, Packet, Progress, Zone, ZoneQuality,
};
pub use error::{DecodeError, EncodeError};
pub use frame::{Frame, Plane};
pub use header::{ChromaLayout, ChromaPosition, ColorInfo, StreamInfo};
pub use simd::vector_instructions;
pub use stream::{IvfWriter, StreamReader};
