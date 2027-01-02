//! Predicting samples from others that are already decoded.

pub(crate) mod blend;
pub(crate) mod cfl;
pub(crate) mod copy;
pub(crate) mod direct;
mod directional;
pub(crate) mod inter;
pub(crate) mod intra;
pub(crate) mod known;
pub(crate) mod warp;
