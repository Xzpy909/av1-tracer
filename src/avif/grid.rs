//! Images that are stored as a grid of smaller ones. Many phones do this.

use super::boxes::{Item, Property, Reader};
use super::{decode_av1, Kept, MainImage, Options};
use crate::error::{DecodeError, Result};
use crate::frame::{FindTaker, Frame, Picture};
use crate::header::{ChromaLayout, FrameSize};
use crate::pool::{Pool, Shared};
use crate::sample::Sample;
use crate::threads::in_parallel;
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

/// Starting another thread for fewer pixels would take longer than it helps.
const PIXELS_PER_THREAD: usize = 500_000;

type Samples<T> = crate::grid::Grid<T>;
type SamplesMut<'a, T> = crate::grid::GridMut<'a, T>;

/// How tiles are put together.
pub(super) struct Grid {
    pub rows: usize,
    pub columns: usize,
    /// The size of the whole image. The last tiles may go beyond it.
    pub width: usize,
    pub height: usize,
}

impl Grid {
    pub fn parse(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        if r.u8()? != 0 {
            return Err(DecodeError::Unsupported("the version of the grid"));
        }
        let size = if r.u8()? & 1 == 1 { 4 } else { 2 };
        let (rows, columns) = (usize::from(r.u8()?) + 1, usize::from(r.u8()?) + 1);
        let (width, height) = (r.number(size)? as usize, r.number(size)? as usize);
        if width == 0 || height == 0 {
            return Err(DecodeError::Invalid("the grid has no size"));
        }
        Ok(Grid { rows, columns, width, height })
    }

    /// Tiles have to cover the image, and no tile may be completely outside of it. Two tiles cannot
    /// share a color sample.
    fn check_tile(&self, tile: &Frame) -> Result<()> {
        let (shift_x, shift_y) = match tile.layout() {
            ChromaLayout::Monochrome => (0, 0),
            layout => layout.shifts(),
        };
        let fits = |count: usize, tile: usize, whole: usize, shift: usize| {
            let covers = tile * count >= whole && tile * (count - 1) < whole;
            covers && (count == 1 || tile >> shift << shift == tile)
        };
        if fits(self.columns, tile.width(), self.width, shift_x)
            && fits(self.rows, tile.height(), self.height, shift_y)
        {
            Ok(())
        } else {
            Err(DecodeError::Invalid("the tiles do not fit the size of the image"))
        }
    }
}

impl MainImage<'_, '_> {
    /// Decodes tiles, and puts them together as `grid` says. `taker` may take the samples of the
    /// whole image.
    pub(super) fn decode_grid(
        &self,
        grid: &Item,
        tiles: &[&Item],
        options: &Options,
        kept: &Kept,
        taker: Option<Box<FindTaker>>,
    ) -> Result<Frame> {
        self.meta.check_properties(grid)?;
        let data = self.meta.data(grid)?;
        let grid = Grid::parse(&data)?;
        if tiles.len() != grid.rows * grid.columns {
            return Err(DecodeError::Invalid("the image has a wrong number of tiles"));
        }
        if grid.width.saturating_mul(grid.height) > options.max_pixels {
            return Err(DecodeError::TooLarge);
        }
        if tiles.iter().any(|tile| &tile.kind != b"av01") {
            return Err(DecodeError::Unsupported("tiles that are not AV1 images"));
        }
        // Tiles for the colors do not come here then, but those for the transparency do.
        let mut properties = tiles.iter().flat_map(|tile| self.meta.properties(tile));
        if properties.any(|property| matches!(property, Property::Transform(_))) {
            return Err(DecodeError::Unsupported("tiles that are turned"));
        }
        let data = self.meta.tile_data(tiles)?;
        // Reading a tile takes one thread, so it is best to decode some at the same time. If there are
        // few of them, more threads can still help to put them together.
        let most = tiles.len().max(grid.width * grid.height / PIXELS_PER_THREAD);
        let threads = options.threads.clamp(1, most);
        let threads_per_tile = options.threads.div_ceil(threads.min(tiles.len()));
        let assembly = Assembly::new(grid, taker);
        in_parallel(threads, vec![(); threads], |()| {
            // This keeps the memory for the next tile.
            kept.with_pool(threads_per_tile, |pool| {
                assembly.work(|i| {
                    decode_av1(self.meta, tiles[i], &data[i], options.max_pixels, pool, None)
                });
            });
        });
        assembly.finish()
    }
}

/// Puts tiles together while others are still decoded.
struct Assembly {
    grid: Grid,
    taker: Option<Box<FindTaker>>,
    /// The whole image. Nobody knows its format before the first tile is there.
    whole: OnceLock<Picture>,
    progress: Shared<Progress>,
}

/// A complete row of tiles.
#[derive(Clone)]
struct Row {
    number: usize,
    /// From left to right.
    tiles: Arc<[Frame]>,
}

struct Progress {
    /// The next tile to decode.
    next: usize,
    /// What all tiles have to be like.
    format: Option<TileFormat>,
    /// The tiles of rows that are not complete.
    tiles: Vec<Option<Frame>>,
    /// How many tiles of each row are missing, or were not compared with the first one yet.
    missing_tiles: Vec<usize>,
    /// For each band of the whole image, the rows of tiles that it needs, as far as they are there.
    rows: Vec<Vec<Row>>,
    /// How many others it still waits for.
    missing_rows: Vec<usize>,
    /// Bands that have all their tiles.
    ready: VecDeque<usize>,
    /// The number of bands that nobody has started.
    bands_left: usize,
    /// The first tile with an error.
    error: Option<(usize, DecodeError)>,
}

/// The size of a tile, and what its samples are like.
type TileFormat = (usize, usize, u8, ChromaLayout);

/// What a thread does next.
enum Step {
    Tile(usize),
    Band(usize, Vec<Row>),
    End,
}

impl Assembly {
    fn new(grid: Grid, taker: Option<Box<FindTaker>>) -> Self {
        let count = grid.rows * grid.columns;
        let progress = Progress {
            next: 0,
            format: None,
            tiles: vec![None; count],
            missing_tiles: vec![grid.columns; grid.rows],
            rows: Vec::new(),
            missing_rows: Vec::new(),
            ready: VecDeque::new(),
            bands_left: 0,
            error: None,
        };
        Assembly { grid, taker, whole: OnceLock::new(), progress: Shared::new(progress) }
    }

    /// Decodes tiles, and makes the bands that they complete, as long as there is something to do.
    fn work(&self, decode: impl Fn(usize) -> Result<Frame>) {
        /// Lets the other threads know about a panic.
        struct Guard<'a>(&'a Assembly);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    self.0.progress.fail();
                }
            }
        }
        let _guard = Guard(self);
        let (mut bytes, mut shorts) = (Vec::new(), Vec::new());
        loop {
            match self.progress.wait_for(Progress::next_step) {
                Step::Tile(index) => {
                    let tile = decode(index);
                    self.progress.change(|progress| self.add_tile(progress, index, tile));
                }
                Step::Band(band, rows) => {
                    let whole = self.whole.get().expect("the first tile is there");
                    match whole.bit_depth {
                        8 => self.make_band::<u8>(whole, band, &rows, &mut bytes),
                        _ => self.make_band::<u16>(whole, band, &rows, &mut shorts),
                    }
                }
                Step::End => return,
            }
        }
    }

    /// Takes over a tile, or the reason why there is none.
    fn add_tile(&self, progress: &mut Progress, index: usize, tile: Result<Frame>) {
        let tile = tile.and_then(|tile| {
            if index == 0 {
                self.grid.check_tile(&tile)?;
                self.begin(progress, &tile);
            }
            Ok(tile)
        });
        match tile {
            Ok(tile) => progress.tiles[index] = Some(tile),
            Err(error) => return progress.add_error(index, error),
        }
        let Some(format) = progress.format else { return };
        // The first tile shows whether those that were faster are right.
        let new = if index == 0 { 0..progress.tiles.len() } else { index..index + 1 };
        for index in new {
            let Some(tile) = &progress.tiles[index] else { continue };
            if tile_format(tile) != format {
                let error = DecodeError::Invalid("the tiles of the image do not fit together");
                return progress.add_error(index, error);
            }
            let row = index / self.grid.columns;
            progress.missing_tiles[row] -= 1;
            if progress.missing_tiles[row] == 0 {
                self.finish_row(progress, row, format.1);
            }
        }
    }

    /// Makes room for the whole image, as soon as the first tile is there.
    fn begin(&self, progress: &mut Progress, tile: &Frame) {
        /// The bands have so many rows, as a power of two.
        const BAND_LOG2: u32 = 6;
        let size = FrameSize::new(self.grid.width, self.grid.height);
        let (depth, layout, color) = (tile.bit_depth(), tile.layout(), tile.color());
        let (queue, taker) = (Pool::new(1).queue().clone(), self.taker.as_deref());
        let whole = Picture::new(size, depth, layout, color, (BAND_LOG2, 0), &queue, taker);
        let rows_of_tiles = |band: usize| {
            let rows = whole.band_rows(band, 0);
            (rows.end.min(self.grid.height) - 1) / tile.height() - rows.start / tile.height() + 1
        };
        let count = whole.band_count();
        progress.rows = vec![Vec::new(); count];
        progress.missing_rows = (0..count).map(rows_of_tiles).collect();
        progress.bands_left = count;
        progress.format = Some(tile_format(tile));
        self.whole.get_or_init(|| whole);
    }

    /// Passes on a row of tiles to all bands that have a part of it.
    fn finish_row(&self, progress: &mut Progress, number: usize, tile_height: usize) {
        let whole = self.whole.get().expect("the first tile is there");
        let tiles = &mut progress.tiles[number * self.grid.columns..][..self.grid.columns];
        let row = Row { number, tiles: tiles.iter_mut().filter_map(Option::take).collect() };
        let rows = number * tile_height..((number + 1) * tile_height).min(self.grid.height);
        for band in whole.band_of(rows.start, 0)..=whole.band_of(rows.end - 1, 0) {
            progress.rows[band].push(row.clone());
            progress.missing_rows[band] -= 1;
            if progress.missing_rows[band] == 0 {
                progress.ready.push_back(band);
            }
        }
    }

    /// Copies the samples of a band from the tiles. `memory` is for those who do not keep them.
    fn make_band<T: Sample>(
        &self,
        whole: &Picture,
        band: usize,
        rows: &[Row],
        memory: &mut Vec<Samples<T>>,
    ) {
        let Some(taker) = whole.taker() else {
            let mut output = whole.fill::<T>(band);
            for (plane, output) in output.planes().iter_mut().enumerate() {
                self.copy_tiles(whole, plane, rows, output);
            }
            return whole.finish(output);
        };
        memory.resize_with(whole.layout.planes(), Samples::default);
        for (plane, output) in memory.iter_mut().enumerate() {
            let (shift_x, shift_y) = whole.shifts(plane);
            let columns = 0..whole.band_width(shift_x);
            output.reuse(whole.band_rows(band, shift_y), columns, T::default());
            self.copy_tiles(whole, plane, rows, &mut output.view_mut());
        }
        taker.take(band, &memory.iter().map(Samples::view).collect::<Vec<_>>());
    }

    /// Copies the samples of a plane from some rows of tiles.
    fn copy_tiles<T: Sample>(
        &self,
        whole: &Picture,
        plane: usize,
        rows: &[Row],
        output: &mut SamplesMut<T>,
    ) {
        let (shift_x, shift_y) = whole.shifts(plane);
        let (width, height) = whole.size.plane_size(shift_x, shift_y);
        for row in rows {
            for (column, tile) in row.tiles.iter().enumerate() {
                let tile = tile.planes().nth(plane).expect("all tiles have the same planes");
                let (top, left) = (row.number * tile.height(), column * tile.width());
                let width = tile.width().min(width - left);
                let start = output.rows().start.max(top);
                let end = output.rows().end.min(height).min(top + tile.height());
                let samples = tile.part(start - top..end - top);
                for y in start..end {
                    let samples = samples.row(y - top, 0..width);
                    output.row_mut(y, left..left + width).copy_from_slice(samples);
                }
            }
        }
    }

    /// Gives the whole image after all threads are done.
    fn finish(self) -> Result<Frame> {
        if let Some((_, error)) = self.progress.into_inner().error {
            return Err(error);
        }
        let picture = self.whole.into_inner().expect("there is at least one tile");
        Ok(Frame { picture: Arc::new(picture) })
    }
}

impl Progress {
    /// Takes the next step, if there is one that can start now.
    fn next_step(&mut self) -> Option<Step> {
        if self.error.is_some() {
            // Only tiles before this one can still change the result. All of them have started.
            return Some(Step::End);
        }
        if let Some(band) = self.ready.pop_front() {
            self.bands_left -= 1;
            return Some(Step::Band(band, std::mem::take(&mut self.rows[band])));
        }
        if self.next < self.tiles.len() {
            self.next += 1;
            return Some(Step::Tile(self.next - 1));
        }
        (self.format.is_some() && self.bands_left == 0).then_some(Step::End)
    }

    fn add_error(&mut self, index: usize, error: DecodeError) {
        if self.error.as_ref().is_none_or(|(first, _)| index < *first) {
            self.error = Some((index, error));
        }
    }
}

fn tile_format(tile: &Frame) -> TileFormat {
    (tile.width(), tile.height(), tile.bit_depth(), tile.layout())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tests::{Random, ALL_LAYOUTS};
    use crate::frame::{AnyTaker, Taker};
    use crate::header::ColorInfo;
    use std::ops::Range;
    use std::sync::Mutex;
    use std::time::Duration;

    /// A tile as the decoder makes it, with a number in each sample.
    fn tile(size: FrameSize, depth: u8, layout: ChromaLayout, random: &mut Random) -> Frame {
        fn fill<T: Sample>(picture: &Picture, random: &mut Random) {
            for band in 0..picture.band_count() {
                let mut output = picture.fill::<T>(band);
                for plane in &mut output.planes() {
                    let samples = plane.data_mut().iter_mut();
                    samples.for_each(|sample| *sample = T::new(random.below(256) as i32));
                }
                picture.finish(output);
            }
        }
        let (queue, color) = (Pool::new(1).queue().clone(), ColorInfo::default());
        let picture = Picture::new(size, depth, layout, color, (6, 8), &queue, None);
        match depth {
            8 => fill::<u8>(&picture, random),
            _ => fill::<u16>(&picture, random),
        }
        Frame { picture: Arc::new(picture) }
    }

    /// The rows of a plane with their numbers, in any order.
    type Rows = Vec<(usize, Vec<u16>)>;

    /// Keeps the samples of all bands.
    #[derive(Default)]
    struct Collector(Mutex<Vec<Rows>>);

    impl<T: Sample> Taker<T> for Collector {
        fn take(&self, _: usize, planes: &[crate::grid::Grid<T, &[T]>]) {
            let mut rows = self.0.lock().unwrap();
            rows.resize(planes.len(), Vec::new());
            for (rows, plane) in rows.iter_mut().zip(planes) {
                rows.extend(plane.rows().map(|y| {
                    let samples = plane.row(y, plane.columns()).iter();
                    (y, samples.map(|sample| sample.to_u16()).collect())
                }));
            }
        }
    }

    /// Puts tiles together on several threads. They are ready after different times.
    fn assemble(
        size: [usize; 4],
        tiles: &[Result<Frame>],
        threads: usize,
        taker: Option<Box<FindTaker>>,
    ) -> Result<Frame> {
        let [rows, columns, width, height] = size;
        let assembly = Assembly::new(Grid { rows, columns, width, height }, taker);
        let decode = |i: usize| {
            if threads > 1 {
                std::thread::sleep(Duration::from_micros((i * 7 % 5 * 50) as u64));
            }
            tiles[i].clone()
        };
        in_parallel(threads, vec![(); threads], |()| assembly.work(decode));
        assembly.finish()
    }

    fn random_size(count: usize, random: &mut Random) -> (usize, usize) {
        // The last tile can go beyond the image.
        let tile = 2 * (1 + random.below(80));
        (tile, tile * count - random.below(tile))
    }

    #[test]
    fn all_samples_are_in_their_place() {
        let mut random = Random::new(1);
        for i in 0..60 {
            let (rows, columns) = (1 + random.below(5), 1 + random.below(4));
            let (tile_width, width) = random_size(columns, &mut random);
            let (tile_height, height) = random_size(rows, &mut random);
            let (depth, layout) = ([8, 10][i % 2], ALL_LAYOUTS[i / 2 % 4]);
            let tile_size = FrameSize::new(tile_width, tile_height);
            let tiles: Vec<_> = (0..rows * columns)
                .map(|_| Ok(tile(tile_size, depth, layout, &mut random)))
                .collect();
            let size = [rows, columns, width, height];
            let (threads, collector) = (1 + i % 5, Arc::new(Collector::default()));
            let taker = collector.clone();
            let find = move |picture: &Picture| {
                Some(match picture.bit_depth {
                    8 => AnyTaker::Bytes(taker.clone()),
                    _ => AnyTaker::Shorts(taker.clone()),
                })
            };
            let whole = assemble(size, &tiles, threads, None).unwrap();
            assemble(size, &tiles, threads, Some(Box::new(find))).unwrap();

            let name = format!("{size:?}, {tile_size:?}, {depth} bits, {layout:?}");
            assert_eq!((whole.width(), whole.height()), (width, height), "{name}");
            let mut taken = collector.0.lock().unwrap();
            assert_eq!(taken.len(), layout.planes());
            for (index, (plane, taken)) in whole.planes().zip(&mut *taken).enumerate() {
                taken.sort();
                assert!(taken.iter().map(|(y, _)| *y).take(plane.height()).eq(0..plane.height()));
                for (y, row) in plane.rows().enumerate() {
                    assert_eq!(row, &taken[y].1[..plane.width()], "{name}");
                    let tile = |x: usize| {
                        let plane = tiles[0].as_ref().unwrap().planes().nth(index).unwrap();
                        let (width, height) = (plane.width(), plane.height());
                        let tile = tiles[y / height * columns + x / width].as_ref().unwrap();
                        tile.planes().nth(index).unwrap().row(y % height)[x % width]
                    };
                    assert!(row.iter().enumerate().all(|(x, &sample)| sample == tile(x)), "{name}");
                }
            }
        }
    }

    /// The error is always that of the first tile with one.
    #[test]
    fn threads_find_the_same_error() {
        let mut random = Random::new(1);
        let size =
            |range: Range<usize>, random: &mut Random| range.start + random.below(range.len());
        for _ in 0..40 {
            let (rows, columns) = (size(1..5, &mut random), size(1..5, &mut random));
            let mut tiles: Vec<Result<Frame>> = (0..rows * columns)
                .map(|_| Ok(tile(FrameSize::new(16, 16), 8, ChromaLayout::Yuv420, &mut random)))
                .collect();
            for _ in 0..1 + random.below(4) {
                let index = random.below(tiles.len());
                tiles[index] = match random.below(3) {
                    0 => Ok(tile(FrameSize::new(16, 16), 10, ChromaLayout::Yuv420, &mut random)),
                    1 => Ok(tile(FrameSize::new(8, 16), 8, ChromaLayout::Yuv420, &mut random)),
                    _ => Err(DecodeError::Unsupported("this tile")),
                };
            }
            let size = [rows, columns, 16 * columns, 16 * rows];
            let error = |threads| assemble(size, &tiles, threads, None).err();
            let expected = error(1);
            for threads in 2..6 {
                assert_eq!(error(threads), expected, "{size:?}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "a bug")]
    fn panics_do_not_block_other_threads() {
        let assembly = Assembly::new(Grid { rows: 4, columns: 4, width: 64, height: 64 }, None);
        let (size, layout) = (FrameSize::new(16, 16), ChromaLayout::Yuv420);
        let decode = |i: usize| match i {
            9 => panic!("a bug"),
            _ => Ok(tile(size, 8, layout, &mut Random::new(i as u64 + 1))),
        };
        // One thread alone finds the bug. With others, they may be the first to panic.
        in_parallel(1, vec![(); 1], |()| assembly.work(decode));
    }
}
