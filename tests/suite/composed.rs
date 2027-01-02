//! AVIF images that are put together from others: overlays, and grids of other things than plain tiles.
//!
//! The parts are lossless, so the results are exact.

use crate::damage::Random;
use crate::image_encoder::picture;
use av1_tracer::avif::{self, EncodeOptions, Image, Options, Pixels};
use av1_tracer::DecodeError;

fn new_box(kind: &[u8; 4], content: &[u8]) -> Vec<u8> {
    [&(content.len() as u32 + 8).to_be_bytes()[..], kind, content].concat()
}

/// The content of the first box with this name.
fn find_box<'a>(file: &'a [u8], kind: &[u8; 4]) -> &'a [u8] {
    let at = file.windows(4).position(|name| name == kind).unwrap();
    let size = u32::from_be_bytes(file[at - 4..at].try_into().unwrap()) as usize;
    &file[at + 4..at - 4 + size]
}

/// Changes to a part.
const QUARTER_TURN: (&[u8; 4], &[u8]) = (b"irot", &[1]);
const FLIP: (&[u8; 4], &[u8]) = (b"imir", &[1]);

struct Item {
    kind: &'static [u8; 4],
    data: Vec<u8>,
    properties: Vec<Vec<u8>>,
    parts: Vec<u16>,
    /// The item that this is the transparency of.
    alpha_of: Option<u16>,
}

impl Item {
    fn with(mut self, (kind, content): (&[u8; 4], &[u8])) -> Self {
        self.properties.push(new_box(kind, content));
        self
    }
}

/// An AV1 image. With a single channel, it can be the transparency of another one.
fn av1(image: &Image) -> Item {
    let mut options = EncodeOptions::default();
    (options.quality, options.speed) = (100, 9);
    let file = avif::encode(image, &options).unwrap();
    let mut properties = vec![size(image.width, image.height)];
    properties.extend([b"av1C", b"colr"].map(|kind| new_box(kind, find_box(&file, kind))));
    let data = find_box(&file, b"mdat").to_vec();
    Item { kind: b"av01", data, properties, parts: Vec::new(), alpha_of: None }
}

fn alpha(image: &Image, of: u16) -> Item {
    let kind = b"\0\0\0\0urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
    Item { alpha_of: Some(of), ..av1(image).with((b"auxC", kind)) }
}

fn size(width: u32, height: u32) -> Vec<u8> {
    new_box(b"ispe", &[[0; 4], width.to_be_bytes(), height.to_be_bytes()].concat())
}

fn grid(rows: u8, columns: u8, width: u16, height: u16, parts: &[u16]) -> Item {
    let mut data = vec![0, 0, rows - 1, columns - 1];
    data.extend([width, height].map(u16::to_be_bytes).concat());
    let properties = vec![size(width.into(), height.into())];
    Item { kind: b"grid", data, properties, parts: parts.to_vec(), alpha_of: None }
}

/// Puts each part at a place. The numbers have 32 bits if they are too large for 16.
fn overlay(background: [u16; 4], [width, height]: [u32; 2], parts: &[(u16, i32, i32)]) -> Item {
    let places: Vec<i32> = parts.iter().flat_map(|&(_, x, y)| [x, y]).collect();
    let is_large = places.iter().any(|&place| i16::try_from(place).is_err()) || width > 0xffff;
    let number = |value: i32| value.to_be_bytes()[if is_large { 0 } else { 2 }..].to_vec();
    let mut data = vec![0, is_large.into()];
    data.extend(background.map(u16::to_be_bytes).concat());
    data.extend([width as i32, height as i32].into_iter().chain(places).flat_map(number));
    let parts = parts.iter().map(|part| part.0).collect();
    Item { kind: b"iovl", data, properties: vec![size(width, height)], parts, alpha_of: None }
}

/// Makes a file. The items have the numbers 1, 2, 3 and so on, and the first one is the image.
fn file(items: &[Item]) -> Vec<u8> {
    let (mut infos, mut places, mut references) = (Vec::new(), Vec::new(), vec![0; 4]);
    let (mut properties, mut uses, mut data) = (Vec::new(), Vec::new(), Vec::new());
    let mut property_count = 0;
    let count = items.len() as u16;
    for (id, item) in (1u16..).zip(items) {
        let info = [&[2, 0, 0, 0][..], &id.to_be_bytes(), &[0; 2], item.kind, &[0]].concat();
        infos.extend(new_box(b"infe", &info));
        // Everything is in the `idat` box.
        places.extend([id, 1, 0, 1].map(u16::to_be_bytes).concat());
        places.extend([data.len(), item.data.len()].map(|n| (n as u32).to_be_bytes()).concat());
        data.extend(&item.data);
        uses.extend(id.to_be_bytes());
        uses.push(item.properties.len() as u8);
        for property in &item.properties {
            property_count += 1;
            uses.push(property_count);
            properties.extend(property);
        }
        let mut refer = |kind, ids: &[u16]| {
            let ids = ids.iter().flat_map(|id| id.to_be_bytes());
            let mut content = [id, 0].map(u16::to_be_bytes).concat();
            content.extend(ids);
            let count = (content.len() / 2 - 2) as u16;
            content[2..4].copy_from_slice(&count.to_be_bytes());
            references.extend(new_box(kind, &content));
        };
        if !item.parts.is_empty() {
            refer(b"dimg", &item.parts);
        }
        if let Some(of) = item.alpha_of {
            refer(b"auxl", &[of]);
        }
    }
    let counted = |start: &[u8], count: &[u8], content: Vec<u8>| [start, count, &content].concat();
    let uses = counted(&[0; 4], &u32::from(count).to_be_bytes(), uses);
    let meta = [
        vec![0; 4],
        new_box(b"hdlr", b"\0\0\0\0\0\0\0\0pict\0\0\0\0\0\0\0\0\0\0\0\0\0"),
        new_box(b"pitm", &[0, 0, 0, 0, 0, 1]),
        new_box(b"iloc", &counted(&[1, 0, 0, 0, 0x44, 0], &count.to_be_bytes(), places)),
        new_box(b"iinf", &counted(&[0; 4], &count.to_be_bytes(), infos)),
        new_box(b"iref", &references),
        new_box(b"iprp", &[new_box(b"ipco", &properties), new_box(b"ipma", &uses)].concat()),
        new_box(b"idat", &data),
    ];
    [new_box(b"ftyp", b"avif\0\0\0\0avifmif1"), new_box(b"meta", &meta.concat())].concat()
}

/// The pixel at a place, always with three colors and transparency.
fn pixel(image: &Image, x: u32, y: u32) -> [u8; 4] {
    let Pixels::U8(samples) = &image.pixels else { panic!("there should be 8 bits") };
    let channels = image.channels as usize;
    let pixel = &samples[(y * image.width + x) as usize * channels..][..channels];
    match *pixel {
        [gray] => [gray, gray, gray, 255],
        [gray, alpha] => [gray, gray, gray, alpha],
        [red, green, blue] => [red, green, blue, 255],
        [red, green, blue, alpha] => [red, green, blue, alpha],
        _ => panic!("there should be 1 to 4 channels"),
    }
}

/// Decodes a file, and checks all pixels.
fn check(items: &[Item], expected: Image, name: &str) {
    let file = file(items);
    let image = avif::decode(&file).unwrap_or_else(|error| panic!("{name}: {error}"));
    let info = avif::read_info(&file).unwrap();
    assert_eq!((info.width, info.height), (image.width, image.height), "{name}");
    let has_alpha = image.channels % 2 == 0;
    assert_eq!((info.bit_depth, info.has_alpha), (image.bit_depth, has_alpha), "{name}");
    assert_eq!((image.width, image.height), (expected.width, expected.height), "{name}");
    assert_eq!(image.channels, expected.channels, "{name}");
    let mut options = Options::default();
    options.rgba = true;
    let rgba = avif::decode_with(&file, &options).unwrap();
    assert_eq!((rgba.width, rgba.height, rgba.channels), (image.width, image.height, 4), "{name}");
    for (x, y) in (0..image.height).flat_map(|y| (0..image.width).map(move |x| (x, y))) {
        let (own, expected) = (pixel(&image, x, y), pixel(&expected, x, y));
        assert_eq!(own, expected, "{name}: column {x}, row {y}");
        assert_eq!(pixel(&rgba, x, y), expected, "{name}: column {x}, row {y} as RGBA");
    }
}

/// Calculates each pixel of an image.
fn image(width: u32, height: u32, channels: u32, find: impl Fn(u32, u32) -> [u8; 4]) -> Image {
    let pixels = (0..width * height)
        .flat_map(|i| find(i % width, i / width).into_iter().take(channels as usize));
    Image::srgb(width, height, channels, pixels.collect())
}

/// The pixel of a picture that lies with its corner at a place, if there is one.
fn at(image: &Image, x: u32, y: u32, [left, top]: [i32; 2]) -> Option<[u8; 4]> {
    let (x, y) = (x as i32 - left, y as i32 - top);
    let is_inside = (0..image.width as i32).contains(&x) && (0..image.height as i32).contains(&y);
    is_inside.then(|| pixel(image, x as u32, y as u32))
}

#[test]
fn overlays() {
    let (a, b) = (picture(40, 30, 3), image(24, 50, 3, |x, y| [9, x as u8, y as u8, 0]));
    for places in [[[3, 5], [30, 10]], [[-7, -9], [50, 20]], [[40_000, 0], [-20, -40_000]]] {
        let [first, second] = places;
        let parts = [(2, first[0], first[1]), (3, second[0], second[1])];
        let items = [overlay([0xffff, 0, 0x8080, 0xffff], [64, 48], &parts), av1(&a), av1(&b)];
        let expected = image(64, 48, 3, |x, y| {
            let top = at(&b, x, y, second).or_else(|| at(&a, x, y, first));
            top.unwrap_or([255, 0, 128, 255])
        });
        check(&items, expected, &format!("{places:?}"));
    }

    // Nothing behind the picture
    let items = [overlay([0; 4], [64, 48], &[(2, 3, 5)]), av1(&a)];
    let expected = image(64, 48, 4, |x, y| at(&a, x, y, [3, 5]).unwrap_or_default());
    check(&items, expected, "transparent background");

    // Turned and flipped at the end
    let whole = overlay([0, 0, 0, 0xffff], [64, 48], &[(2, 3, 5)]).with(QUARTER_TURN).with(FLIP);
    let expected =
        image(48, 64, 3, |x, y| at(&a, 63 - y, 47 - x, [3, 5]).unwrap_or([0, 0, 0, 255]));
    let items = [whole, av1(&a)];
    let file = file(&items);
    let mut options = Options::default();
    options.apply_transforms = false;
    let not_turned = avif::decode_with(&file, &options).unwrap();
    assert_eq!((not_turned.width, not_turned.height), (64, 48));
    check(&items, expected, "turned overlay");
}

#[test]
fn transparent_layers() {
    let (a, b) = (picture(64, 48, 3), image(64, 48, 3, |x, y| [200, 3 * x as u8, 5 * y as u8, 0]));
    let mask = image(64, 48, 1, |x, y| [(4 * x + y / 16) as u8; 4]);
    let mix = |below: u8, above: u8, alpha: u8| {
        let [below, above, alpha] = [below, above, alpha].map(f64::from);
        ((above * alpha + below * (255.0 - alpha)) / 255.0).round() as u8
    };
    let layers = [(2, 0, 0), (3, 0, 0)];
    let items = [overlay([0, 0, 0, 0xffff], [64, 48], &layers), av1(&a), av1(&b), alpha(&mask, 3)];
    let expected = image(64, 48, 3, |x, y| {
        let (below, above) = (pixel(&a, x, y), pixel(&b, x, y));
        let alpha = pixel(&mask, x, y)[0];
        [0, 1, 2, 3].map(|c| if c == 3 { 255 } else { mix(below[c], above[c], alpha) })
    });
    check(&items, expected, "transparent layer");

    // Transparency for the whole image
    let items = [overlay([0, 0, 0, 0xffff], [64, 48], &layers[..1]), av1(&a), alpha(&mask, 1)];
    let expected = image(64, 48, 4, |x, y| {
        let [red, green, blue, _] = pixel(&a, x, y);
        [red, green, blue, pixel(&mask, x, y)[0]]
    });
    check(&items, expected, "transparent overlay");
}

/// Usual grids are put together while their tiles are decoded. The last tiles go beyond the image.
#[test]
fn plain_grids() {
    let whole = image(250, 210, 3, |x, y| [x as u8, y as u8, (x ^ y) as u8, 0]);
    let mask = image(250, 210, 1, |x, y| [(x / 2 + y / 3) as u8; 4]);
    let tiles = |whole: &Image, channels| {
        let tile = |i: u32| {
            let (left, top) = (i % 3 * 90, i / 3 * 80);
            image(90, 80, channels, |x, y| pixel(whole, (left + x).min(249), (top + y).min(209)))
        };
        (0..9).map(tile).collect::<Vec<_>>()
    };
    let parts: Vec<u16> = (2..11).collect();
    let mut items = vec![grid(3, 3, 250, 210, &parts)];
    items.extend(tiles(&whole, 3).iter().map(av1));
    check(&items, whole.clone(), "plain grid");

    items.extend((2..).zip(tiles(&mask, 1)).map(|(of, tile)| alpha(&tile, of)));
    let expected = image(250, 210, 4, |x, y| {
        let [red, green, blue, _] = pixel(&whole, x, y);
        [red, green, blue, pixel(&mask, x, y)[0]]
    });
    check(&items, expected, "grid with transparency");

    // The same error with any number of threads
    items[5].data.truncate(40);
    items[3].data.truncate(20);
    let file = file(&items);
    let error = |threads| {
        let mut options = Options::default();
        options.threads = threads;
        avif::decode_with(&file, &options).unwrap_err()
    };
    for threads in 2..6 {
        assert_eq!(error(threads), error(1));
    }
}

/// Gray images have no colors, if there are none around them either.
#[test]
fn gray_parts() {
    let part = image(40, 30, 1, |x, y| [(5 * x + y) as u8; 4]);
    for (background, channels) in [
        ([0x8080, 0x8080, 0x8080, 0xffff], 1),
        ([0; 4], 2),
        ([0, 0, 0x8080, 0xffff], 3),
        ([0, 0, 0x8080, 0], 4),
    ] {
        let items = [overlay(background, [64, 48], &[(2, 3, 5)]), av1(&part)];
        let around = background.map(|sample| (sample >> 8) as u8);
        let expected =
            image(64, 48, channels, |x, y| match at(&part, x, y, [3, 5]).unwrap_or(around) {
                [gray, .., alpha] if channels == 2 => [gray, alpha, 0, 0],
                pixel => pixel,
            });
        check(&items, expected, &format!("gray on {background:?}"));
    }
    let colors = picture(40, 30, 3);
    let items = [grid(1, 2, 80, 30, &[2, 3]), av1(&part).with(FLIP), av1(&colors).with(FLIP)];
    let expected = image(80, 30, 3, |x, y| match x {
        0..40 => pixel(&part, 39 - x, y),
        _ => pixel(&colors, 79 - x, y),
    });
    check(&items, expected, "gray next to colors");
}

#[test]
fn unusual_grids() {
    let (a, b) = (picture(64, 80, 3), image(64, 80, 3, |x, y| [x as u8, 7, 2 * y as u8, 0]));
    // Each part is turned, and the last one is cut off.
    let turned = |image: &Image, x: u32, y: u32| pixel(image, 63 - y, x);
    let items =
        [grid(1, 2, 150, 64, &[2, 3]), av1(&a).with(QUARTER_TURN), av1(&b).with(QUARTER_TURN)];
    let expected = image(150, 64, 3, |x, y| match x {
        0..80 => turned(&a, x, y),
        _ => turned(&b, x - 80, y),
    });
    check(&items, expected, "turned tiles");

    // A grid of two grids, and one of an overlay and a grid
    let row = |x: u32, y: u32| if x < 64 { pixel(&a, x, y) } else { pixel(&b, x - 64, y) };
    let expected = || image(128, 160, 3, |x, y| row(if y < 80 { x } else { 127 - x }, y % 80));
    let whole = || grid(2, 1, 128, 160, &[2, 3]);
    let (upper, lower) = (grid(1, 2, 128, 80, &[4, 5]), grid(1, 2, 128, 80, &[4, 5]).with(FLIP));
    check(&[whole(), upper, lower, av1(&a), av1(&b)], expected(), "grid of grids");
    let upper = overlay([0, 0, 0, 0xffff], [128, 80], &[(4, 0, 0), (5, 64, 0)]);
    let lower = grid(1, 2, 128, 80, &[4, 5]).with(FLIP);
    check(&[whole(), upper, lower, av1(&a), av1(&b)], expected(), "grid with an overlay");
}

/// Nothing here may take long, or need much memory.
#[test]
fn refused_images() {
    let tile = || av1(&picture(64, 64, 3));
    let black = [0, 0, 0, 0xffff];
    let many = |id| vec![(id, 0, 0); 5000];
    let bright = Image { color: av1_tracer::ColorInfo::HDR, ..picture(64, 64, 3) };
    let cases = [
        ("itself", vec![overlay(black, [64, 64], &[(1, 0, 0)])]),
        ("a circle", vec![grid(1, 1, 64, 64, &[2]), grid(1, 1, 64, 64, &[1])]),
        ("a large canvas", vec![overlay(black, [1 << 30, 1 << 30], &[(2, 0, 0)]), tile()]),
        ("many layers", {
            let layer = |id| overlay(black, [4000, 4000], &many(id));
            vec![layer(2), layer(3), layer(4), tile()]
        }),
        ("many tiny layers", {
            let layer = |id| overlay(black, [1, 1], &many(id));
            vec![layer(2), layer(3), layer(4), tile()]
        }),
        ("different colors", {
            vec![overlay(black, [64, 64], &[(2, 0, 0), (3, 0, 0)]), tile(), av1(&bright)]
        }),
        ("no parts", vec![overlay(black, [64, 64], &[])]),
        ("no size", vec![overlay(black, [0, 64], &[(2, 0, 0)]), tile()]),
        ("a missing part", vec![overlay(black, [64, 64], &[(7, 0, 0)]), tile()]),
        ("tiles that do not fit", {
            let turned = av1(&picture(64, 80, 3)).with(QUARTER_TURN);
            vec![grid(1, 2, 128, 64, &[2, 3]), tile(), turned]
        }),
        ("tiles that are too small", {
            vec![grid(1, 2, 200, 64, &[2, 2]), tile().with(QUARTER_TURN)]
        }),
        ("turned tiles for the transparency", {
            let whole = Item { alpha_of: Some(1), ..grid(1, 1, 64, 64, &[3]) };
            let kind = b"\0\0\0\0urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
            let mask = av1(&image(64, 64, 1, |x, _| [x as u8; 4])).with(QUARTER_TURN);
            vec![tile(), whole.with((b"auxC", kind)), mask]
        }),
    ];
    for (name, items) in cases {
        let file = file(&items);
        let _ = avif::read_info(&file);
        let result = avif::decode(&file).map(|image| (image.width, image.height));
        let is_right = match result {
            Err(DecodeError::TooLarge) => name == "a large canvas",
            Err(DecodeError::Unsupported(_) | DecodeError::Invalid(_)) => name != "a large canvas",
            _ => false,
        };
        assert!(is_right, "{name}: {result:?}");
    }
}

#[test]
fn damaged_files() {
    let mask = image(32, 32, 1, |x, _| [8 * x as u8; 4]);
    let file = file(&[
        grid(1, 2, 64, 32, &[2, 3]),
        overlay([0; 4], [32, 32], &[(4, -3, 5), (4, 9, 9)]),
        av1(&picture(32, 32, 3)).with(QUARTER_TURN),
        av1(&picture(32, 32, 3)),
        alpha(&mask, 4),
    ]);
    let mut options = Options::default();
    options.max_pixels = 1 << 16;
    assert!(avif::decode_with(&file, &options).is_ok());
    let mut random = Random(1);
    for i in 0..1500 {
        let mut file = file.clone();
        for _ in 0..=i % 3 {
            let at = random.below(file.len().min(if i % 4 == 0 { usize::MAX } else { 1300 }));
            file[at] = if i % 2 == 0 { file[at] ^ 1 << random.below(8) } else { 0xff };
        }
        let (image, info) = (avif::decode_with(&file, &options), avif::read_info(&file));
        if let (Ok(image), Ok(info)) = (image, info) {
            assert_eq!(info.has_alpha, image.channels % 2 == 0, "change {i}");
        }
    }
}
