use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use bifrost::{Config, Error, HnswIndex, NodeIndex, NodeMeta, VERSION, load_file};

const V3_IDS: [u64; 3] = [100, 200, 300];
const V4_IDS: [u64; 3] = [100, (1_u64 << 32) + 100, u64::MAX];
const NODES_START: usize = 64 + 3 * 2 * 4;

fn decode_hex(input: &str) -> Vec<u8> {
    let compact = input.trim();
    assert_eq!(compact.len() % 2, 0);
    compact
        .as_bytes()
        .chunks_exact(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair).unwrap();
            u8::from_str_radix(text, 16).unwrap()
        })
        .collect()
}

fn v2_fixture() -> Vec<u8> {
    decode_hex(include_str!("fixtures/v2.hex"))
}

fn v3_fixture() -> Vec<u8> {
    decode_hex(include_str!("fixtures/v3.hex"))
}

fn v4_fixture() -> Vec<u8> {
    decode_hex(include_str!("fixtures/v4.hex"))
}

fn temporary_file(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "bifrost-interop-{label}-{}-{}.hnsw",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    ))
}

fn fixture_index(ids: [u64; 3]) -> HnswIndex {
    let mut index = HnswIndex::new(Config {
        dim: 2,
        max_level: 2,
        level_mult: 0.0,
        rng_seed: Some(1),
        ..Config::default()
    })
    .unwrap();
    index.insert(ids[0], &[1.0, 0.0]).unwrap();
    index.set_level_mult(1.0).unwrap();
    index.insert(ids[1], &[0.0, 1.0]).unwrap();
    index.insert(ids[2], &[-1.0, 0.0]).unwrap();
    index
}

fn fixture_vector(node: u32) -> [f32; 2] {
    match node {
        0 => [1.0, 0.0],
        1 => [0.0, 1.0],
        2 => [-1.0, 0.0],
        _ => panic!("fixture has three nodes"),
    }
}

fn check_fixture(version: u16, bytes: Vec<u8>, ids: [u64; 3]) {
    let path = temporary_file(&format!("load-v{version}"));
    fs::write(&path, &bytes).unwrap();
    let loaded = load_file(&path).unwrap();
    let live = fixture_index(ids);
    let header = loaded.header();
    assert_eq!(header.version, version);
    assert_eq!(header.node_count, live.len() as u32);
    assert_eq!(header.dim, live.config().dim);
    assert_eq!(header.m, live.config().m);
    assert_eq!(header.ef_construction, live.config().ef_construction);
    assert_eq!(header.ef_search, live.config().ef_search);
    assert_eq!(header.max_level, live.config().max_level);
    assert_eq!(header.level_mult, live.config().level_mult);
    assert_eq!(header.layer_count, live.layer_count());
    assert_eq!(header.entry_point, live.entry_point().unwrap());
    assert_eq!(header.entry_level, live.entry_level());
    assert_eq!(loaded.node(3), None);
    for node in 0..live.len() as u32 {
        assert_eq!(loaded.node(node), live.node(node));
        assert_eq!(
            loaded.search(&fixture_vector(node), 1).unwrap()[0].id,
            ids[node as usize]
        );
        assert_eq!(
            loaded.vector(node).unwrap().iter().collect::<Vec<_>>(),
            fixture_vector(node)
        );
        for level in 0..live.layer_count() {
            assert_eq!(
                loaded.edges(level, node).iter().collect::<Vec<_>>(),
                live.edges(level, node)
            );
        }
    }
    drop(loaded);
    assert_eq!(fs::read(&path).unwrap(), bytes);
    fs::remove_file(path).unwrap();
}

#[test]
fn loads_v3_fixture() {
    check_fixture(3, v3_fixture(), V3_IDS);
}

#[test]
fn loads_v4_fixture() {
    check_fixture(4, v4_fixture(), V4_IDS);
}

#[test]
fn loaded_fixture_search_matches_live_index() {
    let path = temporary_file("search-v3");
    fs::write(&path, v3_fixture()).unwrap();
    let loaded = load_file(&path).unwrap();
    let live = fixture_index(V3_IDS);
    let query = [0.9998_f32, 0.02];
    assert_eq!(
        loaded.search(&query, 3).unwrap(),
        live.search(&query, 3).unwrap()
    );
    for (vector, id) in [([1.0_f32, 0.0], 100), ([0.0, 1.0], 200), ([-1.0, 0.0], 300)] {
        assert_eq!(loaded.search(&vector, 1).unwrap()[0].id, id);
        assert_eq!(live.search(&vector, 1).unwrap()[0].id, id);
    }
    drop(loaded);
    fs::remove_file(path).unwrap();
}

#[test]
fn writer_matches_v3_fixture() {
    let path = temporary_file("write-v3");
    fixture_index(V3_IDS).save(&path).unwrap();
    assert_eq!(fs::read(&path).unwrap(), v3_fixture());
    fs::remove_file(path).unwrap();
}

#[test]
fn writer_matches_v4_fixture_and_keeps_four_byte_neighbors() {
    let path = temporary_file("write-v4");
    let index = fixture_index(V4_IDS);
    index.save(&path).unwrap();
    let wide = fs::read(&path).unwrap();
    fs::remove_file(path).unwrap();
    assert_eq!(wide, v4_fixture());
    let compact = v3_fixture();
    assert_eq!(size_of::<NodeMeta>(), 16);
    assert_eq!(size_of::<NodeIndex>(), 4);
    assert_eq!((compact.len(), wide.len()), (220, 232));
    // Three nodes, three layers, two u32 tables and six directed edges.
    let v3_edges = &compact[NODES_START + 3 * 12..];
    let v4_edges = &wide[NODES_START + 3 * 16..];
    assert_eq!(v3_edges, v4_edges);
    assert_eq!(v4_edges.len(), (3 * 3 * 2 + 6) * 4);
}

#[test]
fn v2_migrates_to_the_exact_v3_fixture() {
    let path = temporary_file("migrate-v2");
    fs::write(&path, v2_fixture()).unwrap();
    let loaded = load_file(&path).unwrap();
    assert_eq!(loaded.header().version, 3);
    assert_eq!(loaded.search(&[0., 1.], 1).unwrap()[0].id, 200);
    drop(loaded);
    assert_eq!(fs::read(&path).unwrap(), v3_fixture());
    fs::remove_file(path).unwrap();
}

// Make the checksum valid so malformed records reach structural validation.
fn rejected(mut bytes: Vec<u8>) -> Error {
    if bytes[4] != 2 {
        let crc = crc32fast::hash(&bytes[64..]);
        bytes[38..42].copy_from_slice(&crc.to_le_bytes());
    }
    let path = temporary_file("malformed");
    fs::write(&path, &bytes).unwrap();
    let error = load_file(&path).unwrap_err();
    assert_eq!(fs::read(&path).unwrap(), bytes);
    fs::remove_file(path).unwrap();
    error
}

#[test]
fn rejects_malformed_records_before_replacing_any_file() {
    for (bytes, stride) in [(v2_fixture(), 12), (v3_fixture(), 12), (v4_fixture(), 16)] {
        let mut duplicate = bytes.clone();
        let second = NODES_START + stride;
        duplicate.copy_within(second..second + stride - 8, second + stride);
        assert!(matches!(
            rejected(duplicate),
            Error::InvalidFile("duplicate external id")
        ));

        let mut overflow = bytes.clone();
        overflow[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            rejected(overflow),
            Error::InvalidFile("vector offset overflow")
        ));

        // Shorten the first list but keep the file length and all offsets.
        let mut gap = bytes.clone();
        let lengths = NODES_START + 3 * stride + 3 * 3 * 4;
        gap[lengths..lengths + 4].copy_from_slice(&1_u32.to_le_bytes());
        assert!(matches!(
            rejected(gap),
            Error::InvalidFile("overlapping or gapped edge spans")
        ));

        for len in [
            NODES_START + 3 * stride - 1,
            bytes.len() - 4,
            bytes.len() + 1,
            bytes.len() + 4,
        ] {
            let mut malformed = bytes.clone();
            malformed.resize(len, 0);
            assert!(matches!(rejected(malformed), Error::InvalidFile(_)));
        }
    }
    // The version lives outside the CRC. Relabeling a wide file must
    // never cause the reader to migrate it as a compact file.
    for version in [2_u16, 3] {
        let mut mislabeled = v4_fixture();
        mislabeled[4..6].copy_from_slice(&version.to_le_bytes());
        assert!(matches!(rejected(mislabeled), Error::InvalidFile(_)));
    }
    let mut future = v4_fixture();
    future[4..6].copy_from_slice(&99_u16.to_le_bytes());
    assert!(matches!(
        rejected(future),
        Error::UnsupportedVersion {
            expected: VERSION,
            actual: 99
        }
    ));
}

#[test]
fn crc_covers_the_high_id_bits() {
    let mut bytes = v4_fixture();
    bytes[NODES_START + 7] ^= 1;
    let path = temporary_file("wide-crc");
    fs::write(&path, &bytes).unwrap();
    assert!(matches!(load_file(&path), Err(Error::CrcMismatch { .. })));
    assert_eq!(fs::read(&path).unwrap(), bytes);
    fs::remove_file(path).unwrap();
}
