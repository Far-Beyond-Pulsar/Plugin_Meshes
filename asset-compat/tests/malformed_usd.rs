//! Damaged USD files (`.usda`, `.usdc`, and `.usdz` around a layer): loading one gives an
//! error or a scene that holds together, and never a crash.

use helio_asset_compat::{Result, load_scene_bytes};

const LAYER: &str = r#"#usda 1.0
(
    defaultPrim = "Root"
    metersPerUnit = 0.01
    upAxis = "Z"
)
def Xform "Root" {
    double3 xformOp:translate = (1, 2, 3)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def Mesh "Shape" {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        normal3f[] normals = [(0, 0, 1), (0, 0, 1), (0, 0, 1)] (interpolation = "vertex")
        texCoord2f[] primvars:st = [(0, 0), (1, 0), (0, 1)] (interpolation = "faceVarying")
        rel material:binding = </Root/Look>
    }
    def Material "Look" {
        token outputs:surface.connect = </Root/Look/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
            token outputs:surface
        }
    }
    def "Twin" (references = </Root/Shape>) {}
}
"#;

/// Loads `bytes` and, if that succeeds, checks that every index names a vertex.
fn load(bytes: &[u8], format: &str) -> Result<()> {
    let scene = load_scene_bytes(bytes, format, None)?;
    for mesh in &scene.meshes {
        let count = mesh.vertices.len();
        assert!(
            mesh.indices.iter().all(|&index| (index as usize) < count),
            "an index past the {count} vertices"
        );
    }
    Ok(())
}

/// Numbers that look random and are the same on every run.
struct Dice(u64);

impl Dice {
    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % limit.max(1) as u64) as usize
    }
}

/// `bytes` with a few pieces overwritten, removed, repeated or cut off.
fn damage(bytes: &[u8], dice: &mut Dice) -> Vec<u8> {
    const PIECES: [&[u8]; 12] = [
        b"(",
        b")",
        b"[",
        b"]",
        b"{",
        b"}",
        b"\"",
        b"@",
        b"</Root>",
        b"-1",
        b"4294967295",
        b"\0",
    ];
    let mut out = bytes.to_vec();
    for _ in 0..1 + dice.below(4) {
        if out.is_empty() {
            break;
        }
        let at = dice.below(out.len());
        let length = 1 + dice.below(40).min(out.len() - at - 1);
        match dice.below(5) {
            0 => out[at] = dice.below(256) as u8,
            1 => drop(out.drain(at..at + length)),
            2 => {
                let piece = out[at..at + length].to_vec();
                let to = dice.below(out.len());
                out.splice(to..to, piece);
            }
            3 => {
                let piece = PIECES[dice.below(PIECES.len())];
                out.splice(at..at + 1, piece.iter().copied());
            }
            _ => out.truncate(at),
        }
    }
    out
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg())
        })
    })
}

/// A zip that stores `layer` as it is, which is what a `.usdz` is.
fn usdz(layer: &[u8]) -> Vec<u8> {
    const NAME: &[u8] = b"a.usda";
    let size = layer.len() as u32;
    // Version needed, flags, method, time, date, CRC, sizes, name and extra length.
    let mut fields = Vec::new();
    for half in [20u16, 0, 0, 0, 0x21] {
        fields.extend(half.to_le_bytes());
    }
    for word in [crc32(layer), size, size] {
        fields.extend(word.to_le_bytes());
    }
    for half in [NAME.len() as u16, 0] {
        fields.extend(half.to_le_bytes());
    }

    let mut out = b"PK\x03\x04".to_vec();
    out.extend(&fields);
    out.extend(NAME);
    out.extend(layer);
    let directory = out.len() as u32;
    out.extend(b"PK\x01\x02");
    out.extend(20u16.to_le_bytes());
    out.extend(&fields);
    // Comment length, disk, attributes and where the entry starts.
    out.extend([0u8; 14]);
    out.extend(NAME);
    let length = out.len() as u32 - directory;
    out.extend(b"PK\x05\x06\0\0\0\0\x01\0\x01\0");
    out.extend(length.to_le_bytes());
    out.extend(directory.to_le_bytes());
    out.extend([0u8; 2]);
    out
}

#[test]
fn the_undamaged_files_load() {
    load(LAYER.as_bytes(), "usd").expect("the layer loads");
    load(&usdz(LAYER.as_bytes()), "usd").expect("the archive loads");
}

#[test]
fn a_damaged_layer_never_crashes() {
    let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
    let mut refused = 0;
    for _ in 0..20_000 {
        let bytes = damage(LAYER.as_bytes(), &mut dice);
        refused += usize::from(load(&bytes, "usd").is_err());
    }
    assert!(refused > 0);
}

#[test]
fn a_damaged_archive_never_crashes() {
    let sound = usdz(LAYER.as_bytes());
    let mut dice = Dice(0x2545_F491_4F6C_DD1D);
    let mut refused = 0;
    for _ in 0..20_000 {
        let bytes = damage(&sound, &mut dice);
        refused += usize::from(load(&bytes, "usd").is_err());
    }
    assert!(refused > 0);
}

#[test]
fn a_damaged_binary_layer_never_crashes() {
    // A `.usdc` that Blender 5.3 wrote: two meshes and two materials.
    let sound = include_bytes!("fixtures/blender_scene.usdc");
    load(sound, "usd").expect("the fixture loads");
    let mut dice = Dice(0x6A09_E667_F3BC_C908);
    let mut refused = 0;
    // Fewer than for text: a damaged table can cost the reader seconds.
    for _ in 0..2_000 {
        let bytes = damage(sound, &mut dice);
        refused += usize::from(load(&bytes, "usd").is_err());
    }
    assert!(refused > 0);
}
