//! Refuses a corrupt FBX before the loader reads it.
//!
//! The loader reserves room for as many properties as a binary record states,
//! and reads records and blocks within one another without a limit. A damaged
//! file then ends the whole process (an allocation that cannot be made, or a
//! stack overflow) or reads the same records for ever, which no caller can
//! catch.

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::Path;

use crate::{AssetError, Result};

const MAGIC: &[u8; 23] = b"Kaydara FBX Binary  \x00\x1a\x00";
/// Real documents nest a handful of records.
const MAX_DEPTH: usize = 64;

/// [`check`] for the source at `path`, when its extension says it is an FBX.
#[expect(
    clippy::disallowed_methods,
    reason = "an import source on this machine's disk, which the loader itself opens by path"
)]
pub(crate) fn check_file(path: &Path, extension: &str) -> Result<()> {
    if !extension.eq_ignore_ascii_case("fbx") {
        return Ok(());
    }
    check(&std::fs::read(path)?)
}

/// Fails on an FBX, binary or text, that the loader cannot be trusted with.
pub(crate) fn check(bytes: &[u8]) -> Result<()> {
    let sound = match bytes.strip_prefix(MAGIC) {
        Some(_) => binary_is_sound(bytes).is_some(),
        None => text_depth_is_sound(bytes),
    };
    if sound {
        Ok(())
    } else {
        Err(AssetError::InvalidData("the FBX file is damaged".into()))
    }
}

/// Walks the records as the loader does. `None` for a record that states more
/// than the file holds, leads backwards or nests too deeply.
fn binary_is_sound(bytes: &[u8]) -> Option<()> {
    let version = u32::from_le_bytes(bytes.get(23..27)?.try_into().ok()?);
    let mut at = 27;
    while record(bytes, &mut at, version >= 7500, 0)? {}
    Some(())
}

/// The record at `at`, which moves past it. `Some(false)` for the null record
/// that ends a list.
fn record(bytes: &[u8], at: &mut usize, wide: bool, depth: usize) -> Option<bool> {
    if depth > MAX_DEPTH {
        return None;
    }
    let start = *at;
    let end = number(bytes, at, wide)?;
    let properties = number(bytes, at, wide)?;
    let _length = number(bytes, at, wide)?;
    let name = usize::from(*take(bytes, at, 1)?.first()?);
    if end == 0 && properties == 0 && name == 0 {
        return Some(false);
    }
    take(bytes, at, name)?;
    if end <= start || end > bytes.len() || properties > end.saturating_sub(*at) {
        return None;
    }
    for _ in 0..properties {
        property(bytes, at)?;
    }
    let null_record = if wide { 25 } else { 13 };
    while *at < end.saturating_sub(null_record) {
        if !record(bytes, at, wide, depth + 1)? {
            break;
        }
    }
    *at = end;
    Some(true)
}

/// Moves `at` past one property.
fn property(bytes: &[u8], at: &mut usize) -> Option<()> {
    let size = match take(bytes, at, 1)?.first()? {
        b'C' => 1,
        b'Y' => 2,
        b'I' | b'F' => 4,
        b'D' | b'L' => 8,
        b'S' | b'R' => number(bytes, at, false)?,
        b'b' | b'i' | b'l' | b'f' | b'd' => {
            take(bytes, at, 8)?;
            number(bytes, at, false)?
        }
        _ => return None,
    };
    take(bytes, at, size).map(|_| ())
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, length: usize) -> Option<&'a [u8]> {
    let taken = bytes.get(*at..at.checked_add(length)?)?;
    *at += length;
    Some(taken)
}

/// A little-endian count or offset of four bytes, or eight when `wide`.
fn number(bytes: &[u8], at: &mut usize, wide: bool) -> Option<usize> {
    let mut value = [0u8; 8];
    let width = if wide { 8 } else { 4 };
    value[..width].copy_from_slice(take(bytes, at, width)?);
    usize::try_from(u64::from_le_bytes(value)).ok()
}

/// Whether a text document's braces, outside strings and comments, stay within
/// [`MAX_DEPTH`].
fn text_depth_is_sound(bytes: &[u8]) -> bool {
    let (mut depth, mut quoted, mut comment) = (0usize, false, false);
    let mut escaped = false;
    for &byte in bytes {
        if comment {
            comment = byte != b'\n';
        } else if quoted {
            quoted = escaped || byte != b'"';
            escaped = !escaped && byte == b'\\';
        } else {
            match byte {
                b'"' => quoted = true,
                b';' => comment = true,
                b'{' => depth += 1,
                b'}' => depth = depth.saturating_sub(1),
                _ => {}
            }
            if depth > MAX_DEPTH {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A binary file of one record holding `properties` and `children`.
    fn file(properties: u32, end: Option<u32>) -> Vec<u8> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(7400u32.to_le_bytes());
        // Header (13), the name "N" and one int property (5).
        let own_end = 27 + 13 + 1 + 5;
        for value in [end.unwrap_or(own_end), properties, 5] {
            bytes.extend(value.to_le_bytes());
        }
        bytes.extend([1, b'N', b'I', 7, 0, 0, 0]);
        bytes.extend([0; 13]);
        bytes
    }

    #[test]
    fn records_that_overstate_or_lead_backwards_are_refused() {
        assert!(check(&file(1, None)).is_ok());
        for bad in [
            file(u32::MAX, None),
            file(2, None),
            file(1, Some(27)),
            file(1, Some(u32::MAX)),
        ] {
            assert!(check(&bad).is_err());
        }
    }

    #[test]
    fn a_text_file_nested_without_end_is_refused() {
        let deep = format!("; FBX 7.4.0\n{}", "A: {\n".repeat(100_000));
        assert!(check(deep.as_bytes()).is_err());
        let quoted = format!(
            "; FBX 7.4.0\nA: \"{}\" ; {}",
            "{".repeat(100),
            "{".repeat(100)
        );
        assert!(check(quoted.as_bytes()).is_ok());
    }

    /// Files a modelling program wrote pass.
    #[test]
    fn real_binary_files_pass() {
        let primitives =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../assets/meshes/primitives");
        let mut checked = 0;
        for name in [
            "SM_Cube",
            "SM_Cylinder",
            "SM_Plane",
            "SM_Sphere",
            "SM_Torus",
        ] {
            let path = primitives.join(format!("{name}.fbx"));
            // Only in an engine checkout.
            if path.is_file() {
                check_file(&path, "FBX").unwrap_or_else(|e| panic!("{name}: {e}"));
                checked += 1;
            }
        }
        assert!(checked == 0 || checked == 5);
    }
}
