//! The asset browser's thumbnail of a plant: the whole tree as it is drawn close by, for a `.clade` and for a source
//! whose `.clade` is beside it. The thumbnail service calls it in its own task and keeps the picture
//! (`.pulsar/thumbnails`, under that folder's limit).

#![cfg_attr(test, expect(clippy::disallowed_methods))]

use std::path::Path;

use helio_clade_build::fidelity::Material;
use helio_clade_build::raster::{self, Look};

use crate::document::Document;
use crate::drawn::{self, Drawn};

/// A side, as the service keeps them.
const PIXELS: u32 = 128;

/// `None` for a plant that does not read, and for a source that is not cooked (its icon says as much).
pub fn render(path: &Path) -> Option<image::RgbaImage> {
    let doc = Document::open(path, None);
    let cooked = doc.cooked.as_ref()?;
    if cooked.plant.placements.is_empty() {
        return None;
    }
    let drawn = Drawn::of(&doc)?;
    let paint = drawn::materials(&doc);
    let materials: Vec<&Material> = paint.iter().collect();
    let plant = drawn.plant(crate::model::DISTANCES[0]);
    let view = raster::fit(
        &plant,
        drawn::side_yaw(0),
        drawn::PLANT_PITCH,
        PIXELS,
        PIXELS,
        0.94,
    )?;
    let still = raster::draw(
        &plant,
        &materials,
        &view,
        PIXELS,
        PIXELS,
        4,
        &Look::default(),
    );
    image::RgbaImage::from_raw(PIXELS, PIXELS, still.rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cooked_plant_has_a_thumbnail_and_its_source_the_same() {
        let d = crate::document::tests::dir("thumbnail");
        let source = crate::document::tests::sample();
        let bytes = source.encode().unwrap();
        std::fs::write(d.join("tree.plantsrc"), &bytes).unwrap();
        assert!(render(&d.join("tree.plantsrc")).is_none(), "not cooked");
        let cooked =
            helio_clade_build::cook::cook_asset(&source, helio_clade_format::fnv1a64(&bytes));
        std::fs::write(d.join("tree.clade"), cooked.encode().unwrap()).unwrap();

        let image = render(&d.join("tree.clade")).unwrap();
        assert_eq!(image.dimensions(), (PIXELS, PIXELS));
        let covered = image.pixels().filter(|p| p[3] > 0).count();
        assert!(
            covered > 50 && image.get_pixel(0, 0)[3] == 0,
            "{covered} pixels"
        );
        assert_eq!(render(&d.join("tree.plantsrc")).as_ref(), Some(&image));

        std::fs::write(d.join("broken.clade"), b"no plant").unwrap();
        assert!(render(&d.join("broken.clade")).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
}
