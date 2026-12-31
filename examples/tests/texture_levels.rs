//! Which mip level of a texture a surface shows: the one whose texels are as
//! large as a pixel's footprint on it, at every slant, and in each frame of a
//! moving camera the one of that frame. The levels of the texture here are
//! greys that say which they are.

mod drawn;

use drawn::{Drawn, SIZE};
use glam::{Vec2, Vec3};
use helio::Camera;
use helio_mats::MaterialRow;
use meshes_examples::v3_demo_common::box_mesh;

/// Texels a side of the texture's first level, over a wall 8 m a side.
const TEXELS: u32 = 1024;
const LEVELS: u32 = 11;
const HALF: f32 = 4.0;
/// Grey a level, of 255.
const GREY: u32 = 20;
const HEIGHT: f32 = 0.8;

/// A camera `away` from the wall's middle, `slant` radians off its normal.
#[derive(Clone, Copy)]
struct View {
    away: f32,
    slant: f32,
}

impl View {
    fn eye(self) -> Vec3 {
        Vec3::new(0.0, -self.slant.sin(), self.slant.cos()) * self.away
    }

    fn camera(self) -> Camera {
        Camera::perspective_look_at(self.eye(), Vec3::ZERO, Vec3::Y, HEIGHT, 1.0, 0.05, 100.0)
    }

    /// Where the view through `pixel` (in pixels, from the top left) meets the
    /// wall, in texels of the first level.
    fn texel(self, pixel: Vec2) -> Vec2 {
        let forward = -self.eye().normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);
        let at = (pixel / SIZE as f32 * 2.0 - 1.0) * (HEIGHT / 2.0).tan();
        let way = forward + right * at.x - up * at.y;
        let hit = self.eye() - way * (self.eye().z / way.z);
        Vec2::new(hit.x, hit.y) / (2.0 * HALF) * TEXELS as f32
    }

    /// The long side of a pixel's footprint, in texels.
    fn footprint(self, pixel: Vec2) -> f32 {
        let step = |by: Vec2| self.texel(pixel + by / 2.0) - self.texel(pixel - by / 2.0);
        let (x, y) = (step(Vec2::X), step(Vec2::Y));
        // The view turns about x alone, so in the middle column the two are
        // the footprint's axes.
        x.length().max(y.length())
    }
}

struct Wall(Drawn);

impl Wall {
    fn new(view: View) -> Option<Self> {
        let mut drawn = Drawn::new(view.camera())?;
        // Between levels it blends, and it reads one place a pixel.
        let sampler = wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        };
        drawn
            .renderer
            .set_feature(helio_mats::MaterialSampler(sampler));
        let levels: Vec<Vec<u8>> = (0..LEVELS)
            .map(|level| {
                let grey = (level * GREY + GREY) as u8;
                let texels = (TEXELS >> level).pow(2) as usize;
                [grey, grey, grey, 255].repeat(texels)
            })
            .collect();
        let levels: Vec<&[u8]> = levels.iter().map(Vec::as_slice).collect();
        let mut row = MaterialRow::new([1.0; 4], 1.0, 0.0, [0.0; 3], 0.0);
        row.tex_base_color = drawn.texture_of(TEXELS, &levels);
        let wall = box_mesh([0.0, 0.0, -0.1], [HALF, HALF, 0.1]);
        drawn.object(wall, HALF * 1.5, row);
        drawn.settle(4);
        Some(Self(drawn))
    }

    /// The level each pixel of the middle column shows, one frame after the
    /// camera is at `view`.
    fn levels(&mut self, view: View) -> Vec<f32> {
        self.0.camera = view.camera();
        self.0.settle(1);
        let surfaces = self.0.surfaces();
        (0..SIZE)
            .map(|y| surfaces[(y * SIZE + SIZE / 2) as usize].albedo.x * 255.0 / GREY as f32 - 1.0)
            .collect()
    }
}

#[test]
fn a_level_is_as_coarse_as_the_footprint_at_every_slant() {
    let Some(mut wall) = Wall::new(View {
        away: 2.0,
        slant: 0.0,
    }) else {
        return;
    };
    for (away, slant) in [(1.0, 0.0), (3.0, 0.0), (6.0, 0.0), (3.0, 0.9), (3.0, 1.3)] {
        let view = View { away, slant };
        let levels = wall.levels(view);
        for y in [8, 20, 32, 44, 56] {
            let pixel = Vec2::new(SIZE as f32 / 2.0 + 0.5, y as f32 + 0.5);
            // Past the wall's far edge.
            if view.texel(pixel).abs().max_element() > TEXELS as f32 * 0.45 {
                continue;
            }
            let want = view.footprint(pixel).log2().max(0.0);
            let seen = levels[y];
            eprintln!("{away} m, slant {slant}, row {y}: level {seen:.2}, footprint {want:.2}");
            assert!(
                (seen - want).abs() < 0.15,
                "{away} m, slant {slant}, row {y}: level {seen}, not {want}"
            );
        }
    }
}

#[test]
fn a_moving_camera_shows_each_frame_its_own_levels() {
    let start = View {
        away: 1.5,
        slant: 0.0,
    };
    let Some(mut moving) = Wall::new(start) else {
        return;
    };
    let mut still = Wall::new(start).expect("the adapter is there");
    for k in 1..=8 {
        let t = k as f32 / 8.0;
        // Fast: several times the distance and most of a right angle in all.
        let view = View {
            away: 1.5 + 4.0 * t,
            slant: 1.2 * t,
        };
        let passing = moving.levels(view);
        still.levels(view);
        still.0.settle(6);
        let rested = still.levels(view);
        let off = passing
            .iter()
            .zip(&rested)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        eprintln!("step {k}: off by {off:.3} levels, level {:.2}", rested[32]);
        assert!(
            off < 0.1,
            "step {k}: {off} levels off: {passing:?} {rested:?}"
        );
    }
}
