//! What the passes read of the mesh instance sets ([`crate::instance_sets`]):
//! the GPU rows, the buffers they are published in and their WGSL.

use crate::instance_sets::{MeshInstanceCell, MeshInstanceRecord};

/// The set draws its clusters: its mesh's are resident.
pub const MESH_SET_VIRTUAL_GEOMETRY: u32 = 1;
/// The set draws. Without it every pass skips its cells.
pub const MESH_SET_ENABLED: u32 = 2;
pub const MESH_SET_CASTS_SHADOW: u32 = 4;
/// The set's object moved since last frame.
pub const MESH_SET_MOVING: u32 = 8;
/// The set draws the sides that face away from the camera, not the ones that face it.
pub const MESH_SET_REVERSED_FACES: u32 = 16;
/// The set takes no decals ([`crate::INSTANCE_FLAG_NO_DECALS`] on each of its rows).
pub const MESH_SET_NO_DECALS: u32 = 32;

/// The most sections of a mesh an instance draws.
pub const MESH_SET_MAX_SECTIONS: u32 = 256;

/// A cell on the GPU. 48 bytes; all zero for none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSetCell {
    /// The box of its records' positions, in the set's space.
    pub min: [f32; 3],
    /// Its first record in [`MESH_SET_RECORDS`].
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
    /// How far a point one metre from the mesh's origin lands from a record's
    /// position along x, y and z, at most.
    pub reach: [f32; 3],
    /// Its row in [`MESH_SETS`].
    pub set: u32,
}

impl MeshSetCell {
    /// The row of `cell`, whose records are `records`, with the set's first
    /// record at `base`.
    pub fn new(
        cell: &MeshInstanceCell,
        records: &[MeshInstanceRecord],
        base: u32,
        set: u32,
    ) -> Self {
        let reach = records.iter().fold([0f32; 3], |most, record| {
            let m = record.columns();
            std::array::from_fn(|r| {
                let row = m[0][r] * m[0][r] + m[1][r] * m[1][r] + m[2][r] * m[2][r];
                // Rounded up, so the bound holds.
                most[r].max(row.sqrt() * 1.000_01)
            })
        });
        Self {
            min: cell.min,
            first: base + cell.first,
            max: cell.max,
            count: cell.count,
            reach,
            set,
        }
    }
}

/// Where a set's object is in the world: its matrix, with a position that keeps its
/// `f64` precision far from the origin. 64 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSetPlace {
    /// The matrix by rows; the position is the nearest `f32`.
    pub rows: [[f32; 4]; 3],
    /// What that drops of the position; w unused.
    pub low: [f32; 4],
}

impl MeshSetPlace {
    pub fn new(object: glam::DMat4) -> Self {
        let rows = object.transpose().as_mat4().to_cols_array_2d();
        let at = object.w_axis.truncate();
        let low = (at - at.as_vec3().as_dvec3()).as_vec3();
        Self {
            rows: [rows[0], rows[1], rows[2]],
            low: low.extend(0.0).to_array(),
        }
    }

    pub fn matrix(&self) -> glam::DMat4 {
        let [x, y, z] = self.rows;
        let mut object = glam::Mat4::from_cols_array_2d(&[x, y, z, [0.0, 0.0, 0.0, 1.0]])
            .transpose()
            .as_dmat4();
        object.w_axis += glam::Vec4::from(self.low).as_dvec4();
        object
    }
}

/// A set: where it stands, what it draws. 192 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSetRow {
    pub object: MeshSetPlace,
    /// Last frame's.
    pub prev_object: MeshSetPlace,
    /// The mesh's box, in its own space.
    pub mesh_min: [f32; 3],
    pub flags: u32,
    pub mesh_max: [f32; 3],
    /// The mesh's virtual-geometry slot, with [`MESH_SET_VIRTUAL_GEOMETRY`].
    pub asset_slot: u32,
    /// Its sections in [`crate::OWNED_GEOMETRY_SECTIONS`].
    pub section_first: u32,
    pub section_count: u32,
    /// Where its instances start to dissolve, in metres, and where they end (0:
    /// nowhere).
    pub fade_start: f32,
    pub draw_distance: f32,
    /// Its first row in [`MESH_SET_DRAWS`], one a section.
    pub draw_first: u32,
    /// Triangles of all its sections as the classic pools hold them.
    pub triangles: u32,
    /// Its group: the sets of one mesh and materials, whose instances share draws. The
    /// lists of an instance's draw are counted a group.
    pub group: u32,
    /// Shadow texels across up to which an instance may be drawn as its group's box
    /// ([`MESH_SET_PROXIES`]) where a face would pass its budget; 0: it has none.
    pub proxy_texels: f32,
}

/// One section of one group of sets, as a classic draw. 16 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSetDraw {
    /// Its place in the draw list, which is ordered by material.
    pub draw: u32,
    pub first_index: u32,
    /// 0: the section is not drawn by the opaque drawers.
    pub index_count: u32,
    pub base_vertex: i32,
}

/// The coarse shape of one group's mesh, a box of 12 triangles in the mesh's own space,
/// by [`MeshSetRow::group`]. 128 bytes; all zero for none.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshSetProxy {
    /// Bit 0, 1 and 2 of the place say which side of x, y and z; w unused.
    pub corners: [[f32; 4]; 8],
}

/// The triangles of a [`MeshSetProxy`], as indices of its corners.
pub const MESH_SET_PROXY_INDICES: [u32; 36] = [
    0, 4, 6, 0, 6, 2, 1, 3, 7, 1, 7, 5, 0, 1, 5, 0, 5, 4, 2, 6, 7, 2, 7, 3, 0, 2, 3, 0, 3, 1, 4, 5,
    7, 4, 7, 6,
];

const _: () = {
    assert!(std::mem::size_of::<MeshSetProxy>() == 128);
    assert!(std::mem::size_of::<MeshSetCell>() == 48);
    assert!(std::mem::size_of::<MeshSetRow>() == 192);
    assert!(std::mem::size_of::<MeshSetDraw>() == 16);
};

pub const MESH_SET_RECORDS: helio_core::BufferContract<MeshInstanceRecord> =
    helio_core::BufferContract::new("mesh_set_records");
pub const MESH_SET_CELLS: helio_core::BufferContract<MeshSetCell> =
    helio_core::BufferContract::new("mesh_set_cells");
pub const MESH_SETS: helio_core::BufferContract<MeshSetRow> =
    helio_core::BufferContract::new("mesh_sets");
pub const MESH_SET_DRAWS: helio_core::BufferContract<MeshSetDraw> =
    helio_core::BufferContract::new("mesh_set_draws");
pub const MESH_SET_PROXIES: helio_core::BufferContract<MeshSetProxy> =
    helio_core::BufferContract::new("mesh_set_proxies");

/// The rows above in WGSL (`//!use mesh_instance_sets`) and the box of an
/// instance. Goes after [`crate::MESH_INSTANCE_RECORD_SNIPPET`].
pub const MESH_INSTANCE_SETS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_instance_sets", "shaders/instance_sets.wgsl");

/// What the passes need of the published sets on the CPU: how much there is to
/// go over and how the classic draws are grouped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshSetTable {
    /// Cell rows in use (the rest of the buffer is not read).
    pub cells: u32,
    /// Set rows in use.
    pub sets: u32,
    /// The sets by mesh and materials: draws are issued a group, not a set.
    pub groups: u32,
    /// Records of the enabled sets.
    pub records: u32,
    /// Classic draws, one a section of a group. The mirrored instances of draw
    /// `i` are draw `draws + i`.
    pub draws: u32,
    /// The draws by material, each segment's `first` and `capacity` in draws,
    /// then the same for the mirrored ones.
    pub segments: std::sync::Arc<[crate::DrawSegment]>,
    /// Some set may draw the classic way.
    pub classic: bool,
    /// Some set may draw its clusters.
    pub virtual_geometry: bool,
    /// Some set casts shadows.
    pub casts: bool,
    /// The least draw distance of a set that casts, in metres (0: none has one). What casts then
    /// depends on where the eye is, and a kept shadow has to follow it.
    pub cast_distance: f32,
    /// Some set dissolves over a distance.
    pub fades: bool,
    /// Records are still being read: more is to come without a change of the scene.
    pub loading: bool,
    /// Moves when what a cached shadow face holds may have changed.
    pub shadow_revision: u64,
}

/// What the passes report back, for the Problems panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshSetReport {
    /// Instances drawn by the last frame read back.
    pub drawn: u32,
    /// The virtual-geometry clusters and triangles they were drawn as.
    pub clusters: u32,
    pub triangles: u32,
    /// How many of those clusters the compute raster drew.
    pub compute_clusters: u32,
    /// Instances that found every row taken and were not drawn, with the rows
    /// at the most they may grow to.
    pub lost: u32,
    /// Triangles drawn without virtual geometry, in units of 64.
    pub classic_triangles: u32,
    /// Classic instances past the triangle budget.
    pub over_budget: u32,
    /// Shadow casters past theirs though only the widest were left.
    pub shadow_lost: u32,
    /// Shadow-map texels under which the face that leaves most casters out draws only some, as
    /// wide as that, to hold that budget; 0: every face holds without.
    pub shadow_texels: u32,
    /// How many that face leaves out.
    pub shadow_left_out: u32,
    /// The most triangles one face draws, in units of 64.
    pub shadow_triangles: u32,
    /// The most casters one face draws as boxes to hold its budget.
    pub shadow_coarse: u32,
}

/// What the sets may cost: the project's settings, as the passes read them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshSetLimits {
    /// The most triangles in one shadow face, in units of 64.
    pub shadow_triangles: u32,
    /// Whether casters past that share shadows instead of losing them.
    pub share_shadows: bool,
    /// Whether a face past its budget first draws small casters as boxes
    /// ([`MESH_SET_PROXIES`]).
    pub coarse_shadows: bool,
    /// The most instances (sections of them) drawn in a frame.
    pub instances: u32,
    /// The most triangles drawn in a frame without virtual geometry, in units of 64.
    pub classic_triangles: u32,
}

impl Default for MeshSetLimits {
    fn default() -> Self {
        Self {
            shadow_triangles: 24_000_000 / 64,
            share_shadows: true,
            coarse_shadows: true,
            instances: 1 << 20,
            classic_triangles: 64_000_000 / 64,
        }
    }
}

#[derive(Default)]
struct Link {
    table: std::sync::Mutex<std::sync::Arc<MeshSetTable>>,
    report: std::sync::Mutex<MeshSetReport>,
    built_fading: std::sync::atomic::AtomicBool,
    casters: std::sync::atomic::AtomicU64,
    limits: std::sync::Mutex<MeshSetLimits>,
}

/// Between the host that publishes the sets and the passes that draw them: a
/// renderer's configuration carries one. Clones share it.
#[derive(Clone, Default)]
pub struct MeshSetLink(std::sync::Arc<Link>);

impl MeshSetLink {
    pub fn set_table(&self, table: MeshSetTable) {
        *self.0.table.lock().unwrap_or_else(|p| p.into_inner()) = std::sync::Arc::new(table);
    }

    pub fn table(&self) -> std::sync::Arc<MeshSetTable> {
        self.0
            .table
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn set_limits(&self, limits: MeshSetLimits) {
        *self.0.limits.lock().unwrap_or_else(|p| p.into_inner()) = limits;
    }

    pub fn limits(&self) -> MeshSetLimits {
        *self.0.limits.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// A graph is being built: whether its drawers have to be able to dissolve
    /// (which costs every pixel of the sets its early depth test, so they only
    /// can where some set fades).
    pub fn build_fading(&self) -> bool {
        let fades = self.table().fades;
        self.0
            .built_fading
            .store(fades, std::sync::atomic::Ordering::Release);
        fades
    }

    /// Whether a set fades that the graph was not built for: build it again.
    pub fn needs_rebuild(&self) -> bool {
        self.table().fades
            && !self
                .0
                .built_fading
                .load(std::sync::atomic::Ordering::Acquire)
    }

    /// What kept shadows hold of the sets' casters is to be drawn anew: the sets' shadow drawer
    /// says so, for whatever reason it draws its own again.
    pub fn redraw_casters(&self) {
        self.0
            .casters
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// Moves with every [`Self::redraw_casters`]: whoever keeps the sets' casters in maps of its
    /// own ([`crate::MESH_SUN_PAGE_VIEWS`]) draws them again when it does.
    pub fn casters_revision(&self) -> u64 {
        self.0.casters.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn edit_report(&self, edit: impl FnOnce(&mut MeshSetReport)) {
        edit(&mut self.0.report.lock().unwrap_or_else(|p| p.into_inner()));
    }

    pub fn report(&self) -> MeshSetReport {
        *self.0.report.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// The sets' virtual-geometry run as their feature offers it to the one that
/// builds runs: the gate, and the pass that lists what the first half of the
/// run left in doubt, which goes between the run's halves.
#[derive(Clone, Default)]
pub struct MeshSetRun {
    pub gate: helio_vg_format::VgRunGate,
    late: std::sync::Arc<std::sync::Mutex<Option<Box<dyn helio_core::RenderPass>>>>,
    tests_depth:
        std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<std::sync::atomic::AtomicBool>>>>,
}

impl MeshSetRun {
    pub fn offer_late(&self, pass: Box<dyn helio_core::RenderPass>) {
        *self.late.lock().unwrap_or_else(|p| p.into_inner()) = Some(pass);
    }

    pub fn take_late(&self) -> Option<Box<dyn helio_core::RenderPass>> {
        self.late.lock().unwrap_or_else(|p| p.into_inner()).take()
    }

    /// The run is in the graph; `tests_depth` answers whether its cull looks
    /// again at what depth hid.
    pub fn set_built(&self, tests_depth: std::sync::Arc<std::sync::atomic::AtomicBool>) {
        *self.tests_depth.lock().unwrap_or_else(|p| p.into_inner()) = Some(tests_depth);
    }

    /// `None`: no run was built, the sets draw classic. Otherwise whether the
    /// run's second half tests depth again.
    pub fn tests_depth(&self) -> Option<bool> {
        let held = self.tests_depth.lock().unwrap_or_else(|p| p.into_inner());
        held.as_ref()
            .map(|tests| tests.load(std::sync::atomic::Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_reaches_as_far_as_its_records_do() {
        let turned = [[0.0, 3.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.0, 2.0]];
        let record = MeshInstanceRecord::new([1.0, 2.0, 3.0], turned, 0).unwrap();
        let cell = MeshInstanceCell {
            min: record.position,
            first: 5,
            max: record.position,
            count: 1,
        };
        let row = MeshSetCell::new(&cell, &[record], 100, 7);
        assert_eq!((row.first, row.count, row.set), (105, 1, 7));
        let corner = [1.0f32, -2.0, 0.5];
        let length = corner.iter().map(|v| v * v).sum::<f32>().sqrt();
        let placed = record.place(corner);
        for k in 0..3 {
            assert!((placed[k] - record.position[k]).abs() <= row.reach[k] * length);
        }
        assert!(
            row.reach[1] < 3.01 && row.reach[0] < 0.51,
            "along each axis on its own"
        );
    }
}
