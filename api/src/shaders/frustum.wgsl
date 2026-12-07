// Sphere-against-frustum tests for clip matrices with depth [0, 1]
// (helio-mesh-api `FRUSTUM_SNIPPET`, `//!use mesh_frustum`): what dirties a
// shadow face and what culls its casters.

/// Extract 6 view-frustum half-space planes from a VP matrix (column-major WGSL mat4x4f).
///
/// Each plane is vec4f(nx, ny, nz, d) where the signed distance of a point P from the
/// plane is:  dot(normal, P) + d.  A positive value means "inside" the frustum.
/// The direction convention is: planes[i].xyz points INWARD into the frustum.
fn extract_frustum_planes(m: mat4x4f) -> array<vec4f, 6> {
    // WGSL mat4x4f: m[col][row], i.e. m[c].r accesses column c, row r.
    // We need the rows of the matrix for Gribb-Hartmann:
    let r0 = vec4f(m[0][0], m[1][0], m[2][0], m[3][0]);
    let r1 = vec4f(m[0][1], m[1][1], m[2][1], m[3][1]);
    let r2 = vec4f(m[0][2], m[1][2], m[2][2], m[3][2]);
    let r3 = vec4f(m[0][3], m[1][3], m[2][3], m[3][3]);

    var planes: array<vec4f, 6>;
    planes[0] = r3 + r0;   // Left   plane
    planes[1] = r3 - r0;   // Right  plane
    planes[2] = r3 + r1;   // Bottom plane
    planes[3] = r3 - r1;   // Top    plane
    planes[4] = r2;         // Near   plane  (depth [0,1] convention)
    planes[5] = r3 - r2;   // Far    plane
    return planes;
}

/// Returns true if the sphere (center, radius) intersects or is inside all 6 planes.
fn sphere_vs_frustum(center: vec3f, radius: f32, planes: array<vec4f, 6>) -> bool {
    for (var i = 0u; i < 6u; i++) {
        let p = planes[i];
        // Signed distance from center to plane (positive = inside half-space).
        let dist = dot(p.xyz, center) + p.w;
        if dist < -radius*length(p.xyz) {
            return false;  // entirely outside this plane → not in frustum
        }
    }
    return true;
}

