//! Casters a mesh shadow drawer may draw into a face from a proxy instead of
//! their geometry: a mesh's baked impostor. The impostor feature offers a
//! [`ShadowProxyDrawer`]; the shadow drawer decides, per face on the GPU,
//! which instances cast through it, and calls it inside its static layer. A
//! graph without an offer draws every caster's geometry.

use std::sync::{Arc, Mutex};

/// What the proxies are this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ShadowProxyState {
    /// The renderer's [`crate::ImpostorSwitch`] in pixels: a proxy casts only
    /// for instances no view could draw as geometry where the face is read.
    pub switch_pixels: f32,
    /// Moves when a proxy's content changes, so cached faces are redrawn.
    pub revision: u64,
    /// Vertices of one proxy instance.
    pub vertices: u32,
    /// The owner traces the casters `mesh_traced_caster` names against the
    /// sun itself: they are left out of that sun's faces
    /// ([`ShadowProxyDrawer::traced_sun`]).
    pub traced: bool,
}

/// Proxy slots whose atlases a trace reads (`MESH_TRACED_SLOTS`).
pub const TRACED_SLOTS: u32 = 128;
/// World radius past which a caster is never traced (`MESH_TRACED_MAX_RADIUS`).
pub const TRACED_MAX_RADIUS: f32 = 64.0;
/// Which casters a sun trace takes: the one rule the trace and the casters
/// that leave them out of the sun's faces share.
pub const TRACED_SHADOWS_SNIPPET: helio_core::shader::ShaderSnippet =
    helio_core::wgsl_snippet!("//!use mesh_traced_shadows", "shaders/traced_shadows.wgsl");

/// Which casters a shadow face may draw from a proxy: the one rule the shadow
/// drawer's cull and the debug view of the casters share.
pub const SHADOW_PROXY_RULE_SNIPPET: helio_core::shader::ShaderSnippet = helio_core::wgsl_snippet!(
    "//!use mesh_shadow_proxy_rule",
    "shaders/shadow_proxy_rule.wgsl"
);

/// What a face's proxies are drawn from.
pub struct ShadowProxyBuffers<'a> {
    /// The shadow views (`LightMatrix`), as the casters read them.
    pub shadow_matrices: &'a wgpu::Buffer,
    pub instances: &'a wgpu::Buffer,
    pub coordinate_spaces: &'a wgpu::Buffer,
    /// A uniform whose first word is the face, selected by a dynamic offset.
    pub face: &'a wgpu::Buffer,
    /// Instance indices; a draw's `first_instance` indexes it.
    pub visible: &'a wgpu::Buffer,
    /// One `DrawIndirectArgs` a slot a region.
    pub args: &'a wgpu::Buffer,
}

/// One face's proxy draws.
#[derive(Clone, Copy, Debug)]
pub struct ShadowProxyFace {
    /// Dynamic offset of the face in [`ShadowProxyBuffers::face`].
    pub face_offset: u32,
    /// Byte offset of the face's first slot in [`ShadowProxyBuffers::args`].
    pub args_offset: u64,
}

/// The owner of the proxies.
pub trait ShadowProxyDrawer: Send + Sync {
    /// Fills `texels` with, per proxy slot, the texels its proxy resolves
    /// across the instance's bounding sphere (0: no proxy in the slot).
    fn slots(&self, texels: &mut Vec<u32>) -> ShadowProxyState;

    /// The buffer starting with `MeshTracedSun`, while
    /// [`ShadowProxyState::traced`] holds.
    fn traced_sun(&self) -> Option<wgpu::Buffer> {
        None
    }

    /// Records the draws of `faces` into the open depth pass, each in its
    /// viewport (`faces` yields them after setting it). `slots` is the length
    /// [`Self::slots`] filled.
    fn draw(
        &self,
        device: &wgpu::Device,
        pass: &mut helio_core::RenderCmds<'_>,
        buffers: &ShadowProxyBuffers<'_>,
        faces: &[(ShadowProxyFace, [u32; 3])],
        slots: u32,
    );
}

/// The graph's offer of proxies: the offering feature sets it, the shadow
/// drawer reads it. Clones share it.
#[derive(Clone, Default)]
pub struct ShadowProxies(Arc<Mutex<Option<Arc<dyn ShadowProxyDrawer>>>>);

impl ShadowProxies {
    pub fn offer(&self, drawer: Arc<dyn ShadowProxyDrawer>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some(drawer);
    }

    pub fn drawer(&self) -> Option<Arc<dyn ShadowProxyDrawer>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}
