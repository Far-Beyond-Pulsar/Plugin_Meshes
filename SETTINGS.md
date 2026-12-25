# New mesh settings and tools

Everything here is new and **not yet verified by a run**: nothing has been measured or looked at in the editor.

## Settings

All are project settings, listed as advanced.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `virtual_geometry.level_fade_band` | 0 | 0 to 1 | Cross-fade between two levels: while a group's error is within this share above the threshold, both levels draw complementary pixels (one dither value per pixel and instance), so a change of level does not pop. Replaces the hysteresis while on; costs both levels' triangles for the parts in the band. Declared in `component/src/vg_settings.rs` |
| `virtual_geometry.level_hysteresis` | 0.25 | 0 to 1 | How much closer to the threshold part of a mesh must get before it changes back to the coarser level, so a camera wavering about one distance does not make it flip. Higher keeps fine detail a little longer and draws somewhat more. 0: the level depends only on the view. One cut serves meshes and Clades. Declared in `component/src/vg_settings.rs` |
| `clade.mesh_objects` | off | on, off | Also draws mesh objects that have a cooked Clade (a `.plantsrc` beside the mesh, or one already derived from it) twig by twig and leaf by leaf, in a virtual-geometry run of their own. Their shadows still come from the mesh. Portals are not handled by this. Needs Clade on |
| `clade.crown_normal_blend` | 0 (off) | 0 to 1 | Turns the shading of a near tree's leaves toward the shape of the whole crown as the tree gets small on screen, so it looks more like its distant stand-in |
| `clade.broad_transmission` | off | on, off | Leaves of near trees that are small on screen let sunlight through as a whole crown does |
| `clade.crown_starts_under` | 800 display px | 64 to 4000 | The two settings above start when a tree is narrower than this on the display and are full at a quarter of it |
| `impostors.fog_shadows` | off | on, off | Gives ray fog the distant trees' sun shadows from a small map, read without tracing. Shown when `impostors.traced_shadows` is on. Only where ray fog reads the shadow maps (no ray tracing) |
| `impostors.fog_shadow_resolution` | 512 | 256 to 1024 | Texels along a side of that map. Double the size takes four times the memory and work. Shown when `fog_shadows` is on |
| `impostors.fog_shadow_reach` | 512 m | 128 to 1024 m | How far each way from the camera fog sees the traced trees. Farther spreads the same texels over more ground, so shafts are softer. Shown when `fog_shadows` is on |

The `clade.*` settings are declared in `component/src/clade_settings.rs` (the shading is described in `vg/format/src/crown.rs`), the `impostors.*` ones in `feature/impostor/src/settings.rs`.

## MCP tool `clade_frame_report`

Asks every running renderer to count what its Clade cull emits and returns each one's latest sample. Read-only. Registered by the editor part of this plugin (`src/clade_tools.rs`).

| Argument | Meaning |
|---|---|
| `lease_seconds` | How long the renderers keep counting after the call (default 10, held to 1 to 600) |

The answer is `clade` (the near tier) and `frame_tiers` (the other two).

`clade` has one entry for each Clade cull: `sample` (grows with each new count), `clusters`, `triangles`, `level_clusters`, `level_triangles`, `instances_walked`, `instances_not_ready`, `instances_drawn_as_impostor`, `clusters_kept`, `clusters_thinned`, `clusters_enlarged_under_2x`, `clusters_enlarged_2x_or_more`.

- The first call starts the counting and returns `null` for a renderer that has no sample yet: call again while the viewport is drawing.
- Samples are a few frames old.
- `clade` entries are not named after their renderer: with a Clade editor preview open beside the level, both are listed.
- With no renderer running, the call is an error.

`frame_tiers` has one entry for each render runtime, from its frame statistics (the same ones `show_performance` prints):

| Field | Meaning |
|---|---|
| `renderer` | The runtime's name |
| `classic.vertices_all_geometry` | Vertices of every counted draw of that renderer. Classic meshes have no counter of their own, so this also holds foliage and other passes: an upper bound |
| `classic.mesh_draws` | Indirect mesh draws with at least one instance |
| `impostor.instances` | Instances drawn from their impostor (no triangle count) |
| `impostor.instances_with_atlas_drawn_as_geometry` | Instances with an impostor that are near enough to be drawn as geometry |
| `impostor.fragments` | Marched proxy fragments, only while the impostor pixel counts are on |

`null` means not counted, not zero.
