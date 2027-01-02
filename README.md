# Meshes

Put 3D models into your levels. Meshes imports glTF, FBX, OBJ and USD files and draws them, including characters with a skeleton and very detailed models.

## Get started

1. Copy a model file, with its textures, into your project, for example into `assets/models`.
2. When the editor offers to import it, choose your settings and import.
3. Drag the `.mesh` file from Files into the viewport.

For a shape without a file, use **Create > Cube**, **Sphere**, **Cylinder** or **Plane**. The guide [Importing models](https://github.com/Far-Beyond-Pulsar/docs/blob/main/public/docs/guides/game-dev/importing-models.md) explains the import settings.

The plugin comes with Pulsar and is on by default, so there is nothing to add to your project. To turn it off for a project, add this to the project's `Pulsar.toml`:

```toml
[plugins]
"pulsar.meshes" = false
```

## What you need

- The Pulsar editor.
- The Materials and Lights plugins, which are also on by default, to give surfaces their look and to light them.

## For developers

Static, skeletal and virtual-geometry meshes: their batching, culling, drawers and asset import.

`pulsar.meshes` ("Meshes") is a plugin of
[Pulsar-Native](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), the engine and editor that renders with
[Helio](https://github.com/Far-Beyond-Pulsar/Helio). Pulsar-Native vendors this repository as a git submodule
at `plugins/vendor/meshes`.

### What it owns

The plugin brings everything about its kind: its data and methods, the contracts other plugins read, how it is
drawn, its settings and its editor UI. The engine and Helio do not know it by name.
[How Pulsar fits together](https://github.com/Far-Beyond-Pulsar/Pulsar-Native/blob/main/ARCHITECTURE.md) explains this on one page.

| Crate | Path | What |
|---|---|---|
| `helio-android-demos` | `android-demos/` | Helio demos compiled for Android — one feature per demo |
| `helio-mesh-api` | `api/` | The meshes' public contract: the rows their components author, the batch, draw and frame data their passes publish, the ray-instance rows their acceleration publishes, and their WGSL. The one crate another kind reads a mesh concept from. |
| `helio-asset-compat` | `asset-compat/` | SolidRS integration layer for Helio renderer - asset loading and conversion |
| `meshes_plugin` | `./` (`src/`) | The plugin's root crate: the one place it registers everything it contributes (`src/runtime.rs`; `src/editor.rs` with the `editor` feature). Its integration tests are in `tests/`. |
| `meshes_component` | `component/` | The SceneDB components (static and skeletal meshes, their draw rows, authored LOD, virtual-geometry overrides), mesh assets and their import, the scene join, LOD selection, the virtual-geometry host and picking. |
| `meshes_editor` | `editor/` | The editor crate: the level editor's mesh entries and icon and the asset browser's mesh thumbnails |
| `meshes-examples` | `examples/` | The meshes plugin's standalone hosts on Helio: its demos and GPU tests |
| `helio-pass-forward-lit` | `feature/forward/` | The forward-lit mesh drawer (presets without a G-buffer) |
| `helio-pass-gbuffer` | `feature/gbuffer/` | The meshes' G-buffer drawer (opens the G-buffer phase) |
| `helio-pass-impostor` | `feature/impostor/` | Mesh impostors: the atlas bake in compute, the atlas textures and the march that draws a distant mesh from them |
| `helio-impostor-bake` | `impostor/bake/` | The CPU side of an impostor bake (view layout, BVH, atlas assembly) and a CPU reference of the march |
| `helio-impostor-format` | `impostor/format/` | The impostor atlas's layout, view mapping and file format, shared by the baker and the renderer |
| `helio-pass-indirect-dispatch` | `feature/indirect-dispatch/` | Builds the meshes' indirect draw arguments |
| `helio-pass-object-batch` | `feature/object-batch/` | GPU-driven sort/group/batch pipeline: turns SceneDB's StaticObjectComponent rows into instances/draw_calls/material_class_ranges with zero per-frame CPU involvement |
| `helio-pass-occlusion-cull` | `feature/occlusion-cull/` | Hi-Z occlusion culling of the mesh instances |
| `helio-pass-mesh-rays` | `feature/rays/` | The meshes' tracer of ray streams (`helio_frame_api::rays::stream`): ray queries against the frame's TLAS culled by the ray's coordinate space (`RAY_SPACE_GROUPS`), nearest hits and occlusion, and the surface passes: each hit's material evaluated by its program (the drawers' template and graph composed into the meshes' hit program, textures at the ray cone's footprint) over the hits binned by program |
| `helio-pass-shadow` | `feature/shadow/` | The meshes' shadow-caster drawer (opens the shadow-caster phase): each face takes a caster as geometry, as an impostor or as virtual geometry's clusters |
| `helio-pass-shadow-dirty` | `feature/shadow-dirty/` | Which shadow views need redrawing |
| `helio-pass-transparent` | `feature/transparent/` | The meshes' transparent drawer |
| `helio-pass-vg` | `feature/vg/` | Virtual geometry's graph glue as a Helio feature: the pass chain, its order, and the passes that tie the streaming store to the graph. |
| `helio-pass-vg-bvh` | `feature/vg-bvh/` | Virtual geometry: GPU Morton LBVH (GCBVH top level) over VG instances, with batch leaves and refit-only updates |
| `helio-pass-vg-cull` | `feature/vg-cull/` | Virtual geometry GPU culling: instance BVH + cluster DAG cut, two-phase Hi-Z occlusion, tier/bin output |
| `helio-pass-vg-raster` | `feature/vg-raster/` | Helio virtual geometry raster: Tier 1 hardware visbuffer raster, Tier 2 software micro-polygon raster, tile classification |
| `helio-pass-vg-shade` | `feature/vg-shade/` | Virtual geometry deferred shading: vis resolve, G-buffer attribute/material evaluation as a materials compute kernel binned by material program (template and graph), and final depth |
| `helio-pass-instance-sets` | `feature/instance-sets/` | Mesh instance sets (`InstancedMeshComponent`, a `.meshinstances` file): culls cells, then instances, for the view and each shadow face, and lists them for the virtual-geometry run, the classic drawer and the shadow atlas |
| `helio-mesh-host` | `host/` | The meshes' SceneDB components and ray-tracing projection for standalone Helio hosts (pulsar.meshes): the plugin's examples, tests, web and Android demos. Engines register their own components. |
| `helio-snapshot` | `snapshot/` | Headless snapshot renderer for Helio — loads a model file, renders one frame, saves a PNG |
| `helio-vg-build` | `vg/build/` | Virtual geometry cluster-DAG builder (triangles, and volume cells for far leaves) and .vgeo writer/reader (pure CPU, no GPU dependencies) |
| `helio-vg-codec` | `vg/codec/` | How a virtual geometry page is stored in a .vgeo file: lossless coding of the page the GPU reads |
| `helio-vg-format` | `vg/format/` | Virtual geometry cluster/page/hierarchy formats shared by the offline builder, streamer and GPU passes |
| `helio-vg-stream` | `vg/stream/` | Virtual geometry page streaming: GPU page pool, residency table, request readback, upload scheduler |
| `helio-clade-build` | `plant/build/` | Clade, plants built from repeated parts: the cook (pure CPU) |
| `helio-clade-format` | `plant/format/` | Clade's file formats: the plant source (`.plantsrc`) and the cooked Clade (`.clade`) |
| `clade_editor` | `plant/editor/` | The Clade editor: a plant's original mesh beside its Clade, its parts, and what each costs from a distance |
| `helio-web-demos` | `web-demos/` | The meshes plugin's scenes compiled to WASM, one feature per demo; `cargo run --bin web` builds every demo and serves them |

- **Root crate** `meshes_plugin`: the only crate that registers anything
  (component classes, the Helio features, the scene join, settings, asset
  seams, the importer; with `editor`, the level editor entries and
  thumbnails). A game links it without `editor`; the editor links it with.
  Other plugins never depend on it, only on `helio-mesh-api`.
- **Requires**: nothing. A project enables or disables the plugin in its
  `Pulsar.toml` (`[plugins]`); disabled, the kind is absent and the frame
  draws without it.
- **Works with, when they are enabled**: lights, materials, animation, bake, portals, foliage and GI, through
  `helio-light-api`, `helio-mats`, `skeletal_assets`, `helio-portal-api`, `helio-foliage-api` and `helio-gi-api`. All optional.
- **Its examples and GPU tests** draw whole scenes, so they also use the plugins for lights, materials, bake, view icons, GI and sky.
  The plugin itself does not need them.

### Spline meshes

`SplineMeshComponent` bends a source mesh along the spline on the same object. The editor bakes the result
(`meshes_component::spline_mesh`) into `assets/spline_meshes/<object id>.mesh` and shows it with the object's
`StaticMeshComponent`, so drawing, virtual geometry, shadows, ray tracing and collision need nothing new. It bakes on a
property edit, and at a level save and at Play for a curve that changed. Splines is an optional requirement. The source
is not subdivided, and roll is authored as a value at each end of the curve. It compiles; its tests and the editor flow have not been run.

### Stand-ins of squares

`meshes_component::square_bake` makes one far stand-in for one square of a level, on the CPU: the square's static
opaque meshes merged and simplified within an error in metres and to a triangle limit, with their materials baked
into one small atlas. Its input is decoded mesh data and resolved materials, its output a `.mesh` and images, and a
stand-in is itself input for a larger square. Masked, transparent, animated and unknown materials and skinned meshes
are left out with a reason. Nothing calls it yet, and nothing draws what it makes.

### Lights of a source file

`helio-asset-compat` gives a source's lights as `ConvertedScene::lights`, one row for each visible node
that has one: it stands where the node does and shines where the node points, in the scene's axes and
at the import scale. `ConvertedScene::light_sources` names each by its nodes, the same on every read, and gives
the range the source sets, if any.

The importer hands them on as neutral `plugin_editor_api::SourceLamp`s (`import/placed.rs`), with the components
that show its meshes. An import companion, such as the lights plugin's, makes components of the lamps, and the import
writes a class that places everything (`asset_import::model_class`). This plugin names no light component.

### Animated models without a skin

A `.glb` whose animations move plain nodes (hinges, doors, landing gear) imports as a static
mesh, without its animations, unless its import option **Node animations** is on. Then it
becomes a skeletal mesh with rigid parts, its skeleton and one animation sequence a clip;
play or scrub it with the animation component beside a `SkeletalMeshComponent`.

### Skinning and the ray-traced scene

- **The skin cache** (`meshes_component::skin_cache`): one compute pass
  blends each posed skinned instance's palette into its vertices once a frame
  (`helio_mesh_api::SKIN_CACHE`, its instance table `SKIN_CACHE_ROWS`), only
  for the instances whose palette changed, keeping the previous positions for
  motion vectors. Every drawer (G-buffer, shadow casters and transmittance,
  forward, transparent, selection) reads it through `//!use mesh_skinning`;
  no drawer blends a palette. It skins what the camera frames or rays trace,
  and what only its shadow shows: the shadow cull marks which skinned casters
  reach a live shadow face (`SKIN_SHADOW_REACH`) and the cache reads that
  back a few frames later. When the cache is full, instances in view win and a
  shadow-only one casts its rest pose.
- **Crowds**: skinned meshes that show one pose together (`ShownShared`, from
  the animation's `SharedPose`) share one range of the cache, skinned once,
  and one BLAS, so a crowd costs a row and a ray instance each. A mesh also
  shows the level of detail for its size on the screen
  (`skeletal_mesh_component/geometry.rs`); an import makes simpler levels for
  a skinned model that has one (`import/simpler.rs`).
- **Where skinned meshes are** (`meshes_component::mesh_places`): read once a
  frame from the journals of owners, parents and transforms, for the skin
  cache and the ray-traced scene both. What did not move costs nothing.
- **The ray-traced scene**: the engine world's (`meshes_component::ray_scene`,
  static and skinned meshes; a skinned instance with its own pose has its own deforming BLAS,
  refit from the cache under a triangle budget a frame) and the standalone
  hosts' (`helio_mesh_host::ray_tracing`, `StaticObjectComponent` rows). Both
  cull instances by distance and angle and report the acceleration
  structures' stats; the settings are `helio_pass_mesh_rays::RAY_TRACING`
  (`ray_tracing` in a project). The engine world's static structures can have a
  memory limit for the whole device (`ray_tracing.structure_memory_mb`): the
  meshes that look smallest are then left out (`meshes_component`'s
  `ray_budget`). Helio's `rendering.md`, "As built: Skinned
  meshes, foliage and culling in the TLAS", has the design. The engine
  world's top-level structure is recorded beside the frame
  (`Renderer::record_with_frame`): with a crowd it is most of what publishing
  takes.
- **Cut-outs in the ray-traced scene**: a static mesh's leaves carry opacity
  micromaps (`meshes_component::cut_out_micromaps`), so rays skip their holes
  without a shader's test. They are made in the background from the material's
  alpha and kept as derived data; `ray_tracing.cut_out_micromaps` turns them
  off. Helio's `rendering.md`, "As built: Cut-outs in opacity micromaps".
- **Materials at hits**: each traced row names the program its material is
  evaluated by (`RayInstance::program`, an index of the `RAY_PROGRAMS`
  payload both projections publish with the TLAS). The tracer's surface
  passes (`helio_pass_mesh_rays::surfaces`) are a kernel of the materials'
  compute evaluation (`helio_mats::compute`): the table-driven program, or
  the hits binned by program and each compiled program run over its own hits;
  a program not compiled yet, or one of more than `MAX_MATERIAL_BINS` in one
  frame, shades by the
  table. Helio's `rendering.md`, "Materials at mesh hits", has the design
  and the costs.

### Movability

What each part does with a mesh's `movability` (`helio_core::Movability`). `Static` and `Stationary` are the same
to a mesh: neither moves nor deforms. In play, a `Static` mesh that moves is reported once
(`helio_component::StaticMoveWatch`); it is still drawn where it is. A mesh inside a moving frame (a ship's deck)
counts as movable whatever it says, because the frame moves it.

| Part | Static, Stationary | Movable | Dynamic (deforms too) |
|---|---|---|---|
| Scene join, object batch | Rows are written when they change. Casters go to the static shadow list; one that moves makes that list's cached results stale. | The same rows; casters go to the movable shadow list. | As movable. |
| Main view culling and drawers | Do not ask: what a pixel costs is the same. | Motion vectors from last frame's transform. | As movable; a deforming mesh draws its changed vertices. |
| Shadow maps (`shadow-dirty`, `shadow`) | Drawn into the cached static layer, again only when a caster or the light's view changes. | Drawn into the dynamic layer, in the faces its old and new bounds touch. | As movable. |
| Virtual geometry | Cooked once. The instance tree stands while nothing moves; a frame where any instance moved refits all of it. Casts into the cached static layer from its clusters. | As static; casts into the dynamic layer from its clusters. | Never: its clusters would move on. It keeps its classic mesh. |
| Impostors | Drawn far away; the sun's traced shadow reads the atlas. | Drawn far away; casts its geometry into the dynamic layer. | Never. |
| Ray-traced scene | One acceleration structure a mesh, shared by its instances, in the static caster class. | The same structure in the movable class; only its instance is rewritten. | A structure of its own, refit when its vertices change. |
| Skinned meshes | | | Always this: posed by the skin cache when the pose changes, refit under a budget. |

`tests/movement_scaling.rs` holds the cost to what moved, not to the size of the scene, and prints it by stage
(`movement_scaling_report`); `examples/move_benchmark.rs` times whole frames, with ray queries where the device has
them.

### Settings for trees and far meshes

All are project settings, listed as advanced. They are new and **not yet verified by a run**: nothing has been
measured or looked at in the editor. The rest of the meshes' settings are described where they are declared
(`component/src/*_settings.rs`, `feature/*/src/settings.rs`).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `virtual_geometry.level_fade_band` | 0 | 0 to 1 | Cross-fade between two levels: while a group's error is within this share above the threshold, both levels draw complementary pixels (one dither value per pixel and instance), so a change of level does not pop. Replaces the hysteresis while on; costs both levels' triangles for the parts in the band. Declared in `component/src/vg_settings.rs` |
| `virtual_geometry.level_hysteresis` | 0.25 | 0 to 1 | How much closer to the threshold part of a mesh must get before it changes back to the coarser level, so a camera wavering about one distance does not make it flip. Higher keeps fine detail a little longer and draws somewhat more. 0: the level depends only on the view. One cut serves meshes and Clades. Declared in `component/src/vg_settings.rs` |
| `clade.mesh_objects` | off | on, off | Also draws mesh objects that have a cooked Clade (a `.plantsrc` beside the mesh, or one already derived from it) twig by twig and leaf by leaf, in a virtual-geometry run of their own. Their shadows still come from the mesh. Portals are not handled by this. Needs Clade on |
| `clade.crown_normal_blend` | 0 (off) | 0 to 1 | Turns the shading of a near tree's leaves toward the shape of the whole crown as the tree gets small on screen, so it looks more like its distant stand-in |
| `clade.broad_transmission` | off | on, off | Leaves of near trees that are small on screen let sunlight through as a whole crown does |
| `clade.crown_starts_under` | 800 display px | 64 to 4000 | The two settings above start when a tree is narrower than this on the display and are full at a quarter of it |
| `clade.dotted_leaf_edges` | off | on, off | Near trees cut their leaves against a hashed threshold, as the classic near drawer does by default, instead of the material's |
| `impostors.fog_shadows` | off | on, off | Gives ray fog the distant trees' sun shadows from a small map, read without tracing. Shown when `impostors.traced_shadows` is on. Only where ray fog reads the shadow maps (no ray tracing) |
| `impostors.fog_shadow_resolution` | 512 | 256 to 1024 | Texels along a side of that map. Double the size takes four times the memory and work. Shown when `fog_shadows` is on |
| `impostors.fog_shadow_reach` | 512 m | 128 to 1024 m | How far each way from the camera fog sees the traced trees. Farther spreads the same texels over more ground, so shafts are softer. Shown when `fog_shadows` is on |

The `clade.*` settings are declared in `component/src/clade_settings.rs` (the shading is described in `vg/format/src/crown.rs`), the `impostors.*` ones in `feature/impostor/src/settings.rs`.

### MCP tool `clade_frame_report`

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

### Building and testing

Like [Plugin_Physics](https://github.com/Far-Beyond-Pulsar/Plugin_Physics), this plugin's crates are members
of Pulsar-Native's workspace: their dependencies are `workspace = true`, and
Helio comes from Pulsar-Native's `crates/renderer/helio` submodule. It builds
only inside a Pulsar-Native checkout:

```bash
git clone --recursive https://github.com/Far-Beyond-Pulsar/Pulsar-Native
cd Pulsar-Native
cargo check -p helio-android-demos -p helio-mesh-api -p helio-asset-compat -p meshes_component -p meshes_editor -p meshes_plugin --features meshes_plugin/editor -p meshes-examples -p helio-pass-forward-lit -p helio-pass-gbuffer -p helio-pass-impostor -p helio-impostor-bake -p helio-impostor-format -p helio-pass-indirect-dispatch -p helio-pass-object-batch -p helio-pass-occlusion-cull -p helio-pass-mesh-rays -p helio-pass-shadow -p helio-pass-shadow-dirty -p helio-pass-transparent -p helio-pass-vg -p helio-pass-vg-bvh -p helio-pass-vg-cull -p helio-pass-vg-raster -p helio-pass-vg-shade -p helio-pass-instance-sets -p helio-clade-build -p helio-clade-format -p clade_editor -p helio-mesh-host -p helio-snapshot -p helio-vg-build -p helio-vg-codec -p helio-vg-format -p helio-vg-stream -p helio-web-demos --tests
cargo test -p helio-mesh-api -p meshes_component -p meshes_plugin -p helio-pass-forward-lit -p helio-pass-gbuffer -p helio-pass-impostor -p helio-impostor-bake -p helio-impostor-format -p helio-clade-build -p helio-clade-format -p helio-pass-indirect-dispatch -p helio-pass-object-batch -p helio-pass-occlusion-cull -p helio-pass-mesh-rays -p helio-pass-shadow -p helio-pass-shadow-dirty -p helio-pass-transparent -p helio-pass-vg -p helio-pass-vg-bvh -p helio-pass-vg-cull -p helio-pass-vg-raster -p helio-pass-vg-shade -p helio-pass-instance-sets -p helio-vg-codec
```

Suites that render real frames need a GPU; CI leaves them out by name
(Pulsar-Native's `.config/nextest.toml`, `ci` profile). This repository's CI
checks the plugin inside a Pulsar-Native checkout: rustfmt, clippy and the
`ci` profile's tests.

A change that spans this plugin and Pulsar-Native (or Helio) merges
dependency-first: merge here, re-pin `plugins/vendor/meshes` in Pulsar-Native to
this repository's `main`, then merge the Pulsar-Native PR (Pulsar-Native's
`docs/public/docs/engine-dev/foundations/crates.md`, "Submodule pins").

### Architecture

- [Every object kind is a plugin](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/plugin-migration.md): the
  rule, what Helio is, the plugin table and the "As built" notes of each
  phase.
- [The layered rewrite](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/docs/architecture/layered-rewrite.md): layers, buffer
  contracts, extension points and why the renderer has this shape.
- [The `helio-architecture` skill](https://github.com/Far-Beyond-Pulsar/Helio/blob/main/.agents/skills/helio-architecture/SKILL.md): required reading for any change
  here (see `AGENTS.md`).
- Pulsar-Native's `docs/public/docs/engine-dev/foundations/plugin-system.md` and `docs/public/docs/engine-dev/foundations/crates.md`: plugin
  descriptors, the installed set and the submodule pins.

History before 2026-11-02 (when the plugin moved into Pulsar-Native) is in
Helio's repository; this repository's history starts with that move
(`git subtree split` of `plugins/vendor/meshes`).

### License

MPL-2.0, as the rest of Pulsar (`LICENSE`).
