//! Meshes (`pulsar.meshes`): the plugin's root crate, the one place the
//! plugin registers everything it contributes.
//!
//! The plugin's other crates hold the code: `helio-mesh-api` (the contracts
//! other kinds read), the feature crates (`helio-pass-*`: the object batch,
//! culling, the drawers, virtual geometry), `meshes_component` (the SceneDB
//! components, their methods, the scene join, import) and `meshes_editor`
//! (the level editor UI and thumbnails). None of them registers a
//! contribution; this crate imports them and registers them
//! through its [`build`], so
//! this file and the two modules below are the whole list of what the plugin
//! brings:
//!
//! - [`runtime`]: what a game links. The component classes, the Helio
//!   features, the scene join and its columns, the subsystems, picking and
//!   framing geometry, animated content, movability, skinned mesh access,
//!   the headless report, the project settings, the asset seams, the model
//!   importer and the level record migrations.
//! - `editor` (with the `editor` feature): what the editor adds. The
//!   hierarchy icon, the Create menu's primitive meshes and the asset
//!   browser's thumbnails.
//!
//! Every registration names this crate as its origin
//! (`p.origin()`), so the plugin gate skips all of them while
//! a project disables the plugin, and the plugin catalog lists them under
//! `pulsar.meshes`. Other plugins never depend on this crate (only on
//! `helio-mesh-api`); hosts reach it through the installed set or a
//! generated game, a game without the `editor` feature.

// The plugin's descriptor (`pulsar-plugin.toml`): linking this crate installs
// the plugin; a project enables it or not (`pulsar_plugins`).
pulsar_plugins::installed!("pulsar-plugin.toml", build);

// This root's text (`locales/`).
#[cfg(feature = "editor")]
rust_i18n::i18n!("locales", fallback = "en");

/// Everything the plugin registers (runtime always, editor with the `editor`
/// feature).
pub fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The property categories, translated where shown (`locales/`).
    #[cfg(feature = "editor")]
    pulsar_plugins::translations!(p);
    // The icon the editor shows beside this plugin (Extensions window).
    #[cfg(feature = "editor")]
    p.add(pulsar_plugins::PluginIcon {
        origin: p.origin(),
        format: pulsar_plugins::IconFormat::Png,
        bytes: include_bytes!("../icon.png"),
    });
    // The plugin's `examples/` folder, read-only (`examples`).
    p.add(examples::provider(p.origin()));
    // A `.mesh` as binary glTF, from the file manager's "Export as".
    #[cfg(feature = "gpu")]
    p.add(asset_export::ExporterRegistration {
        origin: p.origin(),
        exporter: &export::GlbExporter,
    });
    runtime::build(p);
    #[cfg(feature = "editor")]
    editor::build(p);
    #[cfg(feature = "prepare")]
    p.add(asset_preparation::AssetPreparer {
        origin: p.origin(),
        id: "meshes.impostor",
        label: "Mesh impostors",
        jobs: meshes_component::impostor_prepare::jobs,
        placed: Some(meshes_component::impostor_prepare::placed_jobs),
        loads_to_ask: &["mesh"],
        derived: &[meshes_component::impostor_store::EXTENSION],
    });
    #[cfg(feature = "prepare")]
    p.add(asset_preparation::AssetPreparer {
        origin: p.origin(),
        id: "meshes.virtual_geometry",
        label: "Virtual geometry",
        jobs: meshes_component::virtual_geometry_host::jobs,
        placed: Some(meshes_component::virtual_geometry_host::placed_jobs),
        loads_to_ask: &["mesh"],
        // A static mesh's is written into its `.mesh`.
        derived: &[meshes_component::components::CLUSTERS_EXTENSION],
    });
    // Impostor atlases, plant Clades and virtual geometry are built as Nebula
    // builders, here or on a cluster.
    #[cfg(feature = "prepare")]
    p.add(meshes_component::impostor_build::builder(p.origin()));
    #[cfg(feature = "prepare")]
    p.add(meshes_component::clade_build::builder(p.origin()));
    #[cfg(feature = "prepare")]
    p.add(meshes_component::virtual_geometry_build::builder(
        p.origin(),
    ));
    #[cfg(feature = "prepare")]
    p.add(asset_preparation::AssetPreparer {
        origin: p.origin(),
        id: "meshes.clade",
        label: "Plant parts (Clade)",
        jobs: meshes_component::clade_prepare::jobs,
        // Nothing about a plant is turned on per instance.
        placed: None,
        loads_to_ask: &[],
        // Not the `.clade`: that is the asset.
        derived: &meshes_component::clade_prepare::DERIVED,
    });
    // What stands for the far places of a level that streams.
    #[cfg(feature = "prepare")]
    p.add(far_squares::registration(p.origin()));
}

#[cfg(feature = "editor")]
pub use clade_editor;
pub use helio_mesh_api;
pub use meshes_component;
#[cfg(feature = "editor")]
pub use meshes_editor;

mod examples;
#[cfg(feature = "gpu")]
pub mod export;
#[cfg(feature = "prepare")]
mod far_squares;
#[cfg(feature = "gpu")]
mod rendering;
pub mod runtime;

#[cfg(feature = "editor")]
mod clade_rebuild;
#[cfg(feature = "editor")]
mod clade_tools;
#[cfg(feature = "editor")]
pub mod editor;
#[cfg(feature = "editor")]
mod mesh_tools;

// The plugin as a library of its own, loaded by the editor from `plugins/editor`
// (`cargo build -p <this package> --release --features dll`).
#[cfg(feature = "dll")]
plugin_editor_api::export_library_plugin!();
