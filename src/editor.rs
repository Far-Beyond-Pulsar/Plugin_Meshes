//! What the meshes plugin registers for the editor (the `editor` feature):
//! its level editor entries, the asset browser's thumbnails and the Clade
//! editor (`clade_editor`).

use meshes_editor::{level_editor, spline_mesh, thumbnails};
use ui_common::asset_thumbnails::ThumbnailRendererRegistration;
use ui_level_editor::extend::{
    CreateEntry, ObjectIconRegistration, PlayHook, PropertyFollowUp, SaveHook,
};

// The authored LOD levels edit as a reflected list (one card per level).
// A type attachment (no origin): it stays with the type it hints.
ui_common::register_reflected_list_editor!(meshes_component::LODLevel);

/// The Create menu's primitive meshes ([`level_editor::PRIMITIVES`]).
macro_rules! primitive_entries {
    ($p:expr; $($index:literal),*) => {$(
        $p.add(CreateEntry {
            origin: $p.origin(),
            id: level_editor::PRIMITIVES[$index].id,
            menu_label: Some(level_editor::PRIMITIVES[$index].menu_label),
            environment_label: None,
            quick_add: None,
            offered: None,
            order: level_editor::PRIMITIVES[$index].order,
            create: level_editor::PRIMITIVES[$index].create,
        });
    )*};
}

/// Source models, drawn by the meshes' snapshot renderer
/// ([`thumbnails::MODEL_EXTENSIONS`]).
macro_rules! model_thumbnails {
    ($p:expr; $($index:literal),*) => {$(
        $p.add(ThumbnailRendererRegistration {
            origin: $p.origin(),
            extension: thumbnails::MODEL_EXTENSIONS[$index],
            render: thumbnails::render_model_thumbnail,
        });
    )*};
}

/// The material assets of the slots of the `.mesh` at `path`.
fn slot_materials(path: &std::path::Path) -> Option<Vec<String>> {
    let (_, slots, _) = meshes_component::mesh_cache::read_metadata(path)?;
    let materials = slots.into_iter().map(|slot| slot.material_asset);
    Some(materials.filter(|material| !material.is_empty()).collect())
}

/// Everything the plugin registers for the editor.
pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // ── Level editor ────────────────────────────────────────────────────────

    // An object holding a mesh shows as one in the hierarchy.
    p.add(ObjectIconRegistration {
        origin: p.origin(),
        id: "meshes",
        order: 200,
        icon: level_editor::object_icon,
    });

    primitive_entries!(p; 0, 1, 2, 3);

    // The materials a `.mesh` gives its slots, so deleting one says who uses it.
    p.add(pulsar_content::AssetReferenceReader {
        origin: p.origin(),
        extension: "mesh",
        read: slot_materials,
    });

    // A spline mesh bakes when edited, and follows its curve at a save and at Play.
    for property in ["source", "forward_axis", "scale", "roll_start", "roll_end"] {
        p.add(PropertyFollowUp {
            origin: p.origin(),
            class_name: meshes_component::SPLINE_MESH_COMPONENT,
            property,
            follow: spline_mesh::property_edited,
        });
    }
    p.add(SaveHook {
        origin: p.origin(),
        id: "meshes.spline_mesh",
        before_save: spline_mesh::before_save,
    });
    p.add(PlayHook {
        origin: p.origin(),
        id: "meshes.spline_mesh",
        before_play: spline_mesh::before_play,
    });

    // The impostor's bake state on the mesh's card.
    p.add(pulsar_world_registry::ComponentStatusRegistration {
        origin: p.origin(),
        class_name: "StaticMeshComponent",
        watch: |value| {
            value
                .downcast_ref::<meshes_component::StaticMeshComponent>()
                .and_then(meshes_component::impostor_status::watch)
        },
    });

    // ── Asset browser ───────────────────────────────────────────────────────

    // Native `.mesh` assets, rasterised on the CPU.
    p.add(ThumbnailRendererRegistration {
        origin: p.origin(),
        extension: "mesh",
        render: thumbnails::render_mesh_thumbnail,
    });

    // Clades, and sources with their Clade beside them: the whole tree.
    for extension in [
        helio_clade_format::cooked::EXTENSION,
        helio_clade_format::source::EXTENSION,
    ] {
        p.add(ThumbnailRendererRegistration {
            origin: p.origin(),
            extension,
            render: clade_editor::thumbnail::render,
        });
    }

    model_thumbnails!(p; 0, 1, 2, 3, 4, 5, 6, 7, 8, 9);

    // ── Asset editors ───────────────────────────────────────────────────────

    // The Clade editor: Clades (`.clade`) and their sources (`.plantsrc`).
    p.add(plugin_manager::PluginEditorProvider {
        origin: p.origin(),
        id: clade_editor::PROVIDER_ID,
        // Its preview renderer is this plugin's: stopped when a project disables it.
        create: || clade_editor::CladeEditorProvider::create(pulsar_plugins::origin!()),
    });

    // The same numbers as MCP tools (`clade_report`, `clade_why`).
    crate::clade_tools::add(p);

    // The editor's Rebuild button as a tool (`clade_rebuild`).
    crate::clade_rebuild::add(p);

    // A mesh asset's materials and detail settings (`mesh_asset`, `mesh_asset_set`).
    crate::mesh_tools::add(p);
}

#[cfg(test)]
mod tests {
    #[test]
    fn what_is_built_beside_an_asset_is_declared_and_the_clade_is_not() {
        let derived = asset_preparation::derived_files();
        for name in [
            "beech.cladevg",
            "beech.cladereport",
            "beech.mesh.impostor",
            "beech.mesh.81a83d7773c7a813.impostor",
            "BEECH.CLADEVG",
        ] {
            assert!(derived.contains(name), "{name}");
        }
        for name in [
            "beech.clade",
            "beech.plantsrc",
            "beech.mesh",
            "beech.gltf",
            "impostor",
            "cladevg",
            "beech.material",
        ] {
            assert!(!derived.contains(name), "{name}");
        }
    }

    #[test]
    fn clades_and_their_sources_have_thumbnails() {
        ui_common::asset_thumbnails::register_thumbnail_renderers();
        for name in ["a.clade", "a.plantsrc", "a.mesh"] {
            assert!(
                ui_common::thumbnails::supports_thumbnail(std::path::Path::new(name)),
                "{name}"
            );
        }
        assert!(!ui_common::thumbnails::supports_thumbnail(
            std::path::Path::new("a.cladevg")
        ));
    }

    #[test]
    fn the_clade_editor_opens_plant_sources_and_cooked_clades() {
        let provider = clade_editor::CladeEditorProvider::create(pulsar_plugins::origin!());
        assert_eq!(provider.provider_id(), clade_editor::PROVIDER_ID);
        let types: Vec<String> = provider
            .file_types()
            .into_iter()
            .map(|t| t.extension)
            .collect();
        assert_eq!(types, ["plantsrc", "clade"]);
    }
}
