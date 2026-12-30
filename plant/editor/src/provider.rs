//! The editor provider: the `.plantsrc` and `.clade` file types and the Clade editor that opens
//! them (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`, section 2).
//!
//! Both types are produced by tools, never created from the menu (an empty `default_content`).
//! Both package as they are (`copy_file_for_cook`), as before they had a file type. A `.clade`
//! whose source is beside it opens its source's document; one without opens read-only.

use crate::editor::CladeEditor;
use gpui::{App, AppContext as _, Window};
use plugin_editor_api::*;
use plugin_manager::{BuiltinEditorProvider, EditorContext};
use std::path::PathBuf;
use std::sync::Arc;
use ui::dock::PanelView;

/// The provider's id (the registration's).
pub const PROVIDER_ID: &str = "com.pulsar.clade-editor";
/// The editor's id.
pub const EDITOR_ID: &str = "clade-editor";

/// Opens Clades and their sources in the Clade editor.
pub struct CladeEditorProvider {
    /// The plugin's root crate, which registers this provider: the owner of the
    /// preview's renderer.
    origin: &'static str,
}

impl CladeEditorProvider {
    /// The registration's factory.
    pub fn create(origin: &'static str) -> Arc<dyn BuiltinEditorProvider> {
        Arc::new(Self { origin })
    }
}

/// The file types, by extension, name and icon: the Clade is the asset, its source what it is built from.
pub const FILE_TYPES: [(&str, &str, ui::IconName); 2] = [
    (
        helio_clade_format::source::EXTENSION,
        "Clade.FileType.Source",
        ui::IconName::Leaf,
    ),
    (
        helio_clade_format::cooked::EXTENSION,
        "Clade.FileType.Cooked",
        ui::IconName::Tree,
    ),
];

impl BuiltinEditorProvider for CladeEditorProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_ID
    }

    fn file_types(&self) -> Vec<FileTypeDefinition> {
        FILE_TYPES
            .iter()
            .map(|(extension, name, icon)| FileTypeDefinition {
                id: FileTypeId::new(*extension),
                extension: (*extension).to_owned(),
                display_name: rust_i18n::t!(*name).to_string(),
                icon: icon.clone(),
                color: gpui::rgb(0x4CAF50).into(),
                structure: FileStructure::Standalone,
                // Written by the import, the species generator or the preparer, never created.
                default_content: serde_json::Value::String(String::new()),
                creation_directory: None,
                cook: plugin_editor_api::file_types::copy_file_for_cook,
                categories: vec!["Meshes".to_owned()],
            })
            .collect()
    }

    fn editors(&self) -> Vec<EditorMetadata> {
        vec![EditorMetadata {
            id: EditorId::new(EDITOR_ID),
            display_name: rust_i18n::t!("Clade.Editor.Name").to_string(),
            supported_file_types: FILE_TYPES
                .iter()
                .map(|(e, ..)| FileTypeId::new(*e))
                .collect(),
        }]
    }

    fn can_handle(&self, editor_id: &EditorId) -> bool {
        editor_id.as_str() == EDITOR_ID
    }

    fn create_editor(
        &self,
        file_path: PathBuf,
        editor_context: &EditorContext,
        window: &mut Window,
        cx: &mut App,
    ) -> Result<Arc<dyn PanelView>, PluginError> {
        let project = editor_context.project_root.clone();
        let panel = cx.new(|cx| CladeEditor::new(file_path, project, self.origin, window, cx));
        Ok(Arc::new(panel))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offers_the_two_plant_file_types_for_one_editor() {
        let types = CladeEditorProvider { origin: "test" }.file_types();
        assert_eq!(
            types
                .iter()
                .map(|t| (t.extension.as_str(), t.display_name.as_str()))
                .collect::<Vec<_>>(),
            [("plantsrc", "Clade Source"), ("clade", "Clade")]
        );
        assert!(
            types.iter().all(|t| !t.is_creatable()),
            "produced by tools, never created"
        );
        let editors = CladeEditorProvider { origin: "test" }.editors();
        assert_eq!(editors.len(), 1);
        assert_eq!(editors[0].supported_file_types.len(), 2);
        assert!(CladeEditorProvider { origin: "test" }.can_handle(&EditorId::new(EDITOR_ID)));
    }
}
