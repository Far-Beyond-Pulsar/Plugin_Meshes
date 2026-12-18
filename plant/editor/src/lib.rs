//! The Clade editor (`pulsar.meshes`): views an instanced plant, its parts and levels, and the
//! cook's state (`.agents/CLADE_EDITOR_PLAN.md`).
//!
//! Phase C0, the viewer without a viewport:
//!
//! - [`document`]: the plant's files read and summarised, with no UI (tested without a window);
//! - [`provider`]: the `.plantsrc` and `.clade` file types and the editor that opens them;
//! - `editor`: the editor entity (loading the document in an editor task, the tree's state);
//! - `dock`: the dock workspace; every part of the editor is a panel in it;
//! - `views`: the panels' content (plant tree, materials, properties, stats, cook).
//!
//! This crate registers nothing: the meshes plugin's root registers [`provider`] behind its
//! `editor` feature.

pub mod debug;
pub mod distance;
pub mod document;
pub mod edit;
pub mod frame_report;
pub mod session;
pub mod overrides;
pub mod place;
pub mod species;
pub mod provider;
pub mod viewport_input;

#[cfg(feature = "preview")]
mod preview;
#[cfg(feature = "preview")]
mod preview_level;

mod dock;
mod editing;
mod panels;
mod sharing;
mod editor;
mod mockup;
mod views;

pub use editor::CladeEditor;
pub use provider::{CladeEditorProvider, PROVIDER_ID};

#[cfg(test)]
mod ui_tests;
