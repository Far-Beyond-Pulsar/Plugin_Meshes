//! The Clade editor (`pulsar.meshes`): a plant's original mesh beside its Clade, its building blocks and pieces, and
//! what each costs from a distance (`docs/public/docs/engine-dev/geometry/clade-editor-plan.md`).
//!
//! - [`document`]: the plant's files read and summarised; [`distance`]: what a plant draws from a distance (also the
//!   MCP tools' numbers); [`model`]: what the editor shows, as plain data, and its pictures. No UI in these;
//! - [`look`] and [`words`]: the one selection the whole window follows, and every sentence it says. No UI either;
//! - `editor`: the tab, its tasks and its frame; `parts`, `centre`, `atlas` and `inspector`: its columns;
//! - `preview`: the real renders; `saved`: what is remembered between openings;
//! - [`thumbnail`]: a plant's picture in the asset browser;
//! - [`provider`]: the `.plantsrc` and `.clade` file types and the editor that opens them.
//!
//! This crate registers nothing: the meshes plugin's root registers [`provider`] behind its
//! `editor` feature.

// The editor's text, in the Interface Language (`locales/`).
rust_i18n::i18n!("locales", fallback = "en");

mod composed;
pub mod distance;
pub mod document;
mod drawn;
pub mod look;
pub mod model;
mod original;
mod pictures;
pub mod provider;
pub mod thumbnail;
pub mod viewport_input;
pub mod words;

mod atlas;
mod centre;
mod editor;
mod inspector;
mod parts;
mod picture;
mod preview;
mod preview_level;
mod region;
mod saved;

pub use editor::CladeEditor;
pub use provider::{CladeEditorProvider, PROVIDER_ID};

#[cfg(test)]
mod ui_tests;
