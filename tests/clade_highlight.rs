//! The Clade editor's highlight (`helio_vg_format::debug_view::PLANT_HIGHLIGHT_MODE`): the debug pass's shader with
//! the word the part table's header names the prototype by.

use helio_vg_format::composed::ComposedHeader;
use helio_vg_format::debug_view::{PLANT_HIGHLIGHT_MODE, VgDebugView};

#[test]
fn the_debug_shader_validates_and_reads_the_highlight_word_where_the_rust_writes_it() {
    let source = helio_pass_vg_shade::debug_source();
    let source = helio_core::shader::resolve_with(&source, &[]);
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{e:?}"));
    let (span, offset) = module
        .types
        .iter()
        .find_map(|(_, ty)| match &ty.inner {
            naga::TypeInner::Struct { members, span }
                if ty.name.as_deref() == Some("VgComposedHeader") =>
            {
                Some((
                    *span as usize,
                    members
                        .iter()
                        .find(|m| m.name.as_deref() == Some("highlight"))
                        .expect("the highlight word")
                        .offset as usize,
                ))
            }
            _ => None,
        })
        .expect("the part table's header");
    assert_eq!(
        (span, offset),
        (
            std::mem::size_of::<ComposedHeader>(),
            std::mem::offset_of!(ComposedHeader, highlight)
        )
    );
    assert_eq!(
        VgDebugView::from_active_id(PLANT_HIGHLIGHT_MODE),
        Some(VgDebugView::PlantHighlight)
    );
}
