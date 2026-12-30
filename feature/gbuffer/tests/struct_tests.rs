//! Tests for `GBufferGlobals` size, alignment and field offsets.

use helio_pass_gbuffer::GBufferGlobals;

// ── Size and alignment ────────────────────────────────────────────────────────

#[test]
fn gbuffer_globals_size_is_64() {
    assert_eq!(std::mem::size_of::<GBufferGlobals>(), 64);
}

#[test]
fn gbuffer_globals_alignment_is_4() {
    assert_eq!(std::mem::align_of::<GBufferGlobals>(), 4);
}

// ── Field offsets ─────────────────────────────────────────────────────────────

#[test]
fn frame_field_offset_is_0() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, frame), 0);
}

#[test]
fn delta_time_field_offset_is_4() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, delta_time), 4);
}

#[test]
fn light_count_field_offset_is_8() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, light_count), 8);
}

#[test]
fn ambient_intensity_field_offset_is_12() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, ambient_intensity), 12);
}

#[test]
fn ambient_color_field_offset_is_16() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, ambient_color), 16);
}

#[test]
fn debug_mode_field_offset_is_32() {
    assert_eq!(std::mem::offset_of!(GBufferGlobals, debug_mode), 32);
}
