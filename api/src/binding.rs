//! Binding the mesh pools on a device whose storage bindings are smaller than they can be.
//!
//! A pool grows to the device's largest buffer, which is more than one storage binding may
//! cover (4 GB against 2 GB on Direct3D 12). A shader that binds such a pool gets its first
//! part: the ray passes leave out the meshes that lie past it.

/// The most bytes of one buffer a storage binding covers, a multiple of 256.
pub fn storage_binding_limit(device: &wgpu::Device) -> u64 {
    u64::from(device.limits().max_storage_buffer_binding_size) & !255
}

/// `buffer` as a storage binding: all of it, or its first [`storage_binding_limit`] bytes
/// where it is larger than that.
pub fn bindable<'a>(device: &wgpu::Device, buffer: &'a wgpu::Buffer) -> wgpu::BindingResource<'a> {
    match binding_size(buffer.size(), storage_binding_limit(device)) {
        None => buffer.as_entire_binding(),
        size => wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: 0, size }),
    }
}

/// The size to bind of a buffer of `size` bytes, where not all of it can be.
fn binding_size(size: u64, limit: u64) -> Option<wgpu::BufferSize> {
    (size > limit).then(|| wgpu::BufferSize::new(limit)).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool sizes of a level that did not fit: the whole of a small one, the limit of a large one.
    #[test]
    fn a_pool_larger_than_a_binding_is_bound_up_to_the_limit() {
        let limit = 2_147_483_644_u64 & !255;
        assert_eq!(binding_size(1024, limit), None);
        assert_eq!(binding_size(limit, limit), None);
        assert_eq!(binding_size(4_294_967_264, limit).map(|s| s.get()), Some(limit));
        assert_eq!(limit % 256, 0);
    }
}
