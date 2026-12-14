//! Programs only some frames need (the traced sun shadows, the debug views):
//! made on a task the first time they are asked for, inside the device's error
//! scopes, so asking never stalls the frame and a rejected shader is an error
//! in the log, never the graph's.

use std::sync::{Arc, Mutex};

/// Runs `make` inside the device's error scopes of this thread: a shader,
/// layout or pipeline it rejects (or a panic while making one) is the error,
/// instead of the device's uncaptured error or the caller's panic.
pub fn try_make<T>(
    device: &wgpu::Device,
    make: impl FnOnce(&wgpu::Device) -> T,
) -> std::result::Result<T, String> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(device)));
    // Innermost first. Native devices answer at once.
    let internal = ready(internal.pop()).flatten();
    let validation = ready(validation.pop()).flatten();
    if let Some(error) = validation.or(internal) {
        return Err(error.to_string());
    }
    made.map_err(|panic| {
        panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_owned()))
            .unwrap_or_else(|| "a panic".to_owned())
    })
}

fn ready<F: std::future::Future>(future: F) -> Option<F::Output> {
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::pin::pin!(future).poll(&mut context) {
        std::task::Poll::Ready(value) => Some(value),
        std::task::Poll::Pending => None,
    }
}

type Answer<T> = Arc<Mutex<Option<std::result::Result<T, String>>>>;

enum Making<T> {
    Unasked,
    Pending(Answer<T>),
    Ready(T),
    Failed,
}

/// Something made on a task the first time it is asked for ([`try_make`]).
pub(crate) struct Lazy<T>(Making<T>);

impl<T: Send + 'static> Lazy<T> {
    pub(crate) const fn new() -> Self {
        Self(Making::Unasked)
    }

    /// `T` once it is made; asks for it the first time. `without` says in the
    /// log what is missing when it cannot be made.
    pub(crate) fn poll(
        &mut self,
        device: &wgpu::Device,
        what: &'static str,
        without: &'static str,
        make: impl FnOnce(&wgpu::Device) -> T + Send + 'static,
    ) -> Option<&mut T> {
        if matches!(self.0, Making::Unasked) {
            let answer = Answer::<T>::default();
            let (to, device) = (answer.clone(), device.clone());
            helio_tasks::submit(helio_tasks::JobSpec::new(what).owner("helio"), move |_| {
                let made = try_make(&device, make);
                *to.lock().unwrap_or_else(|p| p.into_inner()) = Some(made);
            });
            self.0 = Making::Pending(answer);
        }
        if let Making::Pending(answer) = &self.0 {
            let made = answer.lock().unwrap_or_else(|p| p.into_inner()).take();
            match made {
                Some(Ok(made)) => self.0 = Making::Ready(made),
                Some(Err(error)) => {
                    log::error!("{what} failed, {without}: {error}");
                    self.0 = Making::Failed;
                }
                None => {}
            }
        }
        match &mut self.0 {
            Making::Ready(made) => Some(made),
            _ => None,
        }
    }

    pub(crate) fn get(&self) -> Option<&T> {
        match &self.0 {
            Making::Ready(made) => Some(made),
            _ => None,
        }
    }

    pub(crate) fn failed(&self) -> bool {
        matches!(self.0, Making::Failed)
    }
}
