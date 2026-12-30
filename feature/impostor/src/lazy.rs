//! Programs only some frames need (the traced sun shadows, the debug views):
//! compiled off the frame ([`helio_core::compile`]) the first time they are
//! asked for, inside the device's error scopes, so asking never stalls the
//! frame, who waits for the frame's compiles waits for them too, and a rejected
//! shader is an error in the log, never the graph's.

use helio_core::compile::Compiling;
use std::sync::Mutex;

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

enum Making<T> {
    Unasked,
    /// Its compile, and in it what the first poll after takes out.
    Pending(Compiling<Mutex<Option<Result<T, String>>>>),
    Ready(T),
    Failed,
}

/// Something compiled off the frame ([`helio_core::compile`]) the first time
/// it is asked for ([`try_make`]).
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
            self.0 = Making::Pending(Compiling::start(device, what, |device| {
                Mutex::new(Some(try_make(device, make)))
            }));
        }
        if let Making::Pending(compiling) = &self.0 {
            let made = compiling
                .ready()
                .and_then(|made| made.lock().unwrap_or_else(|p| p.into_inner()).take());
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

    /// Whether its compile still runs: only a drawn frame takes the result, so
    /// a still view must keep drawing until then. Read from the compile, not
    /// from the last poll, so a pass that stops asking does not hold the view
    /// awake.
    pub(crate) fn compiling(&self) -> bool {
        matches!(&self.0, Making::Pending(compiling) if compiling.is_pending())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helio_core::compile;

    #[test]
    fn a_program_is_a_counted_compile_until_it_is_made() {
        let instance = wgpu::Instance::new(helio_core::wgpu_instance_descriptor().with_env());
        let Some((device, _queue)) =
            pollster::block_on(instance.request_adapter(&Default::default()))
                .ok()
                .and_then(|a| pollster::block_on(a.request_device(&Default::default())).ok())
        else {
            return;
        };
        let mut lazy = Lazy::<u32>::new();
        assert!(!lazy.compiling(), "never asked for");
        let started = compile::started();
        let (go, wait) = std::sync::mpsc::channel::<()>();
        let poll = |lazy: &mut Lazy<u32>, wait: Option<std::sync::mpsc::Receiver<()>>| {
            lazy.poll(&device, "a test program", "nothing", move |_| {
                wait.expect("made once").recv().expect("let go");
                1
            })
            .copied()
        };
        assert_eq!(poll(&mut lazy, Some(wait)), None);
        assert!(lazy.compiling());
        assert!(compile::started() > started, "who waits sees it asked for");
        assert!(compile::in_flight() > 0, "who waits sees it is not there");
        go.send(()).expect("the compile runs");
        while lazy.compiling() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(poll(&mut lazy, None), Some(1), "the next frame takes it");
    }
}
