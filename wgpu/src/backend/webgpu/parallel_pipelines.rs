//! Opt-in asynchronous WebGPU pipeline compilation.
//!
//! First use before completion compiles synchronously. A rejected request
//! normally retries synchronously to report the error through the device.
//! Optional pipelines can opt out of that retry.

use alloc::{rc::Rc, vec::Vec};
use core::cell::{Cell, RefCell};

use wasm_bindgen::{prelude::*, JsCast};

use super::webgpu_sys;

std::thread_local! {
    static ENABLED: Cell<bool> = const { Cell::new(false) };
    static PENDING: Cell<usize> = const { Cell::new(0) };
    static WAITING: RefCell<Vec<js_sys::Function>> = const { RefCell::new(Vec::new()) };
    static SERIAL: Cell<bool> = const { Cell::new(false) };
    static QUIET: Cell<bool> = const { Cell::new(false) };
    /// The answer the next pipeline asked for one at a time waits on.
    static LAST: RefCell<Option<js_sys::Promise>> = const { RefCell::new(None) };
}

/// Whether pipelines made from now on are asked for asynchronously. Off
/// unless switched on: a pipeline that is used as soon as it is made gains
/// nothing from it and is compiled twice.
pub fn set_enabled(enabled: bool) {
    ENABLED.with(|cell| cell.set(enabled));
}

/// Whether pipelines are being asked for asynchronously.
pub fn enabled() -> bool {
    ENABLED.with(Cell::get)
}

/// Ask for asynchronous pipelines one at a time, each once the last has its
/// answer, rather than all at once. For a browser that answers in batches.
pub fn set_serial(serial: bool) {
    SERIAL.with(|cell| cell.set(serial));
    LAST.with(|last| last.borrow_mut().take());
}

/// Whether a pipeline asked for from now on that the browser refuses is left
/// unmade and logged, rather than made the synchronous way so the refusal
/// reaches the device's errors. For a pipeline the picture can go without:
/// a refused one is never ready, and what it draws stays off.
pub fn set_quiet_refusals(quiet: bool) {
    QUIET.with(|cell| cell.set(quiet));
}

/// Whether asynchronous pipelines are asked for one at a time (`set_serial`).
pub fn serial() -> bool {
    SERIAL.with(Cell::get)
}

/// How many pipelines asked for asynchronously have no answer yet.
pub fn pending() -> usize {
    PENDING.with(Cell::get)
}

/// Settles once every pipeline asked for asynchronously so far has its
/// answer, filled or refused: at once if none is waiting.
pub fn settled() -> js_sys::Promise {
    if PENDING.with(Cell::get) == 0 {
        return js_sys::Promise::resolve(&JsValue::UNDEFINED);
    }
    js_sys::Promise::new(&mut |resolve, _reject| {
        WAITING.with(|waiting| waiting.borrow_mut().push(resolve))
    })
}

fn begin() {
    PENDING.with(|pending| pending.set(pending.get() + 1));
}

fn end() {
    let left = PENDING.with(|pending| {
        let left = pending.get().saturating_sub(1);
        pending.set(left);
        left
    });
    if left == 0 {
        for resolve in WAITING.with(|waiting| core::mem::take(&mut *waiting.borrow_mut())) {
            let _ = resolve.call0(&JsValue::UNDEFINED);
        }
    }
}

/// How a pipeline is made the synchronous way: what the backend did before.
pub(crate) trait MakeNow: Sized + Clone + JsCast {
    type Descriptor: Clone + AsRef<JsValue>;
    fn make_now(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> Self;
    fn ask(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> js_sys::Promise;
}

impl MakeNow for webgpu_sys::GpuRenderPipeline {
    type Descriptor = webgpu_sys::GpuRenderPipelineDescriptor;
    fn make_now(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> Self {
        device.create_render_pipeline(descriptor).unwrap()
    }
    fn ask(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> js_sys::Promise {
        device
            .create_render_pipeline_async(descriptor)
            .unchecked_into()
    }
}

impl MakeNow for webgpu_sys::GpuComputePipeline {
    type Descriptor = webgpu_sys::GpuComputePipelineDescriptor;
    fn make_now(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> Self {
        device.create_compute_pipeline(descriptor)
    }
    fn ask(device: &webgpu_sys::GpuDevice, descriptor: &Self::Descriptor) -> js_sys::Promise {
        device
            .create_compute_pipeline_async(descriptor)
            .unchecked_into()
    }
}

/// A pipeline the browser has made, or is making.
#[derive(Clone)]
pub(crate) struct PipelineSlot<P: MakeNow>(Rc<SlotInner<P>>);

struct SlotInner<P: MakeNow> {
    made: RefCell<Option<P>>,
    /// Settles once the browser has answered, for one asked for asynchronously.
    settled: Option<js_sys::Promise>,
    /// What it takes to make it now, until it is made.
    pending: RefCell<Option<(webgpu_sys::GpuDevice, P::Descriptor)>>,
}

impl<P: MakeNow> core::fmt::Debug for PipelineSlot<P> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("PipelineSlot")
            .field("made", &self.0.made.borrow().is_some())
            .finish()
    }
}

impl<P: MakeNow + 'static> PipelineSlot<P> {
    /// Made the synchronous way, or asked for while [`enabled`].
    pub(crate) fn new(device: &webgpu_sys::GpuDevice, descriptor: P::Descriptor) -> Self {
        if !enabled() {
            let made = P::make_now(device, &descriptor);
            return Self(Rc::new(SlotInner {
                made: RefCell::new(Some(made)),
                settled: None,
                pending: RefCell::new(None),
            }));
        }
        let quiet = QUIET.with(Cell::get);
        let mut answer: Option<js_sys::Function> = None;
        let settled = js_sys::Promise::new(&mut |resolve, _reject| answer = Some(resolve));
        let slot = Self(Rc::new(SlotInner {
            made: RefCell::new(None),
            settled: Some(settled.clone()),
            pending: RefCell::new(Some((device.clone(), descriptor))),
        }));
        begin();
        // One at a time: this one waits on the last one asked for, and the next on this.
        let before = if SERIAL.with(Cell::get) {
            LAST.with(|last| last.borrow_mut().replace(settled))
        } else {
            None
        };
        let asked_now = if before.is_none() { slot.ask() } else { None };
        let answered = slot.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let asked = match before {
                Some(previous) => {
                    let _ = wasm_bindgen_futures::JsFuture::from(previous).await;
                    answered.ask()
                }
                None => asked_now,
            };
            // None when a caller that could not wait made it the synchronous way meanwhile.
            if let Some(asked) = asked {
                match wasm_bindgen_futures::JsFuture::from(asked).await {
                    Ok(pipeline) => answered.fill(pipeline.unchecked_into()),
                    // Refused, and the picture can go without it: left unmade, so it is never ready.
                    Err(error) if quiet => {
                        let label = answered
                            .0
                            .pending
                            .borrow()
                            .as_ref()
                            .and_then(|(_, descriptor)| {
                                js_sys::Reflect::get(
                                    descriptor.as_ref(),
                                    &JsValue::from_str("label"),
                                )
                                .ok()
                            })
                            .and_then(|label| label.as_string())
                            .unwrap_or_default();
                        log::error!("the GPU refused a pipeline the picture can go without, which stays off: {label}: {error:?}");
                    }
                    // Refused: made now, so the refusal is reported where every other one is.
                    Err(_) => {
                        answered.get();
                    }
                }
            }
            if let Some(answer) = answer {
                let _ = answer.call0(&JsValue::UNDEFINED);
            }
            end();
        });
        slot
    }

    /// Whether the browser's pipeline is there to draw with: made the
    /// synchronous way, or asked for and answered.
    pub(crate) fn is_made(&self) -> bool {
        self.0.made.borrow().is_some()
    }

    /// Settles once the browser has answered: None for one made the synchronous way.
    pub(crate) fn settled(&self) -> Option<js_sys::Promise> {
        self.0.settled.clone()
    }

    /// Ask the browser for it, unless it has been made already.
    fn ask(&self) -> Option<js_sys::Promise> {
        if self.0.made.borrow().is_some() {
            return None;
        }
        self.0
            .pending
            .borrow()
            .as_ref()
            .map(|(device, descriptor)| P::ask(device, descriptor))
    }

    fn fill(&self, pipeline: P) {
        // Already made the synchronous way, by a caller who could not wait: that one stands.
        if self.0.made.borrow().is_some() {
            return;
        }
        *self.0.made.borrow_mut() = Some(pipeline);
        self.0.pending.borrow_mut().take();
    }

    /// The browser's pipeline, made the synchronous way now if it has not answered yet.
    pub(crate) fn get(&self) -> P {
        if let Some(made) = self.0.made.borrow().as_ref() {
            return made.clone();
        }
        let (device, descriptor) = self
            .0
            .pending
            .borrow_mut()
            .take()
            .expect("a pipeline slot that is neither made nor pending");
        let made = P::make_now(&device, &descriptor);
        *self.0.made.borrow_mut() = Some(made.clone());
        made
    }
}
