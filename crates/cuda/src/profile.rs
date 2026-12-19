//! Optional, bounded stream profiling. Never insert timing nodes into a graph.
use anyhow::Result;
use cudarc::driver::{result, sys::CUevent_flags, CudaEvent, CudaStream};
use iro_gpu::{Dtype, Op};
use std::{collections::HashMap, sync::Arc, time::Instant};

const CAPACITY: usize = 4096;

#[derive(Default, Clone, Copy)]
struct Calls {
    kernels: usize,
    blas: usize,
    copies: usize,
    copy_bytes: usize,
}

impl Calls {
    fn replay(&mut self, commands: Self) {
        self.kernels += commands.kernels;
        self.blas += commands.blas;
        self.copies += commands.copies;
        self.copy_bytes += commands.copy_bytes;
    }
}

#[derive(Default)]
struct Total {
    count: usize,
    gpu_ms: f64,
    cpu_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Label {
    op: &'static str,
    kernel: &'static str,
    shape: [usize; 3],
}

pub(super) enum Call {
    Kernel,
    Blas,
    D2d(usize),
    H2d(usize),
    D2h(usize),
    Replay,
}

struct Slot {
    begin: CudaEvent,
    end: CudaEvent,
    label: Label,
    cpu_ms: f64,
}

pub(super) struct Profile {
    stream: Arc<CudaStream>,
    shapes: bool,
    label: Label,
    calls: Calls,
    capturing: bool,
    graph: Calls,
    capture_ms: f64,
    captures: usize,
    replays: usize,
    slots: Vec<Slot>,
    used: usize,
    totals: HashMap<Label, Total>,
    pub allocations: usize,
    pub workspace: usize,
    pub syncs: usize,
    extra_syncs: usize,
    h2d: usize,
    d2h: usize,
}

impl Profile {
    pub fn open(stream: &Arc<CudaStream>) -> Option<Box<Self>> {
        let shapes = match std::env::var("IRO_CUDA_EVENTS").as_deref() {
            Ok("1") => false,
            Ok("shapes") => true,
            _ => return None,
        };
        Some(Box::new(Self {
            stream: stream.clone(),
            shapes,
            label: Label {
                op: "",
                kernel: "",
                shape: [0; 3],
            },
            calls: Calls::default(),
            capturing: false,
            graph: Calls::default(),
            capture_ms: 0.,
            captures: 0,
            replays: 0,
            slots: Vec::new(),
            used: 0,
            totals: HashMap::new(),
            allocations: 0,
            workspace: 0,
            syncs: 0,
            extra_syncs: 0,
            h2d: 0,
            d2h: 0,
        }))
    }

    pub fn capture(&mut self) -> Instant {
        self.capturing = true;
        self.graph = Calls::default();
        Instant::now()
    }

    pub fn captured(&mut self, start: Instant) {
        self.capture_ms += start.elapsed().as_secs_f64() * 1000.;
        self.capturing = false;
        self.captures += 1;
    }

    pub fn tag(&mut self, op: &'static str, shape: [usize; 3]) {
        self.label.op = op;
        if self.shapes {
            self.label.shape = shape;
        }
    }

    pub fn operation(&mut self, op: Op) {
        let (name, dims) = match op {
            Op::Modulate { rows, gated, .. } => {
                (if gated { "Gate" } else { "AdaLN" }, [rows, 1280, 0])
            }
            Op::Linear { m, n, k, dtype } => (
                match dtype {
                    Dtype::F32 => "Linear32",
                    Dtype::Bf16 => "Linear16",
                    Dtype::F16 => "LinearF16",
                },
                [m, n, k],
            ),
            Op::Attn {
                rows, keys, heads, ..
            } => ("Attention", [rows, keys, heads]),
            Op::Map { len, d, kind, .. } => (
                match kind {
                    0 => "Add",
                    1 => "Mul",
                    2 => "SiLU",
                    3 => "SwiGLU",
                    4 => "GeGLU",
                    5 => "SigmoidGate",
                    6 => "Tanh",
                    7 => "Snake",
                    8 => "MulAdd",
                    9 => "Shift",
                    10 => "Scale",
                    11 => "Round",
                    12 => "Softplus",
                    13 => "ExpClamp",
                    _ => "Map",
                },
                [len, d, 0],
            ),
            Op::Rope {
                rows, heads, rot, ..
            } => ("RoPE", [rows, heads, rot]),
            Op::Norm {
                rows,
                d,
                groups,
                layer,
            } => (
                if layer { "LayerNorm" } else { "RMSNorm" },
                [rows, d, groups],
            ),
            Op::Im2col {
                rows, channels, k, ..
            } => ("Im2col", [rows, channels, k]),
            Op::Col2im {
                rows, channels, k, ..
            } => ("Col2im", [rows, channels, k]),
            Op::Copy { len, .. } => ("Copy", [len, 0, 0]),
            Op::Pack { len } => ("Pack", [len, 0, 0]),
            Op::WeightNorm { rows, d } => ("WeightNorm", [rows, d, 0]),
            Op::Mean { rows, d } => ("Mean", [rows, d, 0]),
            Op::SpeakerMean { rows, d } => ("SpeakerMean", [rows, d, 0]),
            Op::Gather { rows, d } => ("Gather", [rows, d, 0]),
            Op::Slice {
                rows, stride, d, ..
            } => ("Slice", [rows, stride, d]),
            Op::Transpose { rows, d } => ("Transpose", [rows, d, 0]),
        };
        self.tag(name, dims);
    }

    pub fn begin(&mut self, kernel: &'static str, call: Call) -> Result<Option<Instant>> {
        let calls = if self.capturing {
            &mut self.graph
        } else {
            &mut self.calls
        };
        match call {
            Call::Kernel => calls.kernels += 1,
            Call::Blas => calls.blas += 1,
            Call::D2d(bytes) => {
                calls.copies += 1;
                calls.copy_bytes += bytes;
            }
            Call::Replay => {
                self.calls.replay(self.graph);
                self.replays += 1;
                self.tag("Graph", [0; 3]);
            }
            Call::H2d(bytes) => {
                self.h2d += bytes;
                self.tag("Upload", [bytes, 0, 0]);
            }
            Call::D2h(bytes) => {
                self.d2h += bytes;
                self.tag("Download", [bytes, 0, 0]);
            }
        }
        if self.capturing {
            return Ok(None);
        }
        if self.used == CAPACITY {
            self.stream.synchronize()?;
            self.extra_syncs += 1;
            self.collect()?;
        }
        self.label.kernel = kernel;
        if self.used == self.slots.len() {
            let event = || {
                self.stream
                    .context()
                    .new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))
            };
            self.slots.push(Slot {
                begin: event()?,
                end: event()?,
                label: self.label,
                cpu_ms: 0.,
            });
        }
        let slot = &mut self.slots[self.used];
        slot.label = self.label;
        slot.begin.record(&self.stream)?;
        Ok(Some(Instant::now()))
    }

    pub fn end(&mut self, start: Instant) -> Result<()> {
        let slot = &mut self.slots[self.used];
        slot.cpu_ms = start.elapsed().as_secs_f64() * 1000.;
        slot.end.record(&self.stream)?;
        self.used += 1;
        Ok(())
    }

    // Caller synchronized this stream. Unlike CudaEvent::elapsed_ms, this
    // does not issue two additional host synchronization calls per sample.
    pub fn collect(&mut self) -> Result<()> {
        for slot in &self.slots[..std::mem::take(&mut self.used)] {
            // Both completed events are owned by this slot on the same stream.
            let elapsed =
                unsafe { result::event::elapsed(slot.begin.cu_event(), slot.end.cu_event())? };
            let total = self.totals.entry(slot.label).or_default();
            total.count += 1;
            total.cpu_ms += slot.cpu_ms;
            total.gpu_ms += f64::from(elapsed);
        }
        Ok(())
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        if self.used != 0 {
            self.extra_syncs += 1;
            if let Err(err) = self
                .stream
                .synchronize()
                .map_err(anyhow::Error::from)
                .and_then(|_| self.collect())
            {
                eprintln!("CUDA_EVENTS incomplete: {err}");
                return;
            }
        }
        let mut totals = self.totals.iter().collect::<Vec<_>>();
        totals.sort_by(|(_, a), (_, b)| b.gpu_ms.total_cmp(&a.gpu_ms));
        eprintln!("CUDA_EVENTS,op,kernel,shape,count,gpu_ms,host_submit_ms");
        for (label, total) in totals {
            let [x, y, z] = label.shape;
            eprintln!(
                "CUDA_EVENTS,{},{},{x}x{y}x{z},{},{:.6},{:.6}",
                label.op, label.kernel, total.count, total.gpu_ms, total.cpu_ms
            );
        }
        eprintln!("CUDA_COUNTS kernels={} blas={} d2d_calls={} d2d_bytes={} h2d_bytes={} d2h_bytes={} allocs={} workspace_bytes={} stream_syncs={} profile_syncs={} captures={} capture_host_ms={:.6} replays={}",
            self.calls.kernels, self.calls.blas, self.calls.copies, self.calls.copy_bytes,
            self.h2d, self.d2h, self.allocations, self.workspace, self.syncs, self.extra_syncs,
            self.captures, self.capture_ms, self.replays);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_counts_only_executed_calls() {
        let graph = Calls {
            kernels: 4,
            blas: 2,
            copies: 3,
            copy_bytes: 512,
        };
        let mut executed = Calls {
            kernels: 8,
            ..Default::default()
        };
        for _ in 0..3 {
            executed.replay(graph);
        }
        assert_eq!(
            (
                executed.kernels,
                executed.blas,
                executed.copies,
                executed.copy_bytes
            ),
            (20, 6, 9, 1536)
        );
    }
}
