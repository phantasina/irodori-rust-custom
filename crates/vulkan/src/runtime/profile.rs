//! Diagnostic-only GPU timestamps. Read after the usual submit fence, never
//! overwrite slots in the same batch. Secondary command buffers keep their
//! original scheduling. Optional node timestamps partition the replay interval.
use super::{Grid, Vulkan, BATCH};
use anyhow::{ensure, Result};
use ash::{vk, Device};
use std::{collections::BTreeMap, time::Duration};

#[derive(Default)]
pub(super) struct Profile {
    pub nodes: bool,
    node_totals: BTreeMap<String, (u64, f64)>,
    pool: vk::QueryPool,
    mask: u64,
    period: f64,
    shapes: bool,
    pub serial: bool,
    labels: Vec<String>,
    totals: BTreeMap<String, (u64, f64)>,
    submits: usize,
    timing_barriers: usize,
    pub dispatches: usize,
    pub barriers: usize,
    pub sets: usize,
    pub h2d: u64,
    pub d2h: u64,
    pub copy: u64,
    pub captures: usize,
    pub replays: usize,
    pub record_time: Duration,
}
pub(super) fn copy_bytes(g: &Grid) -> u64 {
    if g.shader == 0 && g.constants[0] == 4 {
        4 * g.constants[1] as u64
    } else {
        0
    }
}

pub(super) fn label(grid: &Grid, shapes: bool) -> String {
    let p = grid.constants;
    let name = match grid.shader {
        0 if p[0] == 0 => [
            "add",
            "mul",
            "silu",
            "swiglu",
            "geglu",
            "sigmoid_gate",
            "tanh",
            "snake",
            "affine",
            "shift",
            "scale",
            "round",
            "softplus",
            "exp",
        ][p[3] as usize],
        0 if p[0] == 6 && p[4] != 0 => "speaker_mean",
        0 => [
            "map",
            "pack",
            "gather",
            "slice",
            "copy",
            "rope",
            "mean",
            "im2col",
            "col2im",
            "transpose",
            "normal",
            "timestep",
            "modulate",
            "pack_branch",
            "pack_residual",
        ][p[0] as usize],
        1 => ["rmsnorm", "layernorm", "weightnorm"][p[3] as usize],
        2 if p[3] != 0 => "gemm_packed",
        2 => "gemm_fp32",
        crate::dispatch::GEMM_F16 => "gemm_f16",
        crate::dispatch::GEMV_F16 => "gemv_f16",
        crate::dispatch::GEMM_F16_DOT2 => "gemm_f16_dot2",
        3 => "attention",
        crate::dispatch::GEMV if p[8] != 0 => "modulation_gemv",
        crate::dispatch::GEMV => "gemv",
        5 => "conv7",
        6 => "attention_sg",
        crate::dispatch::NORM64 => "norm64",
        crate::dispatch::FMA_MLP => "fma_mlp",
        crate::dispatch::EFFICIENT => "sdpa_mma",
        crate::dispatch::MONO => "mono7",
        crate::dispatch::CONV96 => "conv96",
        crate::dispatch::LAYER768 => "layer768",
        crate::dispatch::RMS1280 if p[1] == 512 => "rms512",
        crate::dispatch::RMS1280 => "rms1280",
        crate::dispatch::RES7 => "residual7",
        crate::dispatch::RES1 => "residual1",
        crate::dispatch::ATTN_KV => "attn_kv",
        crate::dispatch::PACK_KV => "pack_kv",
        crate::dispatch::TILED_PROJ => "tiled_proj",
        crate::dispatch::TILED_GATE => "tiled_gate",
        crate::dispatch::SHORT_PROJ => "short_proj",
        crate::dispatch::SHORT_GATE => "short_gate",
        crate::dispatch::SHORT_DOWN => "short_down",
        crate::dispatch::MLP_GATE => "mlp_gate",
        crate::dispatch::MLP_DOWN => "mlp_down",
        crate::dispatch::VAE_PACK => "vae_pack",
        crate::dispatch::VAE7 => "vae7",
        crate::dispatch::VAE_RES7 => "vae_res7",
        crate::dispatch::VAE_LINEAR => "vae_linear",
        crate::dispatch::VAE_RES1 => "vae_res1",
        crate::dispatch::CONV_PACK => "conv_pack",
        crate::dispatch::CONV_XE => "conv_xe",
        crate::dispatch::RF_PACK => "rf_pack",
        crate::dispatch::ATTN_XE => "attention_xe",
        crate::dispatch::RF_K8 => "rf_k8",
        crate::dispatch::RF_TILED => "rf_tiled",
        crate::dispatch::PACK_ROWS => "pack_rows",
        crate::dispatch::PROJECTION => "projection",
        crate::dispatch::JOINT => "sdpa_branch",
        crate::dispatch::ADALN => "adaln",
        crate::dispatch::ADALN_PACK => "adaln_pack",
        crate::dispatch::SPLIT6 => "short_split",
        crate::dispatch::UP96 => "up96",
        crate::dispatch::MASKED => "sdpa_masked",
        crate::dispatch::ENCODER_K16 => "sdpa_encoder_k16",
        crate::dispatch::PREFIX => "prefix_mma",
        crate::dispatch::ATTN_INPUT => "attn_input",
        crate::dispatch::ATTN_PROJ => "attn_proj",
        crate::dispatch::ATTN_NORM => "attn_norm",
        crate::dispatch::ATTN_GATE => "attn_gate",
        i if i == crate::dispatch::SHADERS.len() => "mma",
        i if i == crate::dispatch::SHADERS.len() + 1 => "mma16",
        _ => "other",
    };
    if !shapes {
        return name.into();
    }
    match grid.shader {
        0 if matches!(p[0], 0 | 3 | 5 | 7 | 8) => format!("{name}_{}x{}", p[1], p[2]),
        0 => format!("{name}_{}", p[1]),
        _ => format!("{name}_{}x{}x{}", p[0], p[1], p[2]),
    }
}

impl Profile {
    pub unsafe fn new(gpu: &Vulkan) -> Result<Option<Self>> {
        let mode = std::env::var("IRO_VULKAN_TIMESTAMPS");
        let (shapes, serial) = match mode.as_deref() {
            Ok("1") => (false, false),
            Ok("shape") => (true, false),
            Ok("serial" | "nodes") => (true, true),
            _ => return Ok(None),
        };
        let bits = gpu.adapter.timestamp_bits;
        let period = f64::from(gpu.adapter.props.limits.timestamp_period);
        ensure!(
            (1..=64).contains(&bits) && period > 0.0,
            "Vulkan queue timestamps unavailable"
        );
        let pool = gpu.dev.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count((2 * BATCH) as u32),
            None,
        )?;
        Ok(Some(Self {
            nodes: mode.as_deref() == Ok("nodes"),
            pool,
            shapes,
            serial,
            mask: u64::MAX >> (64 - bits),
            period,
            ..Default::default()
        }))
    }
    // Serial recording reserves pair zero for the primary, which resets
    // the whole pool before executing the secondary command buffer.
    pub unsafe fn boundary(&self, d: &Device, cmd: vk::CommandBuffer, index: usize) {
        Self::visibility(d, cmd);
        d.cmd_write_timestamp(
            cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            self.pool,
            2 + index as u32,
        );
        Self::visibility(d, cmd);
    }
    pub unsafe fn collect_nodes(&mut self, d: &Device, names: &[String]) -> Result<()> {
        let mut ticks = vec![0u64; names.len() + 1];
        d.get_query_pool_results(
            self.pool,
            2,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
        for (name, pair) in names.iter().zip(ticks.windows(2)) {
            let ns = (pair[1].wrapping_sub(pair[0]) & self.mask) as f64 * self.period;
            let total = self.node_totals.entry(name.clone()).or_default();
            total.0 += 1;
            total.1 += ns;
        }
        Ok(())
    }
    pub unsafe fn begin(&mut self, d: &Device, cmd: vk::CommandBuffer) {
        if self.labels.is_empty() {
            d.cmd_reset_query_pool(cmd, self.pool, 0, (2 * BATCH) as u32);
        }
        d.cmd_write_timestamp(
            cmd,
            if self.serial {
                vk::PipelineStageFlags::TOP_OF_PIPE
            } else {
                vk::PipelineStageFlags::BOTTOM_OF_PIPE
            },
            self.pool,
            (self.labels.len() * 2) as u32,
        );
        self.barriers += 1;
        self.isolate(d, cmd);
    }
    // Include visibility of writes before recording the completion timestamp.
    // Empty execution dependencies alone can leave a kernel's completion cost
    // attributed to the following dispatch on asynchronous compute queues.
    unsafe fn visibility(d: &Device, cmd: vk::CommandBuffer) {
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ)],
            &[],
            &[],
        );
    }
    unsafe fn isolate(&mut self, d: &Device, cmd: vk::CommandBuffer) {
        Self::visibility(d, cmd);
        self.timing_barriers += 1;
    }
    pub unsafe fn end(&mut self, d: &Device, cmd: vk::CommandBuffer, name: String) {
        self.isolate(d, cmd);
        d.cmd_write_timestamp(
            cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            self.pool,
            (self.labels.len() * 2 + 1) as u32,
        );
        self.labels.push(name);
    }
    pub unsafe fn dispatched(&mut self, d: &Device, cmd: vk::CommandBuffer, grid: &Grid) {
        self.dispatches += 1;
        self.sets += 1;
        self.copy += copy_bytes(grid);
        self.end(d, cmd, label(grid, self.shapes));
    }
    pub unsafe fn collect(&mut self, d: &Device, count: usize) -> Result<()> {
        ensure!(
            self.labels.len() == count,
            "Vulkan timestamp accounting mismatch"
        );
        let mut ticks = vec![0u64; count * 2];
        d.get_query_pool_results(
            self.pool,
            0,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
        for (name, pair) in self.labels.drain(..).zip(ticks.as_chunks::<2>().0) {
            let ns = (pair[1].wrapping_sub(pair[0]) & self.mask) as f64 * self.period;
            let total = self.totals.entry(name).or_default();
            total.0 += 1;
            total.1 += ns;
        }
        self.submits += 1;
        Ok(())
    }
    pub unsafe fn finish(self, gpu: &Vulkan) {
        gpu.dev.destroy_query_pool(self.pool, None);
        let a = &gpu.arena;
        eprintln!(
            "vk_workspace packed_bytes={} residual_bytes={}",
            gpu.mlp_scratch
                .and_then(|id| gpu.arena.view(id).ok())
                .map_or(0, |v| v.range),
            gpu.residual_scratch
                .and_then(|id| gpu.arena.view(id).ok())
                .map_or(0, |v| v.range)
        );
        eprintln!(
            "vk_timing serial={} extra_memory_barriers={}",
            self.serial, self.timing_barriers
        );
        eprintln!("vk_profile submits={} fence_waits={} dispatches={} barriers={} descriptor_updates={} captures={} capture_cpu_ms={:.6} replays={} h2d_bytes={} d2h_bytes={} copy_bytes={} page_allocations={} page_peak_bytes={} staging_bytes={} pending={} failed={}", self.submits,self.submits,self.dispatches,self.barriers,self.sets,self.captures,self.record_time.as_secs_f64()*1e3,self.replays,self.h2d,self.d2h,self.copy,a.allocations,a.peak,gpu.staging.as_ref().map_or(0,|b| b.allocated),self.labels.len(),gpu.failed);
        for (name, (count, ns)) in self.node_totals {
            eprintln!(
                "vk_node {name} count={count} total_ms={:.6} mean_us={:.3}",
                ns * 1e-6,
                ns * 1e-3 / count as f64
            );
        }
        let mut rows: Vec<_> = self.totals.into_iter().collect();
        rows.sort_by(|(_, (_, a)), (_, (_, b))| b.total_cmp(a));
        for (name, (count, total)) in rows {
            eprintln!(
                "vk_op {name} count={count} total_ms={:.6} mean_us={:.3}",
                total * 1e-6,
                total * 1e-3 / count as f64
            );
        }
    }
}
