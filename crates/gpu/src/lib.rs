use anyhow::Result;
pub type Id = usize; // 0 means absent
/// Storage/compute precision of a mixed-precision matrix operand.
/// `F32` keeps both activations and weights in f32; `Bf16` and `F16`
/// store each matrix operand as two packed values per 32-bit word and
/// accumulate in f32. A backend must reject a dtype it cannot execute
/// rather than silently substituting another precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
}
impl Dtype {
    /// Matrix operands use two packed values per 32-bit word.
    pub const fn is_packed(self) -> bool {
        !matches!(self, Dtype::F32)
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Op {
    // a [rows,1280], b [72,1280] current modulation table. index = 3*j.
    // gated: round(a + round(c * b[index+2])), c has a's shape.
    // otherwise: round(a * b[index+1] + b[index]), c is absent.
    Modulate {
        rows: usize,
        index: usize,
        gated: bool,
    },
    // activations f32, linear W [n,k] packed in `dtype`. bias optional f32.
    // F32 reads f32 weights; Bf16/F16 read two mixed values per word.
    Linear {
        m: usize,
        n: usize,
        k: usize,
        dtype: Dtype,
    }, // x,w,bias -> y
    Pack {
        len: usize,
    }, // fp32 -> packed bf16
    Gather {
        rows: usize,
        d: usize,
    }, // f32 table, u32 ids
    Slice {
        rows: usize,
        stride: usize,
        start: usize,
        d: usize,
    }, // contiguous d per row
    Copy {
        src: usize,
        dst: usize,
        len: usize,
    }, // float offsets, partial output
    Norm {
        rows: usize,
        d: usize,
        groups: usize,
        layer: bool,
    }, // x,w: row width d, weight index i%(groups*d), eps=1e-5, layer=false RMS
    Rope {
        rows: usize,
        heads: usize,
        rot: usize,
        theta: f32,
        split: bool,
        start: f32,
        step: f32,
    }, // x [rows,heads,64] first rot heads, pos=start+i*step, split true ModernBERT
    Attn {
        rows: usize,
        keys: usize,
        heads: usize,
        window: usize,
    }, // q,k,v [T,H,64] window=0 all else abs(i-j)<=window
    Map {
        len: usize,
        d: usize,
        kind: u32,
        scale: f32,
    }, // see below
    Mean {
        rows: usize,
        d: usize,
    }, // x [rows,d] -> [d]
    /// Summary of one unpadded speaker sequence. Accumulate in FP32 and
    /// round both reductions before division, as in _prepend_masked_mean_token.
    SpeakerMean {
        rows: usize,
        d: usize,
    }, // bf16(bf16(sum_rows(x)) / bf16(rows))
    WeightNorm {
        rows: usize,
        d: usize,
    }, // v,g -> v*g/norm(v) per row
    Im2col {
        rows: usize,
        input: usize,
        channels: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    }, // x [input,C] -> [rows,C,k]
    Col2im {
        rows: usize,
        input: usize,
        channels: usize,
        k: usize,
        stride: usize,
        pad: usize,
    }, // x [input,C,k] -> [rows,C], sum over input for transpose conv
    Transpose {
        rows: usize,
        d: usize,
    }, // [rows,d] -> [d,rows]
}
// Map inputs a[i], b[i%d], c[i%d]. d=len for elementwise.
// 0 a+b*scale, 1 a*b, 2 silu(a), 3 silu(a)*b, 4 gelu_exact(a)*b,
// 5 a*sigmoid(b), 6 tanh(a), 7 a+sin(a*b)^2/(b+1e-9),
// 8 a*b+c, 9 a+scale, 10 a*scale, 11 round a to the active mixed dtype
// (bf16, or fp16 after set_fp16) then extend to float
// 12 softplus(a), 13 exp(clamp(a, -3, 3))
pub trait Backend {
    fn set_fp16(&mut self) -> Result<()> {
        anyhow::bail!("FP16 is unavailable on this backend")
    }
    fn mixed_dtype(&self) -> &'static str {
        "bf16"
    }
    /// Dtype passed to `Op::Linear` for packed model weights. Backends whose
    /// legacy mixed precision mode reuses its packed linear kernels may keep
    /// returning `Bf16`; the actual arithmetic then follows `mixed_dtype()`.
    fn linear_dtype(&self) -> Dtype {
        if self.mixed_dtype() == "fp16" {
            Dtype::F16
        } else {
            Dtype::Bf16
        }
    }
    // Same stream/command ordering as run(). Fills len f32 values with independent N(0,1).
    fn normal(&mut self, out: Id, len: usize, seed: u64, offset: u32) -> Result<()>;
    // t: rows FP32 values (already bf16 rounded if needed). out: rows x 512 FP32.
    fn timestep(&mut self, out: Id, t: Id, rows: usize) -> Result<()>;
    /// FP32 [rows,96] * [1,96,7] + bias, stride/dilation 1, zero pad 3.
    /// Return false before writing if the device has no specialized path.
    fn conv7_mono(&mut self, _out: Id, _x: Id, _w: Id, _b: Id, _rows: usize) -> Result<bool> {
        Ok(false)
    }
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn conv7(
        &mut self,
        out: Id,
        x: Id,
        w: Id,
        b: Id,
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    /// FP32 Snake -> dilated 7-tap convolution -> Snake -> pointwise convolution
    /// plus skip. Weights are [alpha0, w1, b1, alpha2, w3, b3]. Both scratch
    /// buffers are distinct [rows,channels]. Return false before any writes
    /// if the specialization cannot run.
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn residual7(
        &mut self,
        out: Id,
        temp: Id,
        x: Id,
        weights: [Id; 6],
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    fn driver_memory(&self) -> Option<(usize, usize)> {
        None
    }
    /// The backend can record a warm sampling step before the first replay.
    fn prefer_first_step_capture(&self) -> bool {
        false
    }
    fn graph_begin(&mut self) {}
    fn graph_abort(&mut self);
    fn graph_end(&mut self) -> Result<()> {
        Ok(())
    }
    fn graph_replay(&mut self) -> Result<bool> {
        Ok(false)
    }
    fn set_bf16(&mut self, _enabled: bool) {}
    fn linear_round_fused(&self) -> bool {
        false
    }
    fn alloc(&mut self, bytes: usize) -> Result<Id>;
    fn free(&mut self, id: Id) -> Result<()>;
    fn upload(&mut self, id: Id, data: &[u8]) -> Result<()> {
        self.upload_at(id, 0, data)
    }
    fn upload_at(&mut self, id: Id, offset: usize, data: &[u8]) -> Result<()>;
    fn prefer_modulate(&self) -> bool {
        true
    }
    fn prefer_compact_tail(&self) -> bool {
        false
    }
    fn prefer_residual7(&self) -> bool {
        false
    }
    /// True only if residual7 can use out as its temporary at this shape.
    /// Unsupported calls must return false before touching the input.
    fn reuse_residual7_output(&self, _rows: usize, _channels: usize) -> bool {
        false
    }
    fn prefer_packed_mlp(&self) -> bool {
        false
    }
    fn packed_mlp_min_rows(&self) -> usize {
        289
    }
    /// Maximum batch rows for the current packed MLP pipeline and workspace.
    fn packed_mlp_max_rows(&self) -> usize {
        3000
    }
    fn prefer_short_mlp(&self) -> bool {
        false
    }
    fn joint_attention_limit(&self) -> usize {
        usize::MAX
    }
    fn prefer_joint_attention(&self) -> bool {
        false
    }
    fn prefer_packed_attention(&self) -> bool {
        false
    }
    fn prefer_masked_attention(&self) -> bool {
        false
    }
    /// Request masked_attention with empty spans for the all-valid patch
    /// mask used by the speaker and continuation encoders.
    fn prefer_encoder_attention(&self) -> bool {
        false
    }
    /// Opt in only for the FP32 reference codec, never the decoder.
    fn prefer_encoder_linear(&self) -> bool {
        false
    }
    /// Compute x[m,k] @ weight[n,k]^T + bias[n] in FP32. Returning false
    /// keeps the regular GPU linear implementation for unsupported shapes.
    fn encoder_linear(
        &mut self,
        _out: Id,
        _x: Id,
        _weight: Id,
        _bias: Id,
        _shape: [usize; 3],
    ) -> Result<bool> {
        Ok(false)
    }
    /// SDPA over compact K/V with logical masked rows before each indicated
    /// compact key. Pairs are (offset, mask length), ordered and coalesced.
    #[allow(clippy::too_many_arguments)]
    fn masked_attention(
        &mut self,
        _out: Id,
        _q: Id,
        _k: Id,
        _v: Id,
        _rows: usize,
        _heads: usize,
        _keys: usize,
        _spans: &[(usize, usize)],
    ) -> Result<bool> {
        Ok(false)
    }
    /// Packed BF16 wq/wk/wv/gate, followed by rounded FP32 q_norm/k_norm.
    /// Each branch has rows / branches.len() queries and ordered (K,V,len)
    /// pairs. Restart RoPE at start per branch. Return the rounded gated
    /// attention before the output projection, or false if unsupported.
    #[allow(clippy::too_many_arguments)]
    fn packed_attention(
        &mut self,
        _out: Id,
        _x: Id,
        _weights: [Id; 6],
        _branches: &[Vec<(Id, Id, usize)>],
        _rows: usize,
        _start: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    fn prefer_packed_adaln(&self) -> bool {
        false
    }
    /// RMSNorm with unit gain, followed by packed shift/scale at vector index.
    /// Input and output are [rows,1280]. Preserve intermediate rounding.
    fn packed_adaln(
        &mut self,
        _out: Id,
        _x: Id,
        _table: Id,
        _rows: usize,
        _index: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    /// BF16 gate, up and down projections [w1, w3, w2] for a 1280-wide input.
    /// The intermediate width is 3680. The result is BF16 rounded in FP32 storage.
    /// Optional 16x16 BF16 weight layout for bias-free [n,1280] projections.
    fn prefer_tiled_weight(&self, _m: usize, _n: usize) -> bool {
        false
    }
    fn pack_tiled_weight(&mut self, _out: Id, _src: Id, _n: usize) -> Result<()> {
        anyhow::bail!("unsupported tiled weight")
    }
    fn tiled_projection(&mut self, _out: Id, _x: Id, _weight: Id, _m: usize) -> Result<bool> {
        Ok(false)
    }
    /// Only gate and up use tiles. Down stays row-major.
    fn tiled_mlp(&mut self, _out: Id, _x: Id, _weights: [Id; 3], _rows: usize) -> Result<bool> {
        Ok(false)
    }
    fn packed_mlp(&mut self, _out: Id, _x: Id, _weights: [Id; 3], _rows: usize) -> Result<bool> {
        Ok(false)
    }
    /// One CFG branch. Read normalized Q/K and projected V at row_offset,
    /// rotate the first ten heads starting at position start, then append
    /// the ordered (K, V, rows) pairs. Write only this branch of out.
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn joint_attention(
        &mut self,
        out: Id,
        q: Id,
        k: Id,
        v: Id,
        ctx: &[(Id, Id, usize)],
        rows: usize,
        row_offset: usize,
        start: usize,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Supports grouping consecutive RF modulation rows with the same reduction.
    fn group_modulations(&self) -> bool {
        false
    }
    fn modulation_gemv(&mut self, _op: Op, _buffers: [Id; 4]) -> Result<()> {
        anyhow::bail!("batched modulation GEMV unsupported")
    }
    /// Match scalar rounding and projection batch sizes to the reference
    /// when the backend selects a compatible BF16 kernel configuration.
    fn reference_schedule(&self) -> bool {
        false
    }
    /// Support must include device capability and driver overrides.
    fn supports_decoder_tf32(&self) -> bool {
        false
    }
    fn fixed_fp16_window(&self) -> bool {
        false
    }
    /// True after the backend has successfully prepared the mixed decoder.
    fn decoder_fp16_ready(&self) -> bool {
        false
    }
    fn set_decoder_fp16(&mut self, enabled: bool) -> Result<()> {
        anyhow::ensure!(!enabled, "FP16 VAE unavailable on this backend");
        Ok(())
    }
    fn set_decoder_tf32_scope(&mut self, _scope: &'static str) -> Result<()> {
        anyhow::bail!("TF32 decoder is not supported on this backend")
    }
    fn decoder_tf32_scope(&self) -> &'static str {
        "off"
    }
    /// Change only the decoder's eligible FP32 matrix multiplications.
    /// Implementations must not change stored data or the RF math mode.
    fn set_decoder_tf32(&mut self, enabled: bool) -> Result<()> {
        anyhow::ensure!(!enabled, "TF32 decoder is not supported on this backend");
        Ok(())
    }
    fn decoder_tf32(&self) -> bool {
        false
    }
    fn max_buffer_bytes(&self) -> usize {
        usize::MAX
    }
    fn download(&mut self, id: Id, data: &mut [u8]) -> Result<()>;
    fn run(&mut self, op: Op, out: Id, a: Id, b: Id, c: Id) -> Result<()>;
    fn sync(&mut self) -> Result<()>;
}
