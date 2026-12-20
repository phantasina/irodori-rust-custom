use anyhow::{ensure, Result};
use iro_gpu::{Dtype, Op};

pub const ELEMENT: usize = 0;
pub const NORM: usize = 1;
pub const GEMV: usize = 4;
pub const SHUFFLE: usize = 6;
pub const NORM64: usize = 7;
pub const FMA_MLP: usize = 8;
pub const EFFICIENT: usize = 9;
pub const MONO: usize = 10;
pub const CONV96: usize = 11;
pub const LAYER768: usize = 12;
pub const RMS1280: usize = 13;
pub const RES7: usize = 14;
pub const RES1: usize = 15;
pub const MLP_GATE: usize = 16;
pub const MLP_DOWN: usize = 17;
pub const PACK_ROWS: usize = 18;
pub const PROJECTION: usize = 19;
pub const JOINT: usize = 20;
pub const ADALN: usize = 21;
pub const UP96: usize = 22;
pub const MASKED: usize = 23;
pub const PREFIX: usize = 24;
pub const ATTN_INPUT: usize = 25;
pub const ATTN_PROJ: usize = 26;
pub const ATTN_NORM: usize = 27;
pub const ATTN_GATE: usize = 28;
pub const ENCODER_K16: usize = 29;
pub const SHORT_PROJ: usize = 30;
pub const SHORT_GATE: usize = 31;
pub const SHORT_DOWN: usize = 32;
pub const VAE7: usize = 33;
pub const VAE_RES7: usize = 34;
pub const VAE_LINEAR: usize = 35;
pub const VAE_RES1: usize = 36;
pub const VAE_PACK: usize = 37;
pub const RF_PACK: usize = 38;
pub const RF_TILED: usize = 39;
pub const CONV_PACK: usize = 40;
pub const CONV_XE: usize = 41;
pub const ATTN_XE: usize = 42;
pub const RF_K8: usize = 43;
pub const ADALN_PACK: usize = 44;
pub const SPLIT6: usize = 45;
pub const TILED_PROJ: usize = 46;
pub const TILED_GATE: usize = 47;
pub const PACK_KV: usize = 48;
pub const ATTN_KV: usize = 49;
pub const GEMM_F16: usize = 50;
pub const GEMV_F16: usize = 51;
pub const GEMM_F16_DOT2: usize = 52;
pub const SHADERS: [&[u8]; 53] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/element.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/norm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemv.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv7.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_sg.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/norm64.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/fma_mlp.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mono.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv96.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/layer768.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/norm1280.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv96.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/residual1.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mlp_gate.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mlp_down.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/pack_rows.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mlp_down.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/adaln.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/residual1.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/mma16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/pack_rows.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_proj.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_norm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/vae7.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/vae7.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/vae_linear.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/vae_linear.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/vae_pack.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/rf_pack.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/rf_tiled.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv_pack.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv_xe.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_xe.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/rf_k8.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/adaln_pack.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short_split.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/short.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/pack_kv.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_mma.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemv_f16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f16_dot2.spv")),
];
pub struct Grid {
    pub shader: usize,
    pub groups: [u32; 3],
    pub constants: [u32; 12],
}

fn split(n: usize) -> [usize; 2] {
    let y = n.div_ceil(65535).max(1);
    [n.div_ceil(y), y]
}

// Measured cuBLASLt OUTPUT_TYPE reductions for the three DiT projection
// shapes (SM120). The 3680-wide reduction aligns to 8 elements even
// though the logged stage width is 32. Check other sizes independently.
pub fn dit_interval(m: usize, n: usize, k: usize) -> usize {
    let splits = match (m, n, k) {
        (65..=96, 3680, 1280) => 2,
        (97..=128, 1280, 3680) => 6,
        (129..=160, 1280, 3680) => 4,
        (161..=256, 1280, 1280 | 3680) => 3,
        (257..=288, 1280, 1280 | 3680) => 2,
        _ => return 0,
    };
    k.div_ceil(splits)
        .next_multiple_of(if k == 3680 { 8 } else { 32 })
}

// Only six-way down projections showed a consistent benefit. Preserve
// the original short shader for the three- and four-part reductions.
pub fn parallel_down(rows: usize) -> bool {
    let interval = dit_interval(rows, 1280, 3680);
    interval != 0 && 3680usize.div_ceil(interval) == 6
}

#[test]
fn short_split_boundaries() {
    for rows in 16..=288 {
        assert_eq!(parallel_down(rows), (97..=128).contains(&rows));
    }
}

pub fn text_interval(m: usize, n: usize, k: usize) -> usize {
    match (m, n, k) {
        // 9 requested splits yield 8 nonempty 384-element partials.
        (2..=16, 768, 3072) => 384,
        (17..=29, 768, 3072) => 1536,
        (30..=128, 768, 3072) => 640,
        (129..=160, 768, 3072) => 1024,
        _ => 0,
    }
}

// The shader indices are 32-bit. Check products before any shape is
// flattened, including the products used solely for bounds checks.
fn elements(dims: &[usize]) -> Result<usize> {
    let mut len = 1usize;
    for &d in dims {
        ensure!(
            d > 0 && d <= u32::MAX as usize / len,
            "invalid Vulkan shape {dims:?}"
        );
        len *= d;
    }
    Ok(len)
}

impl Grid {
    pub fn specialize_prefix(&mut self) -> bool {
        let [m, n, k, mixed, bias, ..] = self.constants;
        if self.shader != 2 || mixed != 1 || bias != 0 {
            return false;
        }
        self.constants[7] = match (m, n, k) {
            (2..=160, 1996, 768) => 0,
            // OUTPUT_TYPE split counts 8, 5 and 3, rounded up to a K16
            // boundary. Checked against probe_dit.py --prefix captures.
            (2..=16, 768, 1996) => 256,
            (17..=128, 768, 1996) => 400,
            (129..=160, 768, 1996) => 672,
            _ => return false,
        };
        self.shader = PREFIX;
        self.groups = [n.div_ceil(16), m.div_ceil(16), 1];
        true
    }
    // Slots 4..10 carry (compact offset, omitted rows) in 16-bit halves.
    // Slot 10 remains zero for graph alias analysis.
    pub fn masked(&mut self, spans: &[(usize, usize)]) -> bool {
        let keys = self.constants[1] as usize;
        if spans.is_empty() || spans.len() > 6 || keys > 65535 {
            return false;
        }
        let mut prev = 0;
        let mut padded = keys;
        for (i, &(pos, len)) in spans.iter().enumerate() {
            if pos < prev || pos > keys || len == 0 || len > 65535 - padded {
                return false;
            }
            self.constants[4 + i] = ((pos as u32) << 16) | len as u32;
            padded += len;
            prev = pos;
        }
        self.shader = MASKED;
        self.groups[0] = self.constants[0].div_ceil(64);
        self.constants[1] = padded as u32;
        self.constants[11] = spans.len() as u32;
        true
    }
    pub fn specialize_vae_linear(&mut self) -> bool {
        let [_, n, k, mixed, ..] = self.constants;
        // Keep quantizer and waveform projections on the strict path.
        if self.shader == UP96
            || (self.shader == 2
                && mixed == 0
                && ((n, k) == (1536, 7168) || (n == k && matches!(n, 96 | 192 | 384 | 768))))
        {
            self.vae(VAE_LINEAR);
            return true;
        }
        false
    }
    pub fn vae(&mut self, shader: usize) {
        let [m, n, ..] = self.constants;
        let [y, z] = split(m.div_ceil(64) as usize);
        debug_assert!(n.is_multiple_of(96));
        let tile = if matches!(shader, VAE7 | VAE_RES7) {
            96
        } else {
            64
        };
        self.groups = [n.div_ceil(tile), y as u32, z as u32];
        self.shader = shader;
    }
    pub fn specialize_upsample(&mut self) {
        let [m, n, k, mixed, bias, ..] = self.constants;
        if self.shader == 2
            && mixed == 0
            && bias == 0
            && matches!(
                (n, k),
                (18432, 1536) | (7680, 768) | (3072, 384) | (384, 192)
            )
        {
            self.shader = UP96;
            let [y, z] = split((m as usize).div_ceil(64));
            self.groups = [n / 96, y as u32, z as u32];
        }
    }
    // Preserve left-to-right FP32 FMA and the original bias/rounding boundary.
    // Restrict vector loads to complete K tiles and the measured RF shapes.
    pub fn tiled_rf(&self) -> Option<(Self, Self)> {
        let [m, n, k, packed, _, _, pre_bias, _, _, fp16, ..] = self.constants;
        if self.shader != 2
            || packed != 1
            || fp16 != 0
            || pre_bias != 0
            || !(16..=3000).contains(&m)
            || !matches!((n, k), (1280, 1280) | (3680, 1280) | (1280, 3680))
        {
            return None;
        }
        let pack = Self {
            shader: RF_PACK,
            groups: [k / 32, m.div_ceil(64) * 4, 1],
            constants: self.constants,
        };
        let projection = Self {
            shader: RF_TILED,
            groups: [n / 32, m.div_ceil(64), 1],
            constants: self.constants,
        };
        Some((pack, projection))
    }
    pub fn specialize_mlp(&mut self, wide: bool) {
        if let [m, 3680, 1280, 1, ..] = self.constants {
            let rows = m.div_ceil(64);
            if self.shader == 2 && self.constants[9] == 0 && rows <= 65535 {
                self.shader = FMA_MLP;
                self.groups = [3680u32.div_ceil(if wide { 128 } else { 64 }), rows, 1];
            }
        }
    }
    pub fn mono(rows: usize) -> Result<Self> {
        let [x, y] = split(rows.div_ceil(4));
        Self::new(MONO, [x, y, 1], &[rows, 96, 7])
    }
    pub fn conv7(rows: usize, c: usize, d: usize, wide: bool) -> Result<Self> {
        if wide {
            ensure!(c.is_multiple_of(96), "conv96 requires whole tiles");
            let [y, z] = split(rows.div_ceil(64));
            return Self::new(CONV96, [c / 96, y, z], &[rows, c, d]);
        }
        let [y, z] = split(rows.div_ceil(32));
        Self::new(5, [c.div_ceil(64), y, z], &[rows, c, d])
    }
    fn new(shader: usize, [x, y, z]: [usize; 3], params: &[usize]) -> Result<Self> {
        ensure!(
            [x, y, z].iter().all(|&n| (1..=65535).contains(&n)),
            "unsupported Vulkan dispatch size {x}x{y}x{z}"
        );
        let mut constants = [0; 12];
        for (dst, &v) in constants.iter_mut().zip(params) {
            *dst = v.try_into()?;
        }
        Ok(Self {
            shader,
            groups: [x as u32, y as u32, z as u32],
            constants,
        })
    }
    pub fn element(p: &[usize]) -> Result<Self> {
        let [x, y] = split(p[1].div_ceil(128));
        Self::new(ELEMENT, [x, y, 1], p)
    }
    fn norm(p: &[usize]) -> Result<Self> {
        let [x, y] = split(p[0]);
        Self::new(NORM, [x, y, 1], p)
    }
    pub fn for_op(op: Op, bytes: [usize; 4]) -> Result<Self> {
        use Op::*;
        let [out, a, b, c] = bytes;
        let f = |v: f32| v.to_bits() as usize;
        let check = |o: usize, x: usize, y: usize, z: usize| -> Result<()> {
            ensure!(
                o <= out / 4 && x <= a / 4 && y <= b / 4 && z <= c / 4,
                "undersized Vulkan buffer {bytes:?} for {op:?}"
            );
            Ok(())
        };
        match op {
            Modulate { rows, index, gated } => {
                ensure!(
                    index < 72 && index.is_multiple_of(3),
                    "invalid modulation index"
                );
                let len = elements(&[rows, 1280])?;
                check(len, len, 72 * 1280, if gated { len } else { 0 })?;
                Self::element(&[12, len, index * 1280, gated as usize])
            }
            Linear { m, n, k, dtype } => {
                let weights = elements(&[k, n])?;
                check(
                    elements(&[m, n])?,
                    elements(&[m, k])?,
                    if dtype.is_packed() {
                        weights.div_ceil(2)
                    } else {
                        weights
                    },
                    if c > 0 { n } else { 0 },
                )?;
                let fp16 = (dtype == Dtype::F16) as usize;
                if n == 1 || m == 1 {
                    let [x, y] = split(m.max(n).div_ceil(4));
                    return Self::new(
                        GEMV,
                        [x, y, 1],
                        &[
                            m,
                            n,
                            k,
                            dtype.is_packed() as usize,
                            (c > 0) as usize,
                            0,
                            0,
                            0,
                            0,
                            fp16,
                        ],
                    );
                }
                let [y, z] = split(m.div_ceil(32));
                Self::new(
                    2,
                    [n.div_ceil(64), y, z],
                    &[
                        m,
                        n,
                        k,
                        dtype.is_packed() as usize,
                        (c > 0) as usize,
                        0,
                        0,
                        0,
                        0,
                        fp16,
                    ],
                )
            }
            Attn {
                rows,
                keys,
                heads,
                window,
            } => {
                let q = elements(&[rows, heads, 64])?;
                let kv = elements(&[keys, heads, 64])?;
                check(q, q, kv, kv)?;
                Self::new(
                    3,
                    [rows.div_ceil(16), heads, 1],
                    &[rows, keys, heads, window],
                )
            }
            Norm {
                rows,
                d,
                groups,
                layer,
            } => {
                ensure!(groups > 0 && d > 0, "invalid norm");
                let len = elements(&[rows, d])?;
                check(len, len, if b > 0 { elements(&[groups, d])? } else { 0 }, 0)?;
                Self::norm(&[rows, d, groups, layer as usize, (b > 0) as usize])
            }
            WeightNorm { rows, d } => {
                let len = elements(&[rows, d])?;
                check(len, len, rows, 0)?;
                Self::norm(&[rows, d, 1, 2])
            }
            Map {
                len,
                d,
                kind,
                scale,
            } => {
                ensure!(d > 0 && kind <= 13, "invalid map");
                check(
                    len,
                    len,
                    if matches!(kind, 0 | 1 | 3 | 4 | 5 | 7 | 8) {
                        d
                    } else {
                        0
                    },
                    if kind == 8 { d } else { 0 },
                )?;
                Self::element(&[0, len, d, kind as usize, f(scale)])
            }
            Pack { len } => {
                check(len.div_ceil(2), len, 0, 0)?;
                Self::element(&[1, len.div_ceil(2), len])
            }
            Gather { rows, d } => {
                check(elements(&[rows, d])?, d, rows, 0)?;
                Self::element(&[2, rows * d, d])
            }
            Slice {
                rows,
                stride,
                start,
                d,
            } => {
                let len = elements(&[rows, d])?;
                let input = elements(&[rows, stride])?;
                ensure!(start <= stride && d <= stride - start, "invalid slice");
                check(len, input - stride + start + d, 0, 0)?;
                Self::element(&[3, rows * d, d, stride, start])
            }
            Copy { src, dst, len } => {
                check(dst.saturating_add(len), src.saturating_add(len), 0, 0)?;
                Self::element(&[4, len, src, dst])
            }
            Rope {
                rows,
                heads,
                rot,
                theta,
                split,
                start,
                step,
            } => {
                let len = elements(&[rows, heads, 64])?;
                check(len, len, 0, 0)?;
                Self::element(&[
                    5,
                    rows * heads * 32,
                    heads,
                    rot,
                    f(theta),
                    split as usize,
                    f(start),
                    f(step),
                ])
            }
            Mean { rows, d } | SpeakerMean { rows, d } => {
                check(d, elements(&[rows, d])?, 0, 0)?;
                Self::element(&[6, d, d, rows, matches!(op, SpeakerMean { .. }) as usize])
            }
            Im2col {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
                dilation,
            } => {
                check(
                    elements(&[rows, channels, k])?,
                    elements(&[input, channels])?,
                    0,
                    0,
                )?;
                Self::element(&[
                    7,
                    rows * channels * k,
                    channels,
                    input,
                    k,
                    stride,
                    pad,
                    dilation,
                ])
            }
            Col2im {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
            } => {
                ensure!(stride > 0 && stride <= i32::MAX as usize, "invalid stride");
                check(
                    elements(&[rows, channels])?,
                    elements(&[input, channels, k])?,
                    0,
                    0,
                )?;
                Self::element(&[8, rows * channels, channels, input, k, stride, pad])
            }
            Transpose { rows, d } => {
                let len = elements(&[rows, d])?;
                check(len, len, 0, 0)?;
                Self::element(&[9, rows * d, d, rows])
            }
        }
    }
}

#[test]
fn modulation_bounds() {
    let op = |index, gated| Op::Modulate {
        rows: 2,
        index,
        gated,
    };
    let full = [2 * 1280 * 4, 2 * 1280 * 4, 72 * 1280 * 4, 2 * 1280 * 4];
    assert!(Grid::for_op(op(69, true), full).is_ok());
    for i in 0..4 {
        let mut short = full;
        short[i] -= 4;
        assert!(Grid::for_op(op(69, true), short).is_err());
    }
    let mut affine = full;
    affine[3] = 0;
    assert!(Grid::for_op(op(0, false), affine).is_ok());
    for index in [1, 70, 72, usize::MAX] {
        assert!(Grid::for_op(op(index, false), affine).is_err());
    }
}

#[test]
fn text_interval_boundaries() {
    for (start, end, width) in [
        (2, 16, 384),
        (17, 29, 1536),
        (30, 128, 640),
        (129, 160, 1024),
    ] {
        assert_eq!(text_interval(start, 768, 3072), width);
        assert_eq!(text_interval(end, 768, 3072), width);
    }
    assert_eq!(text_interval(1, 768, 3072), 0);
    assert_eq!(text_interval(161, 768, 3072), 0);
    assert_eq!(text_interval(110, 768, 768), 0);
}

#[test]
fn dit_interval_boundaries() {
    let intervals =
        |m| [(1280, 1280), (3680, 1280), (1280, 3680)].map(|(n, k)| dit_interval(m, n, k));
    for m in [1, 64, 289, 768, 1500, 3000] {
        assert_eq!(intervals(m), [0; 3]);
    }
    for (start, end, expected) in [
        (65, 96, [0, 640, 0]),
        (97, 128, [0, 0, 616]),
        (129, 160, [0, 0, 920]),
        (161, 256, [448, 0, 1232]),
        (257, 288, [640, 0, 1840]),
    ] {
        assert_eq!(intervals(start), expected);
        assert_eq!(intervals(end), expected);
    }
    assert_eq!(dit_interval(177, 32, 1280), 0);
}

#[test]
fn speaker_mean_isolated() {
    let bytes = [768 * 4, 13 * 768 * 4, 0, 0];
    let plain = Grid::for_op(Op::Mean { rows: 13, d: 768 }, bytes).unwrap();
    let speaker = Grid::for_op(Op::SpeakerMean { rows: 13, d: 768 }, bytes).unwrap();
    assert_eq!(&plain.constants[..5], &[6, 768, 768, 13, 0]);
    assert_eq!(&speaker.constants[..5], &[6, 768, 768, 13, 1]);
    assert!(Grid::for_op(Op::SpeakerMean { rows: 14, d: 768 }, bytes).is_err());
}

#[test]
fn prefix_rows() {
    for (m, n, k, expected) in [
        (1, 768, 1996, None),
        (13, 1996, 768, Some(0)),
        (16, 768, 1996, Some(256)),
        (17, 768, 1996, Some(400)),
        (128, 768, 1996, Some(400)),
        (129, 768, 1996, Some(672)),
        (160, 768, 1996, Some(672)),
        (161, 768, 1996, None),
        (13, 1995, 768, None),
        (161, 1996, 768, None),
    ] {
        let mut g = Grid::for_op(
            Op::Linear {
                m,
                n,
                k,
                dtype: Dtype::Bf16,
            },
            [m * n * 4, m * k * 4, n * k * 2, 0],
        )
        .unwrap();
        assert_eq!(g.specialize_prefix().then_some(g.constants[7]), expected);
    }
}
#[test]
fn vae_projection_shapes() {
    for (n, k, dtype, expected) in [
        (1024, 32, Dtype::F32, false),
        (1, 672, Dtype::F32, false),
        (96, 96, Dtype::Bf16, false),
        (1536, 7168, Dtype::F32, true),
        (192, 192, Dtype::F32, true),
        (96, 96, Dtype::F32, true),
        (3072, 384, Dtype::F32, true),
        (384, 192, Dtype::F32, true),
        (128, 128, Dtype::F32, false),
    ] {
        let m = 65;
        let mut grid = Grid::for_op(
            Op::Linear { m, n, k, dtype },
            [m * n * 4, m * k * 4, n * k * 4, 0],
        )
        .unwrap();
        grid.specialize_upsample();
        assert_eq!(grid.specialize_vae_linear(), expected);
        if expected {
            assert_eq!(grid.groups, [n.div_ceil(64) as u32, 2, 1]);
        }
    }
}
#[test]
fn mask_offsets() {
    let make = || {
        Grid::for_op(
            Op::Attn {
                rows: 48,
                heads: 20,
                keys: 67,
                window: 0,
            },
            [67 * 1280 * 4; 4],
        )
        .unwrap()
    };
    let mut grid = make();
    assert!(grid.masked(&[(54, 2), (54, 4), (54, 4)]));
    assert_eq!(grid.constants[1], 77);
    assert_eq!(grid.constants[4], (54 << 16) | 2);
    assert_eq!(grid.constants[10], 0);
    assert_eq!(grid.constants[11], 3);
    assert!(!make().masked(&[(55, 2), (54, 4)]));
    assert!(!make().masked(&[(54, usize::MAX)]));
    assert!(!make().masked(&[(68, 1)]));
    assert!(!make().masked(&[(54, 2); 7]));
}
#[test]
fn upsample_shape_guards() {
    for (m, n, k, mixed, bias, expected) in [
        (1, 384, 192, false, false, 4),
        (63, 384, 192, false, false, UP96),
        (65, 384, 192, false, true, 2),
        (65, 384, 192, true, false, 2),
        (65, 384, 191, false, false, 2),
        (65, 383, 192, false, false, 2),
        (118, 18432, 1536, false, false, UP96),
        (1416, 7680, 768, false, false, UP96),
        (4128, 3072, 384, false, false, UP96),
    ] {
        let op = Op::Linear {
            m,
            n,
            k,
            dtype: if mixed { Dtype::Bf16 } else { Dtype::F32 },
        };
        let mut grid = Grid::for_op(
            op,
            [
                m * n * 4,
                m * k * 4,
                n * k * 4,
                if bias { n * 4 } else { 0 },
            ],
        )
        .unwrap();
        grid.specialize_upsample();
        assert_eq!(grid.shader, expected);
        if expected == UP96 {
            assert_eq!(grid.groups, [n as u32 / 96, m.div_ceil(64) as u32, 1]);
        }
    }
}
#[test]
fn mlp_shape_guards() {
    let grid = |m, n, k, dtype: Dtype| {
        let bytes = [
            4 * m * n,
            4 * m * k,
            (if dtype.is_packed() { 2 } else { 4 }) * n * k,
            0,
        ];
        let op = Op::Linear { m, n, k, dtype };
        for i in 0..3 {
            let mut short = bytes;
            short[i] -= 4;
            assert!(Grid::for_op(op, short).is_err());
        }
        Grid::for_op(op, bytes).unwrap()
    };
    for m in [16, 50, 64, 65, 3000] {
        let mut g = grid(m, 3680, 1280, Dtype::Bf16);
        let (pack, linear) = g.tiled_rf().unwrap();
        let tiles = m.div_ceil(64) as u32;
        assert_eq!(pack.groups, [40, tiles * 4, 1]);
        assert_eq!(linear.groups, [115, tiles, 1]);
        for flag in [6, 9] {
            g.constants[flag] = 1;
            assert!(g.tiled_rf().is_none());
            g.constants[flag] = 0;
        }
    }
    for g in [
        grid(15, 1280, 1280, Dtype::Bf16),
        grid(3001, 1280, 3680, Dtype::Bf16),
        grid(50, 1280, 1280, Dtype::F32),
        grid(50, 1280, 1296, Dtype::Bf16),
        grid(50, 1280, 1280, Dtype::F16),
    ] {
        assert!(g.tiled_rf().is_none());
    }
    for m in [2, 63, 64, 65, 128, 129, 1500, 3000] {
        for (wide, columns) in [(false, 58), (true, 29)] {
            let mut g = grid(m, 3680, 1280, Dtype::Bf16);
            g.specialize_mlp(wide);
            assert_eq!(g.shader, FMA_MLP);
            assert_eq!(g.groups, [columns, m.div_ceil(64) as u32, 1]);
        }
    }
    for mut g in [
        grid(1, 3680, 1280, Dtype::Bf16),
        grid(2, 3648, 1280, Dtype::Bf16),
        grid(2, 3680, 1296, Dtype::Bf16),
        grid(2, 3680, 1280, Dtype::F32),
        grid(2, 3680, 1280, Dtype::F16),
    ] {
        let old = (g.shader, g.groups);
        g.specialize_mlp(true);
        assert_eq!(old, (g.shader, g.groups));
    }
}

#[test]
fn oversized_grid() {
    let grid = Grid::for_op(
        Op::Linear {
            m: 2880000,
            n: 96,
            k: 96,
            dtype: Dtype::F32,
        },
        [2880000 * 96 * 4, 2880000 * 96 * 4, 96 * 96 * 4, 0],
    )
    .unwrap();
    assert_eq!(grid.groups, [2, 45000, 2]);
    assert!(Grid::for_op(
        Op::Slice {
            rows: 3,
            stride: 8,
            start: 6,
            d: 2
        },
        [24, 92, 0, 0]
    )
    .is_err());
}

#[test]
fn overflow_is_rejected() {
    for op in [
        Op::Copy {
            src: usize::MAX,
            dst: 0,
            len: 10,
        },
        Op::Attn {
            rows: usize::MAX,
            keys: 1,
            heads: 8,
            window: 0,
        },
        Op::Linear {
            m: 8,
            n: usize::MAX,
            k: 32,
            dtype: Dtype::F16,
        },
        Op::Transpose {
            rows: 1 << 28,
            d: 16,
        },
    ] {
        assert!(Grid::for_op(op, [4096; 4]).is_err());
    }
}
