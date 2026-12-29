# SPDX-License-Identifier: Apache-2.0
# Author: Dr. Hicham Badri
"""Offline SM120 NVFP4 lowering from GemLite Triton PTX. See README.md."""
import argparse
import hashlib
import re
from pathlib import Path

ACTIVATIONS = ("none", "silu", "gelu", "gelu_tanh", "relu2", "silu_and_mul", "gelu_and_mul", "gelu_tanh_and_mul")


def export_sources(directory):
    import torch
    from gemlite import quant_utils as q

    directory.mkdir(parents=True, exist_ok=False)
    kernel = q.scale_activations_nvfp4_triton_kernel.fn
    config = {"BLOCK_SIZE_M": 1, "BLOCK_SIZE_K": 1024, "num_warps": 4, "num_stages": 1,
              "ptx_version": 90, "enable_fp_fusion": True}
    # A complete row per program, one eight-value fragment per thread. Select
    # the tile explicitly so the offline rewrite has a stable fragment layout.
    for mode in range(16):
        dtype = torch.float16 if mode & 8 else torch.bfloat16
        op = ACTIVATIONS[mode & 7]
        m, k = 64, config["BLOCK_SIZE_K"]
        stride = k * (1 + op.endswith("_and_mul"))
        x = torch.randn((m, stride), device="cuda", dtype=dtype)
        y = torch.empty((m, k//2), device="cuda", dtype=torch.uint8)
        s = torch.empty((m, k//16), device="cuda", dtype=torch.float8_e4m3fn)
        for dynamic in ([False, True] if (mode & 7) == 0 else [False]):
            meta = torch.tensor([448.], device="cuda")
            workspace = q._nvfp4_scratch(x.device) if dynamic else (None, None, None)
            args = (x, y, s, meta, *workspace, m, m, k, m, stride, op, True, dynamic)
            compiled = kernel.run(*args, grid=(m, 1), warmup=False, **config)
            torch.cuda.synchronize()
            body = compiled.asm["ptx"].encode()
            name = f"m{mode}_d{int(dynamic)}.ptx"
            (directory / name).write_bytes(body)



def require(ok, detail):
    if not ok:
        raise ValueError(f"Unexpected GemLite PTX ({detail}). Review the export before lowering.")


def instructions(path):
    text = path.read_text()
    require(".target sm_120a" in text and ".version 9.0" in text and ".reqntid 128" in text, path)
    lines = []
    for line in text.split(".section")[0].splitlines():
        line = " ".join(line.split("//")[0].split())
        if line and not line.startswith((".loc", ".file", "$L__tmp")):
            lines.append(line)
    return "\n".join(lines) + "\n"


def match(pattern, text):
    result = re.search(pattern, text, re.M)
    require(result, pattern)
    return result


class Fragment:
    """Lift the original inline activation, group max, E4M3 and E2M1 instructions."""
    def __init__(self, directory, mode):
        self.mode = mode
        self.gated = (mode & 7) >= 5
        self.dtype = "f16" if mode & 8 else "bf16"
        raw = instructions(directory / f"m{mode}_d0.ptx")
        self.decl = "\n".join(re.findall(r"^\.reg .*?;", raw, re.M))
        self.meta = match(r"ld.global.b32 \{ (%r\d+) \}", raw)[1]
        loads = list(re.finditer(r"ld.global.v4.b32 \{ (.*?) \}, \[ (%rd\d+) \+ 0 \];", raw))
        require(len(loads) == 1 + self.gated, "vector loads")
        self.inputs = [ld[1].split(", ") for ld in loads]
        group = match(r"shfl.sync.bfly.b32 %r\d+, (%r\d+), 1, 31, -1;", raw)
        self.peak = group[1]
        code = raw[loads[0].end():group.start()]
        if self.gated:
            # The up vector now loads next to the gate. K and width are runtime values.
            code = code.replace(loads[1][0], "")
            code = re.sub(r"^add.s64 %rd\d+, %rd\d+, 2048;\n", "", code, flags=re.M)
            for reg in self.inputs[1]:
                code = code.replace(f"mov.u32 {reg}, 0x0;\n", "")
        # LLVM may schedule address arithmetic inside an inlined erf.
        code = re.sub(r"^(ld.param.b64|cvt.u64.u32 %rd).*?;\n", "", code, flags=re.M)
        require("ld." not in code and "st." not in code, "activation body")
        self.activation = code.strip()
        pack_end = match(r"prmt.b32 (%r\d+), %r\d+, %r\d+, 0x5410U;", raw)
        self.packed = pack_end[1]
        pack = raw[group.start():pack_end.end()]
        self.scale = match(r"cvt.rn.satfinite.e4m3x2.f32 (%rs\d+), (%r\d+),", pack)[1]
        # LLVM leaves the unused high byte undefined. Give it a defined input.
        pack = re.sub(r"(cvt.rn.satfinite.e4m3x2.f32 %rs\d+, )%r\d+, (%r\d+);", r"\1\2, \2;", pack)
        pack = pack.replace(", 1, 31, -1;", ", 1, 31, %mask;")
        div = list(re.finditer(r"div.full.f32 (%r\d+), (%r\d+), (%r\d+);", pack))
        require(len(div) == 9 and len({d[3] for d in div[1:]}) == 1, "normalization")
        self.values = [d[2] for d in div[1:]]
        # Preserve the clamp and the E4M3 round trip, including all-zero groups.
        pack = pack[:div[1].start()] + f"rcp.approx.f32 %inv, {div[1][3]};\n" + pack[div[1].start():]
        for d in div[1:]:
            pack = pack.replace(d[0], f"mul.f32 {d[1]}, {d[2]}, %inv;")
        self.pack = pack
        self.half = []
        for v in self.values:
            self.half.append(match(rf"cvt.f32.{self.dtype} {v}, (%rs\d+);", code)[1])

    def transform(self, label, masked):
        # Replace the specialized addresses, retaining the two Triton vector
        # loads. An unaligned logical tail can only use guarded 16-bit loads.
        lines = []
        if masked:
            lines.append(f"@!%aligned bra $slow{label};")
        for i, regs in enumerate(self.inputs):
            lines.append(f"ld.global.v4.b32 {{{', '.join(regs)}}}, [%src{i}];")
        if masked:
            lines += [f"bra $loaded{label};", f"$slow{label}:"]
            for j in range(8):
                lines += [f"add.u32 %t, %col, {j};", "setp.lt.u32 %valid, %t, %width;"]
                for i in range(len(self.inputs)):
                    lines += [f"mov.b16 %half{i*8+j}, 0;",
                              f"@%valid ld.global.b16 %half{i*8+j}, [%src{i}+{2*j}];"]
            for i, regs in enumerate(self.inputs):
                for j, reg in enumerate(regs):
                    lines.append(f"mov.b32 {reg}, {{%half{i*8+j*2}, %half{i*8+j*2+1}}};")
            lines.append(f"$loaded{label}:")
        lines.append(self.activation.replace("$L__BB", f"$B{label}_"))
        return "\n".join(lines)

    def store(self):
        return f"""mov.b32 {self.meta}, %mult;
{self.pack}
mad.wide.u32 %ptr, %idx, 4, %y;
st.global.u32 [%ptr], {self.packed};
shr.u32 %t, %idx, 1;
cvt.u64.u32 %off, %t;
add.u64 %ptr, %scales, %off;
@%even st.global.u8 [%ptr], {self.scale};"""

def header(f, entry, pointers):
    if "meta" in pointers:
        pointers = (*pointers, "weight")
    params = [f".param .u64 a_{n}" for n in pointers] + [".param .u32 a_m", ".param .u32 a_stride", ".param .u32 a_k"]
    loads = [f"ld.param.u64 %{n}, [a_{n}];" for n in pointers]
    width = "shr.u32 %width, %stride, 1;" if f.gated else "mov.u32 %width, %stride;"
    return f"""
.visible .entry nvfp4_{entry}_{f.mode}(
{', '.join(params)}
)
.maxntid {1024 if entry in ('decode','wide') else 256}
{{
{f.decl}
.reg .pred %valid, %even, %aligned, %active, %lead, %test;
.reg .b16 %half<16>;
.reg .b32 %row, %col, %t, %idx, %m, %k, %stride, %width, %mult, %inv, %mask, %lane;
.reg .b32 %end, %threads, %thread, %len, %total, %pad, %group, %warp, %saddr, %amax, %tmp;
.reg .b64 %x, %y, %scales, %meta, %scratch, %src0, %src1, %ptr, %off, %weight;
.reg .b32 %factor;
.reg .b32 %saved<32>, %pk<4>;
{chr(10).join(loads)}
ld.param.u32 %m, [a_m];
ld.param.u32 %stride, [a_stride];
ld.param.u32 %k, [a_k];
{width}
mov.u32 %thread, %tid.x;
mov.u32 %threads, %ntid.x;
mov.u32 %row, %ctaid.y;
mov.u32 %t, %ctaid.x;
mad.lo.u32 %idx, %t, %threads, %thread;
shr.u32 %len, %k, 3;
mul.lo.u32 %total, %m, %len;
add.u32 %pad, %m, 15;
and.b32 %pad, %pad, 0xfffffff0;
and.b32 %t, %thread, 1;
setp.eq.u32 %even, %t, 0;
and.b32 %lane, %thread, 30;
mov.u32 %mask, 3;
shl.b32 %mask, %mask, %lane;
"""


# The intra-program reduction in GemLite's dynamic export uses shuffles
# and a shared-memory warp exchange. Reduce the nonnegative FP32 bits with
# redux.sync and let one lane issue the block's global update.
REDUCE = """
mov.u32 %saddr, global_smem;
shr.u32 %warp, %thread, 5;
mad.lo.u32 %ptr32, %warp, 4, %saddr;
and.b32 %lane, %thread, 31;
setp.eq.u32 %lead, %lane, 0;
redux.sync.max.u32 %tmp, %amax, 0xffffffff;
@%lead st.shared.u32 [%ptr32], %tmp;
bar.sync 0;
setp.lt.u32 %test, %thread, 32;
@!%test bra $reduced;
shr.u32 %end, %threads, 5;
setp.lt.u32 %valid, %thread, %end;
mad.lo.u32 %ptr32, %thread, 4, %saddr;
mov.u32 %tmp, 0;
@%valid ld.shared.u32 %tmp, [%ptr32];
redux.sync.max.u32 %amax, %tmp, 0xffffffff;
@!%lead bra $reduced;
"""

def scale_math(directory):
    raw = instructions(directory / "m0_d1.ptx")
    op = match(r"max.f32 (%r\d+), (%r\d+), 0f358637BD;\nmov.b32 (%r\d+), 0f45280000;\ndiv.full.f32 (%r\d+), \3, \1;", raw)
    names = dict(zip(op.groups(), ("%tmp", "%amax", "%t", "%mult")))
    return re.sub(r"%r\d+", lambda m: names[m[0]], op[0])


def row_source(f):
    return """
shl.b32 %col, %group, 3;
mul.wide.u32 %off, %row, %stride;
mad.wide.u32 %off, %col, 1, %off;
shl.b64 %off, %off, 1;
add.u64 %src0, %x, %off;
mad.wide.u32 %src1, %width, 2, %src0;
cvt.u32.u64 %t, %src0;
or.b32 %t, %t, %wbytes;
and.b32 %t, %t, 15;
setp.eq.u32 %aligned, %t, 0;
setp.lt.u32 %valid, %col, %width;
and.pred %aligned, %aligned, %valid;
"""

def tiled(f, scale, reduce_only):
    kind, args = ("amax", ("x", "scratch")) if reduce_only else ("pack", ("x","y","scales","meta","scratch"))
    body = header(f, kind, args) + """
.reg .b32 %ptr32, %wbytes;
shl.b32 %wbytes, %width, 1;
mov.u32 %group, %idx;
"""
    if reduce_only:
        body += """
mov.u32 %amax, 0;
setp.ge.u32 %test, %group, %len;
@%test bra $combine;
"""
    else:
        body += f"""
setp.ge.u32 %test, %group, %len;
@%test ret;
setp.ge.u32 %test, %row, %m;
@%test bra $padrows;
setp.eq.u64 %test, %scratch, 0;
@%test ld.global.f32 %mult, [%meta];
@%test bra $scaled;
ld.global.f32 %amax, [%scratch];
{scale}
or.b32 %t, %group, %row;
setp.eq.u32 %lead, %t, 0;
@%lead st.global.f32 [%meta], %mult;
$scaled:
"""
    body += "$row:\n" + row_source(f) + f.transform("R", True) + "\n"
    if reduce_only:
        body += f"max.f32 %amax, %amax, {f.peak};\n"
    else:
        body += "mad.lo.u32 %idx, %row, %len, %group;\n" + f.store() + "\n"
    body += """
mov.u32 %t, %nctaid.y;
add.u32 %row, %row, %t;
setp.lt.u32 %test, %row, %m;
@%test bra $row;
"""
    if reduce_only:
        body += "$combine:\n" + REDUCE + """
red.global.gpu.relaxed.max.s32 [%scratch], %amax;
$reduced:
"""
    else:
        body += """
$padrows:
@!%even ret;
$padding:
setp.ge.u32 %test, %row, %pad;
@%test ret;
mad.lo.u32 %idx, %row, %len, %group;
shr.u32 %t, %idx, 1;
cvt.u64.u32 %off, %t;
add.u64 %ptr, %scales, %off;
mov.u32 %t, 0x38;
st.global.u8 [%ptr], %t;
mov.u32 %t, %nctaid.y;
add.u32 %row, %row, %t;
bra $padding;
"""
    return body + "ret;\n}\n"


def decode(f, scale, vectors):
    kind = "decode" if vectors <= 2 else "wide"
    body = header(f, kind, ("x","y","scales","meta")) + """
.reg .b32 %ptr32;
mov.u32 %amax, 0;
"""
    for t in range(vectors):
        body += f"""
mad.lo.u32 %idx, %threads, {t}, %thread;
setp.ge.u32 %test, %idx, %total;
@%test bra $skip{t};
mad.wide.u32 %src0, %idx, 16, %x;
"""
        if f.gated:
            body += """
setp.eq.u32 %test, %m, 1;
mov.u32 %row, 0;
@!%test div.u32 %row, %idx, %len;
mad.lo.u32 %t, %row, %len, %idx;
mad.wide.u32 %src0, %t, 16, %x;
mad.wide.u32 %src1, %k, 2, %src0;
"""
        body += f.transform(f"D{t}",False) + "\n"
        if vectors > 1:
            for j in range(4):
                body += f"mov.b32 %saved{t*4+j}, {{{f.half[j*2]}, {f.half[j*2+1]}}};\n"
        body += f"""mov.f32 %pk{t}, {f.peak};
max.f32 %amax, %amax, %pk{t};
$skip{t}:
"""
    body += REDUCE + scale + """
st.shared.f32 [%saddr], %mult;
st.global.f32 [%meta], %mult;
$reduced:
bar.sync 0;
ld.shared.f32 %mult, [%saddr];
"""
    for t in range(vectors):
        body += f"""
mad.lo.u32 %idx, %threads, {t}, %thread;
setp.ge.u32 %test, %idx, %total;
@%test bra $pad;
mov.f32 {f.peak}, %pk{t};
"""
        if vectors > 1:
            for j in range(4):
                body += f"mov.b32 {{%half{2*j}, %half{2*j+1}}}, %saved{t*4+j};\n"
            for j,v in enumerate(f.values):
                body += f"cvt.f32.{f.dtype} {v}, %half{j};\n"
        body += f.store() + "\n"
    return body + """
$pad:
shr.u32 %idx, %total, 1;
add.u32 %idx, %idx, %thread;
mul.lo.u32 %end, %pad, %len;
shr.u32 %end, %end, 1;
and.b32 %t, %k, 63;
setp.ne.u32 %test, %t, 0;
@%test bra $next;
cvt.u32.u64 %t, %scales;
and.b32 %t, %t, 3;
setp.ne.u32 %test, %t, 0;
@%test bra $next;
shr.u32 %idx, %total, 3;
add.u32 %idx, %idx, %thread;
shr.u32 %end, %end, 2;
mov.u32 %t, 0x38383838;
$next4:
setp.ge.u32 %test, %idx, %end;
@%test ret;
mad.wide.u32 %ptr, %idx, 4, %scales;
st.global.u32 [%ptr], %t;
add.u32 %idx, %idx, %threads;
bra $next4;
$next:
setp.ge.u32 %test, %idx, %end;
@%test ret;
cvt.u64.u32 %off, %idx;
add.u64 %ptr, %scales, %off;
mov.u32 %t, 0x38;
st.global.u8 [%ptr], %t;
add.u32 %idx, %idx, %threads;
bra $next;
}
"""



def flat(f, scale):
    # Contiguous unfused inputs have no row boundary inside a lane. Fill the
    # identity scale rows directly from the tail of the linear launch.
    return header(f, "flat", ("x", "y", "scales", "meta", "scratch")) + f"""
mul.lo.u32 %pad, %pad, %len;
setp.ge.u32 %test, %idx, %total;
@%test bra $padding;
mad.wide.u32 %src0, %idx, 16, %x;
{f.transform('F', False)}
setp.eq.u64 %test, %scratch, 0;
@%test ld.global.f32 %mult, [%meta];
@%test bra $scaled;
ld.global.f32 %amax, [%scratch];
{scale}
setp.eq.u32 %lead, %idx, 0;
@%lead st.global.f32 [%meta], %mult;
$scaled:
{f.store()}
ret;
$padding:
setp.ge.u32 %test, %idx, %pad;
@%test ret;
shr.u32 %t, %idx, 1;
cvt.u64.u32 %off, %t;
add.u64 %ptr, %scales, %off;
mov.u32 %t, 0x38;
@%even st.global.u8 [%ptr], %t;
ret;
}}
"""


def flat_amax(f):
    require(f.mode in (0, 8), "packed max type")
    ty = f.dtype
    return header(f, "max8", ("x","scratch")) + f"""
.reg .b32 %ptr32, %pair<6>, %inc;
mov.u32 %t, %nctaid.x;
mul.lo.u32 %inc, %t, %threads;
mov.b32 %pair5, 0;
$loop:
setp.ge.u32 %test, %idx, %total;
@%test bra $combine;
mad.wide.u32 %src0, %idx, 16, %x;
ld.global.v4.b32 {{%pair0,%pair1,%pair2,%pair3}}, [%src0];
max.xorsign.abs.{ty}x2 %pair0, %pair0, %pair1;
max.xorsign.abs.{ty}x2 %pair2, %pair2, %pair3;
and.b32 %pair0, %pair0, 0x7fff7fff;
and.b32 %pair2, %pair2, 0x7fff7fff;
max.{ty}x2 %pair4, %pair0, %pair2;
max.{ty}x2 %pair5, %pair4, %pair5;
add.u32 %idx, %idx, %inc;
bra $loop;
$combine:
mov.b32 {{%half0,%half1}}, %pair5;
max.{ty} %half2, %half0, %half1;
cvt.f32.{ty} %amax, %half2;
{REDUCE}
red.global.gpu.relaxed.max.s32 [%scratch], %amax;
$reduced:
ret;
}}
"""


def lower(directory, tile=1024):
    require(tile in (512, 1024, 2048), "activation tile")
    text = """// SPDX-License-Identifier: Apache-2.0
// Author: Dr. Hicham Badri
// Lowered from GemLite scale_activations_nvfp4_triton_kernel by export_activation.py.
.version 9.0
.target sm_120a
.address_size 64
.extern .shared .align 16 .b8 global_smem[];
"""
    scale = scale_math(directory)
    for mode in range(16):
        f = Fragment(directory,mode)
        text += tiled(f, scale, False) + tiled(f, scale, True)
        if mode % 8 == 0:
            text += flat(f, scale) + flat_amax(f)
        text += decode(f, scale, 2 if tile == 512 else 1)
        if mode % 8 in (0,5):
            text += decode(f, scale, 4)
    # Keep the original export tile as the general control. A narrow CTA
    # spreads small grids across more SMs and holds two decode fragments.
    # The wide variant streams input through L2 and uses a warp reduction
    # for the global maximum to avoid the shared-memory barrier.
    if tile == 512:
        text = text.replace(".maxntid 256", ".reqntid 64")
    elif tile == 2048:
        text = text.replace(".maxntid 256", ".reqntid 256")
        text = text.replace("ld.global.v4.b32", "ld.global.L1::no_allocate.v4.b32")
        update = "red.global.gpu.relaxed.max.s32 [%scratch], %amax;"
        require(text.count(REDUCE + "\n" + update) == 18, "amax reductions")
        text = text.replace(REDUCE + "\n" + update, """
redux.sync.max.u32 %amax, %amax, 0xffffffff;
and.b32 %lane, %thread, 31;
setp.eq.u32 %lead, %lane, 0;
@%lead red.global.gpu.relaxed.max.s32 [%scratch], %amax;""")
    # Optional uncalibrated alpha. The public quantizer returns its original
    # multiplier when weight is null. Other lanes always use that multiplier.
    def store(match):
        pred = match[1]
        guard = "and.pred %valid, %lead, %valid;" if pred else ""
        return f"""setp.ne.u64 %valid, %weight, 0;
{guard}
mov.f32 %factor, %mult;
@%valid ld.global.f32 %factor, [%weight];
@%valid rcp.rn.f32 %factor, %factor;
@%valid rcp.rn.f32 %inv, %mult;
@%valid mul.rn.f32 %factor, %factor, %inv;
{pred}st.global.f32 [%meta], %factor;"""
    return re.sub(r"(?m)^(@%lead |)st.global.f32 \[%meta\], %mult;", store, text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory for the untouched GemLite exports")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", action="store_true", help="Use previously exported sources")
    parser.add_argument("--tile", type=int, choices=(512, 1024, 2048), default=1024)
    args = parser.parse_args()
    if not args.reuse:
        export_sources(args.directory)
    text = lower(args.directory, args.tile)
    with args.output.open("x") as f:
        f.write(text)
    print(hashlib.sha256(text.encode()).hexdigest(), args.output)
