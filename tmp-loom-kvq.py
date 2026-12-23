"""kvq.py PKG: rewrite a generated package so the KV cache is Q4_0 (288 B per plane-position instead of 1024) and the QSA raw
member keys are 8-bit floats (164 B per position instead of 260). Record: 2 heads x 256 nibbles, then 2x8 f16 block scales."""
import re, sys, os
KV = os.environ.get("NOKV") != "1"; QS = os.environ.get("NOQSA") != "1"
P = sys.argv[1] + "/program/"
t = open(P + "llm.loom").read()
OLD, NEW = 1024, int(os.environ.get("REC", "288"))
def sub(pat, rep, text, want=None):
    out, n = re.subn(pat, rep, text)
    if want is not None: assert n == want, (pat, n, want)
    return out
parts = re.split(r"(?m)^(?=(?:kernel|func|command|config)\.(?:def|decl)\b)", t)
stats = {}
for i, p in enumerate(parts):
    m = re.match(r"\S+[^\n]*?@(\w+)", p); name = m.group(1) if m else ""
    if not KV and name not in ("qsa_cache_base","qsa_cache_group","qsa_pooled_key","qsa_opener_position","qsa_index_k","qsa_index_pool"): pass
    elif name in ("g_kv_offset", "qsa_kv_offset"):
        p = sub(r"(%position_bytes = index.constant )1024", rf"\g<1>{NEW}", p, 1)
    elif name == "qsa_cache_base":
        if KV: p = sub(r"(%kv_position_bytes = index.constant )1024", rf"\g<1>{NEW}", p, 1)
        if QS: p = sub(r"(%qsa_position_bytes = index.constant )260", r"\g<1>164", p, 1)
    elif name == "qsa_cache_group" and QS: p = sub(r"constant 1040", "constant 656", p, 1)
    elif name == "qsa_pooled_key" and QS: p = sub(r"constant 768", "constant 384", p, 1)
    elif name == "qsa_opener_position" and QS: p = sub(r"constant 1024", "constant 640", p, 1)
    elif name == "qsa_index_k" and QS:
        p = sub(r"(%raw_key_bytes = index.constant )256", r"\g<1>128", p, 1)
        n = [0]
        for v in set(re.findall(r"(%\w+_raw) = buffer.view %arena", p)):
            p = p.replace(f"{v} = buffer.view %arena[{v[:-4]}_off] : buffer -> view<128xf16>", f"{v} = buffer.view %arena[{v[:-4]}_off] : buffer -> view<128xi8>")
            def st(mm):
                n[0] += 1
                x = mm.group(2)
                return f"{mm.group(1)}{x}_f8w = scalar.extf {x} : f16 to f32\n{mm.group(1)}{x}_f8 = func.call @kvq_f8_encode({x}_f8w) : (f32) -> (i8)\n{mm.group(1)}view.store {x}_f8, {v}[{mm.group(3)}] : i8, view<128xi8>"
            p = re.sub(r"( *)view\.store (%\w+), " + v + r"\[(%\w+)\] : f16, view<128xf16>", st, p)
        stats["raw stores"] = n[0]
    elif name == "qsa_index_pool" and QS:
        p = sub(r"(%member1_bytes = index.constant )256", r"\g<1>128", p, 1)
        p = sub(r"(%member2_bytes = index.constant )512", r"\g<1>256", p, 1)
        p = sub(r"(%mv[012] = buffer.view %arena\[%\w+\] : buffer -> )view<128xf16>", r"\1view<128xi8>", p, 3)
        p = sub(r"(%r[012]_[0-3])h = view.load (%mv[012]\[%d[0-3]\]) : view<128xf16> -> f16\n( *)%r[012]_[0-3] = scalar.extf %r[012]_[0-3]h : f16 to f32",
                r"\1b = view.load \2 : view<128xi8> -> i8\n\3\1 = func.call @kvq_f8_decode(\1b) : (i8) -> (f32)", p, 12)
    if KV and re.search(r"%arena\[[^\n]*view<2x(256|32x8)xf16>", p):
        # plane strides and neighbour offsets
        p = sub(r"(%(?:pos_bytes|pos_bytes_v|position_bytes_v|kv_rowb) = index.constant )1024( : offset)", rf"\g<1>{NEW}\2", p)
        def kd(mm):
            v = int(mm.group(2)); assert v % 1024 == 0; return f"{mm.group(1)}{v // 1024 * NEW}{mm.group(3)}"
        p = re.sub(r"(%kd\d+ = index.constant )(\d+)( : offset)", kd, p)
        offs = dict(re.findall(r"(%\w+) = buffer.view %arena\[(%\w+)\] : buffer -> view<2x(?:256|32x8)xf16>", p))
        if name.startswith("g_qk_rope_store"):
            for k in range(8):
                for pre, cache, x in (("h", "k", f"%r{k}"), ("vh", "v", f"%vv{k}")):
                    a = f"%{pre}{k} = scalar.fptrunc {x} : f32 to f16\n"
                    assert p.count(a) == 1, a
                    body = f"""%{pre}{k}_abs = scalar.absf {x} : f32
        %{pre}{k}_ma = kernel.subgroup.reduce<maxnumf> %{pre}{k}_abs : f32
        %{pre}{k}_mx = kernel.subgroup.reduce<maxnumf> {x} : f32
        func.call @kvq_store_block(%arena, %{cache}_offset, %kh, %lane, %kvq_b{k}, {x}, %{pre}{k}_ma, %{pre}{k}_mx) : (buffer, offset, index, index, index, f32, f32, f32)
"""
                    if cache == "k": body = f"%kvq_b{k} = index.constant {k} : index\n        " + body
                    p = p.replace(a, body)
            p = sub(r" *view\.store %v?h\d, %[kv]_cache\[%kh, %\w+\] : f16, view<2x256xf16>\n", "", p, 16)
        def ld8(mm):
            v = mm.group(3); return f"{mm.group(1)}{mm.group(2)} = func.call @kvq_load8(%arena, {offs[v]}, {mm.group(4)}, {mm.group(5)}) : (buffer, offset, index, index) -> (vector<8xf16>)"
        p, n1 = re.subn(r"( *)(%\w+) = vector.load (%\w+)\[(%\w+), (%lane|%sl\d+), %c0\] : view<2x32x8xf16> -> vector<8xf16>", ld8, p)
        def ldn(mm):
            ind, r, v, h, d, w = mm.groups(); w = int(w)
            return f"{ind}{r}_w = index.constant {w} : index\n{ind}{r}_s = index.div {d}, {r}_w : index\n{ind}{r} = func.call @kvq_load{w}(%arena, {offs[v]}, {h}, {r}_s) : (buffer, offset, index, index) -> (vector<{w}xf16>)"
        p, n2 = re.subn(r"( *)(%\w+) = vector.load (%\w+)\[(%\w+), (%st_dim)\] : view<2x256xf16> -> vector<(\d+)xf16>", ldn, p)
        p = re.sub(r" *%\w+ = buffer.view %arena\[%\w+\] : buffer -> view<2x(?:256|32x8)xf16>\n", "", p)
        assert "view<2x256xf16>" not in p and "view<2x32x8xf16>" not in p, name
        assert NEW != 288 or name.startswith("g_qk_rope_store") or not re.search(r"1024 : offset", p), name
        stats[name] = (n1, n2)
    parts[i] = p
HELP = """func.def inline @kvq_load8(%arena: buffer, %base: offset, %head: index, %seg: index) -> (vector<8xf16>) {
  %h = index.assume %head [range(%head, 0, 1)] : index
  %s = index.assume %seg [range(%seg, 0, 31)] : index
  %scale_at = index.constant 256 : offset
  %c4 = index.constant 4 : index
  %words = buffer.view %arena[%base] : buffer -> view<2x32xi32>
  %word = view.load %words[%h, %s] : view<2x32xi32> -> i32
  %scale_off = index.add %base, %scale_at : offset
  %scales = buffer.view %arena[%scale_off] : buffer -> view<2x8xf16>
  %block = index.div %s, %c4 : index
  %scale_h = view.load %scales[%h, %block] : view<2x8xf16> -> f16
  %scale_raw = scalar.extf %scale_h : f16 to f32
  %scale_abs = scalar.absf %scale_raw : f32
  %scale_lim = scalar.constant 8000.0 : f32
  %scale_ok = scalar.cmpf olt, %scale_abs, %scale_lim : f32
  %scale_zero = scalar.constant 0.0 : f32
  %scale = scf.select %scale_ok, %scale_raw, %scale_zero : f32
  %scale_v = vector.splat %scale : vector<8xf32>
  %z = scalar.constant 0 : i32
  %four = scalar.constant 4 : i32
  %shifts = vector.iota %z step %four : vector<8xi32>
  %mask = vector.splati 15 : vector<8xi32>
  %bias = vector.splati -8 : vector<8xi32>
  %word_v = vector.splat %word : vector<8xi32>
  %sh = vector.shrui %word_v, %shifts : vector<8xi32>
  %code = vector.andi %sh, %mask : vector<8xi32>
  %signed = vector.addi %code, %bias : vector<8xi32>
  %f = vector.sitofp %signed : vector<8xi32> to vector<8xf32>
  %y = vector.mulf %f, %scale_v : vector<8xf32>
  %out = vector.fptrunc %y : vector<8xf32> to vector<8xf16>
  func.return %out : vector<8xf16>
}

func.def inline @kvq_load32(%arena: buffer, %base: offset, %head: index, %block: index) -> (vector<32xf16>) {
  %c1 = index.constant 1 : index
  %c2 = index.constant 2 : index
  %c3 = index.constant 3 : index
  %c4 = index.constant 4 : index
  %s0 = index.mul %block, %c4 : index
  %s1 = index.add %s0, %c1 : index
  %s2 = index.add %s0, %c2 : index
  %s3 = index.add %s0, %c3 : index
  %a = func.call @kvq_load8(%arena, %base, %head, %s0) : (buffer, offset, index, index) -> (vector<8xf16>)
  %b = func.call @kvq_load8(%arena, %base, %head, %s1) : (buffer, offset, index, index) -> (vector<8xf16>)
  %c = func.call @kvq_load8(%arena, %base, %head, %s2) : (buffer, offset, index, index) -> (vector<8xf16>)
  %d = func.call @kvq_load8(%arena, %base, %head, %s3) : (buffer, offset, index, index) -> (vector<8xf16>)
  %ab = vector.concat<0> %a, %b : vector<8xf16>, vector<8xf16> -> vector<16xf16>
  %cd = vector.concat<0> %c, %d : vector<8xf16>, vector<8xf16> -> vector<16xf16>
  %out = vector.concat<0> %ab, %cd : vector<16xf16>, vector<16xf16> -> vector<32xf16>
  func.return %out : vector<32xf16>
}

// One 32-value Q4_0 block (dims block*32 + lane): the same quantization as ggml's quantize_row_q4_0.
func.def inline @kvq_store_block(%arena: buffer, %base: offset, %head: index, %lane: index, %block: index, %x: f32, %maxabs: f32, %max: f32) {
  %h = index.assume %head [range(%head, 0, 1)] : index
  %l = index.assume %lane [range(%lane, 0, 31)] : index
  %b = index.assume %block [range(%block, 0, 7)] : index
  %c0 = index.constant 0 : index
  %zero_f = scalar.constant 0.0 : f32
  %one_f = scalar.constant 1.0 : f32
  %eighth = scalar.constant 0.125 : f32
  %neg_eighth = scalar.constant -0.125 : f32
  %bias = scalar.constant 8.5 : f32
  %c15 = scalar.constant 15 : i32
  %c4 = scalar.constant 4 : i32
  %is_pos = scalar.cmpf oeq, %max, %maxabs : f32
  %k = scf.select %is_pos, %neg_eighth, %eighth : f32
  %d = scalar.mulf %maxabs, %k : f32
  %nonzero = scalar.cmpf ogt, %maxabs, %zero_f : f32
  %den = scf.select %nonzero, %d, %one_f : f32
  %inv0 = scalar.divf %one_f, %den : f32
  %inv = scf.select %nonzero, %inv0, %zero_f : f32
  %y = scalar.mulf %x, %inv : f32
  %yb = scalar.addf %y, %bias : f32
  %q0 = scalar.fptosi %yb : f32 to i32
  %q = scalar.minsi %q0, %c15 : i32
  %width = scalar.constant 32 : i32
  %c8i = index.constant 8 : index
  %c4x = index.constant 4 : index
  %nib = index.rem %l, %c8i : index
  %nib32 = index.cast %nib : index to i32
  %sh = scalar.muli %nib32, %c4 : i32
  %w0 = scalar.shli %q, %sh : i32
  %x1 = scalar.constant 1 : i32
  %x2 = scalar.constant 2 : i32
  %x4 = scalar.constant 4 : i32
  %o1, %u1 = kernel.subgroup.shuffle<xor> %w0, %x1, %width : i32, i32, i32
  %w1 = scalar.ori %w0, %o1 : i32
  %o2, %u2 = kernel.subgroup.shuffle<xor> %w1, %x2, %width : i32, i32, i32
  %w2 = scalar.ori %w1, %o2 : i32
  %o4, %u4 = kernel.subgroup.shuffle<xor> %w2, %x4, %width : i32, i32, i32
  %w3 = scalar.ori %w2, %o4 : i32
  %lead = index.cmp eq, %nib, %c0 : index
  %grp = index.div %l, %c8i : index
  %word_i = index.madd %b, %c4x, %grp : index
  %word_at = index.assume %word_i [range(%word_i, 0, 31)] : index
  %words = buffer.view %arena[%base] : buffer -> view<2x32xi32>
  scf.if %lead {
    view.store %w3, %words[%h, %word_at] : i32, view<2x32xi32>
  }
  %first = index.cmp eq, %l, %c0 : index
  scf.if %first {
    %scale_at = index.constant 256 : offset
    %scale_off = index.add %base, %scale_at : offset
    %scales = buffer.view %arena[%scale_off] : buffer -> view<2x8xf16>
    %dh = scalar.fptrunc %d : f32 to f16
    view.store %dh, %scales[%h, %b] : f16, view<2x8xf16>
  }
  func.return
}

// 8-bit float (sign, 4-bit exponent 2^-8..2^7, 3-bit mantissa) of a QSA raw member key.
func.def inline @kvq_f8_encode(%x: f32) -> (i8) {
  %bits = scalar.bitcast %x : f32 to i32
  %magmask = scalar.constant 2147483647 : i32
  %half = scalar.constant 524288 : i32
  %c20 = scalar.constant 20 : i32
  %c24 = scalar.constant 24 : i32
  %bias = scalar.constant -952 : i32
  %z = scalar.constant 0 : i32
  %c127 = scalar.constant 127 : i32
  %c128 = scalar.constant 128 : i32
  %mag = scalar.andi %bits, %magmask : i32
  %r0 = scalar.addi %mag, %half : i32
  %r1 = scalar.shrui %r0, %c20 : i32
  %r2 = scalar.addi %r1, %bias : i32
  %r3 = scalar.maxsi %r2, %z : i32
  %r4 = scalar.minsi %r3, %c127 : i32
  %s0 = scalar.shrui %bits, %c24 : i32
  %s = scalar.andi %s0, %c128 : i32
  %o = scalar.ori %r4, %s : i32
  %b = scalar.trunci %o : i32 to i8
  func.return %b : i8
}

func.def inline @kvq_f8_decode(%b: i8) -> (f32) {
  %w = scalar.extui %b : i8 to i32
  %c127 = scalar.constant 127 : i32
  %c128 = scalar.constant 128 : i32
  %bias = scalar.constant 952 : i32
  %c20 = scalar.constant 20 : i32
  %c24 = scalar.constant 24 : i32
  %z = scalar.constant 0 : i32
  %zf = scalar.constant 0.0 : f32
  %m = scalar.andi %w, %c127 : i32
  %is_zero = scalar.cmpi eq, %m, %z : i32
  %e0 = scalar.addi %m, %bias : i32
  %e = scalar.shli %e0, %c20 : i32
  %s0 = scalar.andi %w, %c128 : i32
  %s = scalar.shli %s0, %c24 : i32
  %o = scalar.ori %e, %s : i32
  %f = scalar.bitcast %o : i32 to f32
  %out = scf.select %is_zero, %zf, %f : f32
  func.return %out : f32
}

"""
k = next(i for i, p in enumerate(parts) if "@g_kv_offset" in p[:80])
parts.insert(k, HELP)
open(P + "llm.loom", "w").write("".join(parts))
s = open(P + "storage.loom").read()
if KV:
    s = sub(r"(%(?:kv_position_bytes|draft_pos_bytes) = scalar.constant )1024", rf"\g<1>{NEW}", s, 2)
    s = sub(r"(%(?:block_bytes|draft_block_bytes) = scalar.constant )16384", rf"\g<1>{16*NEW}", s, 2)
if QS:
    s = sub(r"(%qsa_position_bytes = scalar.constant )260", r"\g<1>164", s, 1)
    s = sub(r"(%qsa_page_bytes = scalar.constant )4160", r"\g<1>2624", s, 1)
open(P + "storage.loom", "w").write(s)
print(stats)
