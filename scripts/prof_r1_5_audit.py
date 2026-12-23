"""R1.5 Profiler Audit: count D2H copies, kernel launches, and CUDA-graph updates per step,
and list the top 10 sources for each from a JAX profiler trace + HLO dump.

Usage:
  # Analyze an existing trace prefix (<prefix>_trace/**/*.trace.json.gz + <prefix>.hlo.txt):
  python scripts/prof_r1_5_audit.py --prefix /path/to/prof_prefix --steps 20

  # Record a fresh trace on the current repo (e.g. integrated build) and analyze it:
  python scripts/prof_r1_5_audit.py --record --out /tmp/r1_5_integ --batch 1024 --steps 20 --cfg B
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys


def _parse_hlo_maps(hlo_path: str):
    """Parse XLA HLO FileNames/FunctionNames/FileLocations/StackFrames + thunk/kernel -> source maps."""
    fn_map, fun_map, fl_map, sf_map = {}, {}, {}, {}
    thunk_src = {}
    kernel_src = {}
    if not hlo_path or not os.path.exists(hlo_path):
        return thunk_src, kernel_src

    with open(hlo_path, "r", errors="replace") as f:
        lines = f.read().splitlines()

    sec = None
    for line in lines:
        s = line.strip()
        if s in ("FileNames", "FunctionNames", "FileLocations", "StackFrames"):
            sec = s
            continue
        if sec and not s:
            sec = None
            continue
        if sec:
            m = re.match(r"(\d+)\s+(.*)", s)
            if not m:
                sec = None
                continue
            i, v = int(m.group(1)), m.group(2)
            if sec == "FileNames":
                fn_map[i] = v.strip('"').split("/")[-1]
            elif sec == "FunctionNames":
                fun_map[i] = v.strip('"')
            elif sec == "FileLocations":
                g = dict(re.findall(r"(\w+)=(\d+)", v))
                fl_map[i] = (
                    fn_map.get(int(g.get("file_name_id", -1)), "?"),
                    fun_map.get(int(g.get("function_name_id", -1)), "?"),
                    int(g.get("line", 0)),
                )
            elif sec == "StackFrames":
                g = dict(re.findall(r"(\w+)=(\d+)", v))
                sf_map[i] = (int(g.get("file_location_id", -1)), int(g.get("parent_frame_id", -1)))

    def _frames(fid: int, max_depth: int = 8) -> str:
        out = []
        seen = set()
        while fid in sf_map and fid not in seen and len(out) < max_depth:
            seen.add(fid)
            loc, par = sf_map[fid]
            fname, func, lno = fl_map.get(loc, ("?", "?", 0))
            short_fn = func.split(".")[-1][:28]
            out.append(f"{fname}:{lno}({short_fn})")
            fid = par
        # Skip boilerplate wrapper frames in batching.py when a caller exists
        non_b = [f for f in out if not f.startswith("batching.py:")]
        chosen = non_b[:3] if non_b else out[:3]
        return " < ".join(chosen) if chosen else "?"

    # Also track per-command_buffer computation representative source
    cur_comp = None
    comp_src = {}
    for line in lines:
        cm = re.match(r"^(?:ENTRY\s+)?%([A-Za-z0-9_.\-]+)\s*\(", line)
        if cm:
            cur_comp = cm.group(1)
            continue
        m = re.match(r"\s*(?:ROOT )?%([A-Za-z0-9_.\-]+)\s*=\s*.*metadata=\{([^}]*)\}", line)
        if not m:
            continue
        name, meta = m.group(1), m.group(2)
        sf = re.search(r"stack_frame_id=(\d+)", meta)
        opm = re.search(r'op_name="([^"]+)"', meta)
        src = _frames(int(sf.group(1))) if sf else (opm.group(1)[-60:] if opm else "?")
        if re.match(r"(?:while|cond|command_buffer)[._]\d+$", name):
            thunk_src[name] = src
        kernel_src[name] = src
        if cur_comp and cur_comp.startswith("command_buffer") and cur_comp not in comp_src and src != "?":
            comp_src[cur_comp] = src

    for k, v in comp_src.items():
        thunk_src.setdefault(k, v)
        kernel_src.setdefault(k, v)
    return thunk_src, kernel_src


def analyze_trace(prefix: str, n_steps: int, top_k: int = 10) -> str:
    matches = sorted(glob.glob(prefix + "_trace/**/*.trace.json.gz", recursive=True))
    if not matches:
        raise FileNotFoundError(f"No .trace.json.gz found under {prefix}_trace")
    trace_file = matches[-1]
    hlo_file = prefix + ".hlo.txt"
    thunk_src, kernel_src = _parse_hlo_maps(hlo_file)

    with gzip.open(trace_file, "rt", errors="replace") as f:
        tr = json.load(f)
    events = tr["traceEvents"] if isinstance(tr, dict) else tr

    pname = {}
    tname = {}
    for e in events:
        if e.get("ph") == "M":
            if e.get("name") == "process_name":
                pname[e["pid"]] = e["args"].get("name", "")
            elif e.get("name") == "thread_name":
                tname[(e["pid"], e["tid"])] = e["args"].get("name", "")

    gpu_pids = {p for p, n in pname.items() if "/device:GPU" in n}

    # --- 1. Host events: walk call stacks to attribute D2H / command_buffer::update / execute ---
    host_by_tid = collections.defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and e["pid"] not in gpu_pids:
            host_by_tid[(e["pid"], e["tid"])].append(e)

    cb_update_total = [0, 0.0]   # count, dur_us
    cb_exec_total = [0, 0.0]
    d2h_host_total = [0, 0.0]
    h2d_host_total = [0, 0.0]
    cb_update_by_parent = collections.defaultdict(lambda: [0, 0.0])
    cb_exec_by_parent = collections.defaultdict(lambda: [0, 0.0])
    d2h_by_parent = collections.defaultdict(lambda: [0, 0.0])
    cond_while_syncs = collections.defaultdict(lambda: [0, 0.0])  # predicate-syncing control flow

    for tid_key, lst in host_by_tid.items():
        lst.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
        stack = []
        for e in lst:
            ts = e["ts"]
            dur = e.get("dur", 0)
            while stack and stack[-1]["ts"] + stack[-1].get("dur", 0) <= ts:
                stack.pop()
            nm = e["name"]

            # Enclosing XLA thunk (cond.X / while.X / command_buffer_X)
            enclosing_thunk = None
            for anc in reversed(stack):
                anm = anc["name"]
                if re.match(r"(?:while|cond|command_buffer)[._]\d+$", anm):
                    enclosing_thunk = anm
                    break
            parent_label = enclosing_thunk or (stack[-1]["name"] if stack else "<top>")

            if nm == "command_buffer::update":
                cb_update_total[0] += 1
                cb_update_total[1] += dur
                cb_update_by_parent[parent_label][0] += 1
                cb_update_by_parent[parent_label][1] += dur
            elif nm == "command_buffer::execute":
                cb_exec_total[0] += 1
                cb_exec_total[1] += dur
                cb_exec_by_parent[parent_label][0] += 1
                cb_exec_by_parent[parent_label][1] += dur
            elif any(k in nm for k in ("MemcpyD2H", "DtoH", "DeviceToHost", "CopyToHost", "StreamSynchronize", "EventSynchronize", "BUFFER_FLUSH")):
                d2h_host_total[0] += 1
                d2h_host_total[1] += dur
                d2h_by_parent[(nm, parent_label)][0] += 1
                d2h_by_parent[(nm, parent_label)][1] += dur
            elif any(k in nm for k in ("DevicePut", "BufferFromHostBuffer", "MemcpyH2D", "HtoD")):
                h2d_host_total[0] += 1
                h2d_host_total[1] += dur

            if re.match(r"(?:while|cond)\.\d+$", nm):
                cond_while_syncs[nm][0] += 1
                cond_while_syncs[nm][1] += dur
            elif nm.startswith("[iter="):
                for anc in reversed(stack):
                    if re.match(r"while\.\d+$", anc["name"]):
                        cond_while_syncs[anc["name"]][0] += 1
                        break

            stack.append(e)

    # --- 2. GPU events: MemcpyD2H, MemcpyD2D, Memset, Kernel launches ---
    gpu_d2h_cnt, gpu_d2h_us = 0, 0.0
    gpu_d2h_by_name = collections.defaultdict(lambda: [0, 0.0])
    gpu_memcpy_other_cnt, gpu_memcpy_other_us = 0, 0.0
    gpu_kernel_cnt, gpu_kernel_us = 0, 0.0
    kernels_by_src = collections.defaultdict(lambda: [0, 0.0])
    kernels_by_name = collections.defaultdict(lambda: [0, 0.0])

    for e in events:
        if e.get("ph") != "X" or e["pid"] not in gpu_pids:
            continue
        nm = e["name"]
        dur = e.get("dur", 0.0)
        args = e.get("args", {})
        hlo_op = args.get("hlo_op", "")
        if "MemcpyD2H" in nm or "DtoH" in nm:
            gpu_d2h_cnt += 1
            gpu_d2h_us += dur
            key = f"{nm} [{hlo_op or args.get('correlation_id', '')}]"
            gpu_d2h_by_name[nm][0] += 1
            gpu_d2h_by_name[nm][1] += dur
        elif "Memcpy" in nm or "Memset" in nm:
            gpu_memcpy_other_cnt += 1
            gpu_memcpy_other_us += dur
        else:
            gpu_kernel_cnt += 1
            gpu_kernel_us += dur
            src = kernel_src.get(nm, "?")
            if src == "?":
                src = kernel_src.get(hlo_op, hlo_op or nm)
            kernels_by_src[src][0] += 1
            kernels_by_src[src][1] += dur
            kernels_by_name[(nm, src)][0] += 1
            kernels_by_name[(nm, src)][1] += dur

    # --- Format report ---
    lines = []
    lines.append(f"# R1.5 Profile Audit: `{os.path.basename(prefix)}` (N={n_steps} steps)")
    lines.append(f"- Trace: `{trace_file}`")
    lines.append(f"- GPU D2H copies (`MemcpyD2H`): **{gpu_d2h_cnt / n_steps:.1f}/step** ({gpu_d2h_us / 1e3 / n_steps:.3f} ms/step)")
    lines.append(f"- GPU other Memcpy/Memset (D2D/H2D/memset): **{gpu_memcpy_other_cnt / n_steps:.1f}/step** ({gpu_memcpy_other_us / 1e3 / n_steps:.3f} ms/step)")
    lines.append(f"- Host `DevicePut`/`BufferFromHostBuffer`/H2D: **{h2d_host_total[0] / n_steps:.1f}/step** ({h2d_host_total[1] / 1e3 / n_steps:.3f} ms/step)")
    lines.append(f"- GPU kernel launches: **{gpu_kernel_cnt / n_steps:.1f}/step** ({gpu_kernel_us / 1e3 / n_steps:.3f} ms/step)")
    lines.append(f"- CUDA-graph `command_buffer::execute`: **{cb_exec_total[0] / n_steps:.1f}/step** ({cb_exec_total[1] / 1e3 / n_steps:.3f} ms/step)")
    lines.append(f"- CUDA-graph `command_buffer::update`: **{cb_update_total[0] / n_steps:.1f}/step** ({cb_update_total[1] / 1e3 / n_steps:.3f} ms/step)")

    lines.append(f"\n## Top {top_k} D2H / Host Predicate-Sync Sources (cond/while evaluations causing D2H predicate readback)")
    lines.append("| # | thunk | syncs/step | host ms/step | source |")
    lines.append("|---:|---|---:|---:|---|")
    for idx, (nm, (cnt, dur)) in enumerate(sorted(cond_while_syncs.items(), key=lambda x: -x[1][0])[:top_k], 1):
        lines.append(f"| {idx} | `{nm}` | {cnt / n_steps:.2f} | {dur / 1e3 / n_steps:.3f} | `{thunk_src.get(nm, '?')}` |")

    lines.append(f"\n## Top {top_k} Host Sync / Flush Events")
    lines.append("| # | event | parent | count/step | host ms/step | parent source |")
    lines.append("|---:|---|---|---:|---:|---|")
    for idx, ((nm, par), (cnt, dur)) in enumerate(sorted(d2h_by_parent.items(), key=lambda x: -x[1][1])[:top_k], 1):
        lines.append(f"| {idx} | `{nm}` | `{par}` | {cnt / n_steps:.2f} | {dur / 1e3 / n_steps:.3f} | `{thunk_src.get(par, '?')}` |")

    lines.append(f"\n## Top {top_k} CUDA-Graph `command_buffer::update` Sources (by host ms/step)")
    lines.append("| # | enclosing thunk | updates/step | host ms/step | source |")
    lines.append("|---:|---|---:|---:|---|")
    for idx, (par, (cnt, dur)) in enumerate(sorted(cb_update_by_parent.items(), key=lambda x: -x[1][1])[:top_k], 1):
        lines.append(f"| {idx} | `{par}` | {cnt / n_steps:.2f} | {dur / 1e3 / n_steps:.3f} | `{thunk_src.get(par, '?')}` |")

    lines.append(f"\n## Top {top_k} Kernel Launch Sources (by launches/step)")
    lines.append("| # | launches/step | GPU ms/step | source |")
    lines.append("|---:|---:|---:|---|")
    for idx, (src, (cnt, dur)) in enumerate(sorted(kernels_by_src.items(), key=lambda x: -x[1][0])[:top_k], 1):
        lines.append(f"| {idx} | {cnt / n_steps:.1f} | {dur / 1e3 / n_steps:.3f} | `{src}` |")

    lines.append(f"\n## Top {top_k} Kernel Launch Sources (by GPU ms/step)")
    lines.append("| # | launches/step | GPU ms/step | source |")
    lines.append("|---:|---:|---:|---|")
    for idx, (src, (cnt, dur)) in enumerate(sorted(kernels_by_src.items(), key=lambda x: -x[1][1])[:top_k], 1):
        lines.append(f"| {idx} | {cnt / n_steps:.1f} | {dur / 1e3 / n_steps:.3f} | `{src}` |")

    return "\n".join(lines) + "\n"


def _record_trace(out_prefix: str, batch_size: int, n_steps: int, cfg: str):
    """Record a jax.profiler trace + HLO dump on the current repo's full-game env.step."""
    import dataclasses
    import jax
    import jax.numpy as jnp
    from jaxcom.compile_utils import auto_configure_compile_cache
    auto_configure_compile_cache()
    from jaxcom.env import JaxComEnv
    from jaxcom.rules import load_openxcom_rules
    from jaxcom.state import EnvParams

    env = JaxComEnv(height=40, width=40, units_per_team=8, enable_fow=True)
    base = EnvParams(rules=load_openxcom_rules())
    excl = {"enable_multi_storey", "enable_elevation"}
    names = [f.name for f in dataclasses.fields(EnvParams) if f.name.startswith("enable_")]
    bai = sorted([n for n in names if n.startswith("enable_brutal_ai_v")], key=lambda s: int(s.rsplit("v", 1)[1]))
    if cfg == "B":
        upd = {n: (n not in excl) and (not n.startswith("enable_brutal_ai_v") or n == bai[-1]) for n in names}
    elif cfg == "A":
        upd = {n: False for n in names}
    else:
        raise ValueError(f"Unknown cfg={cfg}")
    params = base.replace(**upd)

    reset_fn = jax.jit(jax.vmap(lambda k: env.reset(k, params)))
    mask_fn = jax.jit(jax.vmap(lambda s: env.get_action_mask(s, params)))
    step_fn = jax.jit(jax.vmap(lambda k, s, a: env.step(k, s, a, params)))

    k = jax.random.PRNGKey(0)
    k, kr = jax.random.split(k)
    _, st = reset_fn(jax.random.split(kr, batch_size))

    def _pick_acts(key, state):
        m = mask_fn(state)
        kb = jax.random.split(key, batch_size)
        logits = jnp.where(m, jax.vmap(lambda r: jax.random.uniform(r, (m.shape[1],)))(kb), -1e9)
        return jnp.argmax(logits, axis=-1).astype(jnp.int32)

    # Warm up to mid-game state
    for _ in range(30):
        k, ka, ks = jax.random.split(k, 3)
        acts = _pick_acts(ka, st)
        _, st, _, _, _ = step_fn(jax.random.split(ks, batch_size), st, acts)
    jax.block_until_ready(st)

    # Precompute actions + keys for profiled window
    ks_list, act_list = [], []
    st_tmp = st
    for _ in range(n_steps):
        k, ka, ks = jax.random.split(k, 3)
        acts = _pick_acts(ka, st_tmp)
        ks_list.append(jax.random.split(ks, batch_size))
        act_list.append(acts)
    jax.block_until_ready(act_list)

    # Dump compiled HLO
    compiled = step_fn.lower(ks_list[0], st, act_list[0]).compile()
    with open(out_prefix + ".hlo.txt", "w") as f:
        f.write(compiled.as_text())

    # Capture trace
    trace_dir = out_prefix + "_trace"
    jax.profiler.start_trace(trace_dir)
    for ks_i, act_i in zip(ks_list, act_list):
        _, st, _, _, _ = step_fn(ks_i, st, act_i)
    jax.block_until_ready(st)
    jax.profiler.stop_trace()


def main():
    ap = argparse.ArgumentParser(description="R1.5 D2H / kernel / CUDA-graph profiler audit")
    ap.add_argument("--prefix", type=str, help="Existing trace prefix (<prefix>_trace + <prefix>.hlo.txt)")
    ap.add_argument("--record", action="store_true", help="Record a new trace on the current repo first")
    ap.add_argument("--out", type=str, default="/tmp/r1_5_prof", help="Output prefix when using --record")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=str, default="B")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--write-md", type=str, default="", help="Optional path to write Markdown report")
    args = ap.parse_args()

    if args.record:
        _record_trace(args.out, args.batch, args.steps, args.cfg)
        prefix = args.out
    elif args.prefix:
        prefix = args.prefix
    else:
        ap.error("Specify either --prefix <path> or --record")

    report = analyze_trace(prefix, args.steps, top_k=args.top)
    if args.write_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.write_md)), exist_ok=True)
        with open(args.write_md, "w") as f:
            f.write(report)
    print(report)


if __name__ == "__main__":
    main()
