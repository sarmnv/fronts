"""Technological mapping of saved rounding-study networks.

Drives the prefix_fronts wd_map pipeline (sim -> yosys structural lift ->
mockturtle emap -> OpenSTA -> iverilog exhaustive check) on the FULL
compressor-tree multiplier whose final adder the profile belongs to.
Our rounding study uses the adder of a 4x4 multiplier (adder width N=8,
profiles from wd_profiles_n8.json), so the compressor tree here is
CompressorTree(4, ...); only the adder rows change between variants.
All pipeline helpers are imported from the wd_map research script.

    ulimit -v 8388608 && MPLBACKEND=Agg .venv/bin/python \
        experiments/rounding/tech_map.py            # one-network probe
    ... tech_map.py --all                           # full batch (long!)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "out_map"
sys.path.insert(0, "/home/work/DSE/prefix_fronts/src")
sys.path.insert(0, "/home/work/DSE/prefix_fronts/scripts")

from multipliers.compressors import CompressorTree          # noqa: E402
from multipliers.simulate import verify                     # noqa: E402
from multipliers.verilog import multiplier_verilog          # noqa: E402
import wd_map as W                                          # noqa: E402

MULT_N = 4                       # multiplier size; final adder N = 8
PROFILES = ["wallace_nangate45", "wallace_asap7",
            "dadda_nangate45", "dadda_asap7"]
VARIANTS = ["original", "ceil", "floor", "nearest"]


def testbench(n: int) -> str:
    W2 = 2 * n
    return f"""`timescale 1ns/1ps
module tb;
  reg [{n-1}:0] a, b; wire [{W2-1}:0] p; integer i, j, bad;
  mult dut(.a(a), .b(b), .product(p));
  initial begin
    bad = 0;
    for (i = 0; i < {1 << n}; i = i + 1)
      for (j = 0; j < {1 << n}; j = j + 1) begin
        a = i; b = j; #1;
        if (p !== i * j) begin
          if (bad < 5) $display("FAIL a=%0d b=%0d p=%0d exp=%0d", i, j, p, i * j);
          bad = bad + 1;
        end
      end
    if (bad == 0) $display("ALL PASS"); else $display("FAILURES: %0d", bad);
    $finish;
  end
endmodule
"""


def map_one_n(pdk: str, kind: str, role: str, rows, outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tree = CompressorTree(MULT_N, kind, d_FA=Fraction(1),
                          d_HA=W.PDK_D_HA[pdk], d_pg=W.PDK_D_HA[pdk])
    (outdir / "mult.v").write_text(
        multiplier_verilog(tree, rows, name="mult"))
    (outdir / "fa_ha_behavioral.v").write_text(W.FA_HA_BEHAVIORAL)

    pairs = [(x, y) for x in range(1 << MULT_N) for y in range(1 << MULT_N)]
    checked, fails = verify(tree, rows, pairs)
    log = {"pdk": pdk, "tree": kind, "role": role,
           "sim_checked": checked, "sim_ok": not fails}
    if fails:
        log["sim_failures"] = fails[:5]
        (outdir / "result.json").write_text(json.dumps(log, indent=1))
        return log

    r = W.run(["yosys", "-p",
               "read_verilog fa_ha_behavioral.v mult.v; hierarchy -top mult; "
               "flatten; opt_clean; aigmap; write_aiger mult.aig"], outdir)
    (outdir / "yosys.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (outdir / "mult.aig").exists():
        log["error"] = "yosys lift failed"
        (outdir / "result.json").write_text(json.dumps(log, indent=1))
        return log

    r = W.run([W.MT, "mult.aig", W.GENLIB[pdk], "mapped.v",
               "--stats", "stats.json", "--top", "mult",
               "--input-names", f"a:{MULT_N},b:{MULT_N}",
               "--output-names", f"product:{2 * MULT_N}"], outdir)
    (outdir / "emap.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0 or not (outdir / "mapped.v").exists():
        log["error"] = "emap failed"
        (outdir / "result.json").write_text(json.dumps(log, indent=1))
        return log
    stats = json.loads((outdir / "stats.json").read_text())
    log["emap_area"] = stats.get("emap_area")
    log["emap_delay"] = stats.get("emap_delay")

    mapped_v = (outdir / "mapped.v").read_text()
    (outdir / "cell_models.v").write_text(
        W.cell_models_for(mapped_v, W.GENLIB[pdk]))
    (outdir / "tb.v").write_text(testbench(MULT_N))
    r = W.run(["iverilog", "-o", "tb.out", "cell_models.v", "mapped.v",
               "tb.v"], outdir)
    if r.returncode == 0:
        r = W.run(["vvp", "tb.out"], outdir, timeout=900)
        (outdir / "iverilog.log").write_text(r.stdout + r.stderr)
        log["iverilog_ok"] = "ALL PASS" in r.stdout
    else:
        log["iverilog_ok"] = False
        (outdir / "iverilog_compile.log").write_text(r.stderr)

    (outdir / "sta.tcl").write_text(
        W.STA_TCL.format(lib=W.AUGLIB[pdk],
                         v=(outdir / "mapped.v").resolve()))
    r = W.run(["sta", "-no_init", "-no_splash", "-exit", "sta.tcl"], outdir)
    (outdir / "sta.log").write_text(r.stdout + r.stderr)
    m = re.search(r"^\s+([\d.]+)\s+data arrival time", r.stdout, re.M)
    if m:
        log["sta_delay"] = float(m.group(1))
    log["sec"] = round(time.time() - t0, 1)
    (outdir / "result.json").write_text(json.dumps(log, indent=1))
    return log


def main(probe: bool = True) -> None:
    jobs = []
    for name in PROFILES:
        tree, pdk = name.split("_", 1)
        for tag in VARIANTS:
            rec = json.loads(
                (ROOT / "out" / f"networks_{name}__{tag}.json").read_text())
            for pi, pt in enumerate(rec["points"]):
                for ni, rows in enumerate(pt["networks"]):
                    jobs.append((name, tree, pdk, tag, pi, ni,
                                 pt["D"], pt["size"], rows))
    print(f"{len(jobs)} mapping jobs total", flush=True)
    if probe:
        jobs = jobs[:1]
    results = []
    for name, tree, pdk, tag, pi, ni, D_abs, size, rows in jobs:
        outdir = OUT / pdk / f"{name}__{tag}_p{pi}n{ni}"
        res_file = outdir / "result.json"
        t0 = time.monotonic()
        if res_file.exists():
            log = json.loads(res_file.read_text())
        else:
            log = map_one_n(pdk, tree, f"{tag}_p{pi}n{ni}", rows, outdir)
        dt = time.monotonic() - t0
        log.update({"profile": name, "variant": tag, "point": pi, "net": ni,
                    "D_abstract": D_abs, "size": size, "map_s": round(dt, 1)})
        results.append(log)
        print(f"{name} {tag} p{pi}n{ni}: sta_delay={log.get('sta_delay')} "
              f"emap_area={log.get('emap_area')} sim={log.get('sim_ok')} "
              f"iverilog={log.get('iverilog_ok')} [{dt:.1f}s]", flush=True)
    (OUT / "tech_map_results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(probe="--all" not in sys.argv)
