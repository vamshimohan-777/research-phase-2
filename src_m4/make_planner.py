"""A static planning page: what a transcriptomic rescue experiment can resolve.

For each of the 26 neurodevelopmental signatures of the paper and a chosen
number of units per group, the page shows the predicted separation of
rescued from unrescued genes, the share of genes passing FDR < 0.05, the
floor and ceiling of each criterion, and (from run_design_table.py) how much
of a refractory list would in truth be rescued. Everything is precomputed
from the paper's result tables and embedded, so the page runs offline.

    python make_planner.py  ->  tool/planner.html
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import ROOT, TABDIR

RULES = ("direction", "ratio", "venn", "reversal")
RULE_LAB = {"direction": "moved toward healthy (any amount)",
            "ratio": "half or more of the effect recovered",
            "venn": "no longer significantly different from healthy",
            "reversal": "significantly moved toward healthy"}


def clean(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), 4)


def build():
    cur = pd.read_csv(TABDIR / "ndd_corpus_curation.csv")
    cur = cur[cur["decision"] == "include"].set_index("gse")
    dc = pd.read_csv(TABDIR / "design_curve_ndd_raw.csv")
    dt = (pd.read_csv(TABDIR / "design_table.csv")
          if (TABDIR / "design_table.csv").exists() else None)
    sigs = []
    for gse, sub in dc.groupby("gse"):
        if gse not in cur.index:
            continue
        r = cur.loc[gse]
        rows = {}
        for _, x in sub.sort_values("n").iterrows():
            rows[int(x["n"])] = dict(
                auc_p05=clean(x["auc_ratio_p05"]),
                auc_fdr=clean(x["auc_ratio_gated"]),
                frac_fdr=clean(x["frac_gated"]),
                **{f"{g}_{rule}_{s}": clean(x[f"cr_{g}_{rule}_{s}"])
                   for g in ("p05", "fdr05") for rule in RULES
                   for s in ("n", "c")})
        lists = {}
        if dt is not None:
            for _, x in dt[dt["gse"] == gse].iterrows():
                lists.setdefault(int(x["n"]), {})[f"{x['prevalence']:g}"] = \
                    dict(p05=clean(x["p05_list_rescued"]),
                         fdr=clean(x["fdr05_list_rescued"]),
                         eb=clean(x["eb_list_rescued"]),
                         eb_n=clean(x["eb_list_n"]))
        sigs.append(dict(gse=gse, disorder=str(r["disorder"]),
                         model=str(r["model"]), category=str(r["category"]),
                         rows=rows, lists=lists))
    sigs.sort(key=lambda s: (s["category"] != "idiopathic autism",
                             s["disorder"]))
    return sigs


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Rescue experiment planner</title>
<style>
:root{--bg:#fbfaf7;--fg:#1b1b19;--muted:#5f5e5a;--line:#dddbd4;--card:#ffffff;
--acc:#c2541f;--good:#2a6fb8;--warn:#a1371a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#171716;
--fg:#ecebe6;--muted:#a3a29c;--line:#3a3935;--card:#201f1d;--acc:#f08a52;
--good:#7fb2ea;--warn:#f0907a}}
:root[data-theme="dark"]{--bg:#171716;--fg:#ecebe6;--muted:#a3a29c;--line:#3a3935;
--card:#201f1d;--acc:#f08a52;--good:#7fb2ea;--warn:#f0907a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:1.4rem;margin:0 0 4px}p.lead{color:var(--muted);margin:0 0 20px}
.controls{display:flex;flex-wrap:wrap;gap:12px;margin-bottom:18px}
label{display:flex;flex-direction:column;font-size:.85rem;color:var(--muted);
gap:4px;flex:1 1 240px}select{font:inherit;padding:6px 8px;border:1px solid
var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:14px 16px;margin-bottom:14px}.card h2{font-size:1rem;margin:0 0 8px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
gap:10px}.kpi{border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.kpi b{display:block;font-size:1.35rem}.kpi span{color:var(--muted);
font-size:.8rem}table{width:100%;border-collapse:collapse;font-size:.88rem}
td,th{padding:5px 6px;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}th{color:var(--muted);
font-weight:600}.verdict{font-weight:600}.ok{color:var(--good)}
.no{color:var(--warn)}svg text{fill:var(--muted);font-size:11px}
.foot{color:var(--muted);font-size:.8rem;margin-top:18px}
</style></head><body><main>
<h1>Rescue experiment planner</h1>
<p class="lead">What a transcriptomic rescue experiment of a given size can
resolve, predicted from 26 public neurodevelopmental datasets.</p>
<div class="controls">
<label>Disease signature (closest to your model)<select id="sig"></select></label>
<label>Units per group<select id="n"></select></label>
</div>
<div class="card"><h2>Gene-level resolution</h2><div class="kpis" id="kpis">
</div><p id="verdict" class="verdict"></p><svg id="chart" viewBox="0 0 640 200"
width="100%" role="img" aria-label="Predicted separation by units per group">
</svg></div>
<div class="card"><h2>What an untreated group would be credited with</h2>
<table id="floors"></table></div>
<div class="card"><h2>How much of a refractory list would be rescued in truth
</h2><table id="lists"></table><p class="foot" id="listnote"></p></div>
<p class="foot">Predictions simulate experiments from the distribution of true
disease effects estimated from each dataset; see the paper's Methods. A
separation (AUC) of 0.80 was fixed in advance as reliable.</p>
</main><script>
const S = __DATA__;
const RULES = __RULES__;
const sel = document.getElementById("sig"), nsel = document.getElementById("n");
S.forEach((s, i) => {const o = document.createElement("option"); o.value = i;
  o.textContent = (s.category === "idiopathic autism" ? "Idiopathic autism" :
  s.disorder) + " - " + s.model + " (" + s.gse + ")"; sel.appendChild(o);});
const pct = v => v == null ? "-" : Math.round(v * 100) + "%";
const f2 = v => v == null ? "-" : v.toFixed(2);
function fillN() {const s = S[sel.value]; const keep = nsel.value;
  nsel.innerHTML = ""; Object.keys(s.rows).forEach(k => {
  const o = document.createElement("option"); o.value = k; o.textContent = k;
  nsel.appendChild(o);}); nsel.value = s.rows[keep] ? keep :
  (s.rows[4] ? "4" : Object.keys(s.rows)[0]);}
function render() {const s = S[sel.value], n = nsel.value, r = s.rows[n];
  const kp = document.getElementById("kpis");
  kp.innerHTML = `<div class="kpi"><b>${f2(r.auc_p05)}</b><span>separation,
  disease genes at p &lt; 0.05</span></div><div class="kpi"><b>${f2(r.auc_fdr)}
  </b><span>separation, genes at FDR &lt; 0.05</span></div><div class="kpi">
  <b>${r.frac_fdr == null ? "-" : (r.frac_fdr * 100).toFixed(2) + "%"}</b>
  <span>genes passing FDR &lt; 0.05</span></div>`;
  const v = document.getElementById("verdict");
  const okF = r.auc_fdr != null && r.auc_fdr >= 0.8 && r.frac_fdr * 15000 >= 30;
  const okP = r.auc_p05 != null && r.auc_p05 >= 0.8;
  v.className = "verdict " + (okF ? "ok" : "no");
  v.textContent = okF ? "Gene-level calls are feasible at this size with " +
    "FDR selection." : okP ? "Calls among p < 0.05 genes reach 0.80, but " +
    "too few genes pass FDR: plan replication or more units." :
    "Gene-level calls are not reliable at this size: plan a " +
    "signature-level reading.";
  const fl = document.getElementById("floors");
  fl.innerHTML = "<tr><th>Criterion</th><th>Floor, p &lt; 0.05</th><th>" +
    "Ceiling, p &lt; 0.05</th><th>Floor, FDR</th><th>Ceiling, FDR</th></tr>" +
    Object.keys(RULES).map(k => `<tr><td>${RULES[k]}</td><td>${pct(r["p05_" +
    k + "_n"])}</td><td>${pct(r["p05_" + k + "_c"])}</td><td>${pct(r["fdr05_" +
    k + "_n"])}</td><td>${pct(r["fdr05_" + k + "_c"])}</td></tr>`).join("");
  const li = document.getElementById("lists"), L = s.lists[n];
  if (!L) {li.innerHTML = ""; document.getElementById("listnote").textContent =
    "Refractory-list predictions are tabulated at 2, 3, 4, 6, 8 and 12 " +
    "units per group."; } else {document.getElementById("listnote")
    .textContent = "Share of the list that was in truth rescued; the " +
    "empirical-Bayes list targets 10%. A dash means no list (fewer than ten " +
    "genes).";
  li.innerHTML = "<tr><th>Truly refractory genes</th><th>List at p &lt; 0.05" +
    "</th><th>List at FDR</th><th>Empirical-Bayes list</th><th>EB list size" +
    "</th></tr>" + Object.keys(L).map(k => `<tr><td>${Math.round(k * 100)}%` +
    `</td><td>${pct(L[k].p05)}</td><td>${pct(L[k].fdr)}</td><td>${pct(L[k].eb)}` +
    `</td><td>${L[k].eb_n == null ? "-" : L[k].eb_n}</td></tr>`).join("");}
  chart(s);}
function chart(s) {const svg = document.getElementById("chart");
  const ns = Object.keys(s.rows).map(Number), W = 640, H = 200, L = 46, B = 30;
  const x = n => L + (Math.log(n) - Math.log(2)) / (Math.log(24) -
    Math.log(2)) * (W - L - 16), y = v => H - B - (v - 0.4) / 0.6 * (H - B - 10);
  let g = `<line x1="${L}" x2="${W - 16}" y1="${y(0.8)}" y2="${y(0.8)}"
    stroke="currentColor" stroke-dasharray="4 3" opacity=".4"/>`;
  [0.4, 0.6, 0.8, 1.0].forEach(t => g += `<text x="${L - 8}" y="${y(t) + 4}"
    text-anchor="end">${t.toFixed(1)}</text>`);
  ns.forEach(n => g += `<text x="${x(n)}" y="${H - 10}" text-anchor="middle">
    ${n}</text>`);
  for (const [key, col] of [["auc_p05", "var(--acc)"], ["auc_fdr",
      "var(--good)"]]) {const pts = ns.filter(n => s.rows[n][key] != null)
      .map(n => `${x(n)},${y(Math.max(0.4, s.rows[n][key]))}`);
    if (pts.length) g += `<polyline fill="none" stroke="${col}"
      stroke-width="2" points="${pts.join(" ")}"/>`;}
  g += `<text x="${W - 16}" y="16" text-anchor="end">orange: p &lt; 0.05;
    blue: FDR &lt; 0.05</text>`;
  svg.innerHTML = g;}
sel.onchange = () => {fillN(); render();}; nsel.onchange = render;
fillN(); render();
</script></body></html>
"""


def main():
    sigs = build()
    out = ROOT / "tool" / "planner.html"
    html = (PAGE.replace("__DATA__", json.dumps(sigs, separators=(",", ":")))
            .replace("__RULES__", json.dumps(RULE_LAB)))
    out.write_text(html, encoding="utf-8")
    print(f"{len(sigs)} signatures -> {out}")


if __name__ == "__main__":
    main()
