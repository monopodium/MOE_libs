import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
d = json.load(open(sys.argv[1])); out = sys.argv[2]
keys = list(d.keys())
lab = [k.replace("reasoning@max30000_decl", "declared 30K").replace(" c", "\nc") for k in keys]
B, E = "#8a8f98", "#2f6fdf"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8", "axes.grid": True, "grid.color": "#ececec", "axes.axisbelow": True})
def bars(metric, title, ylabel, fname, pct=True):
    b = np.array([d[k]["base"][metric] for k in keys]); e = np.array([d[k]["epa"][metric] for k in keys])
    x = np.arange(len(keys)); w = 0.38
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=200)
    ax.bar(x - w/2 - 0.01, b, w, color=B, label="Baseline: MegaMoE, mem 0.915 (KV 578K tokens, max 50 running)")
    ax.bar(x + w/2 + 0.01, e, w, color=E, label="EPA β = 6, mem 0.935 (KV 687K tokens, max 60 running)")
    if pct:
        for i in range(len(keys)):
            r = e[i]/b[i] - 1
            ax.text(x[i] + w/2, e[i], (f"{100*r:+.0f}%" if abs(r) >= 0.005 else "0%") if abs(r) < 1 else f"{e[i]/b[i]:.1f}×", ha="center", va="bottom", fontsize=9, color="#333")
    ax.set_xticks(x, lab, fontsize=9.5); ax.set_ylabel(ylabel); ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(b.max(), e.max())*1.3); ax.legend(frameon=False, loc="upper right", fontsize=9.5); ax.grid(axis="x", visible=False)
    fig.text(0.01, 0.01, "SGLang 0.5.22, Kimi-K3, 8 GPUs (TP 8, EP 8), online closed loop, 8-GPU total. 1 run per point.", fontsize=8.5, color="#666")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{out}/{fname}"); plt.close(fig)
bars("out", "SGLang Kimi-K3: output throughput, EPA vs baseline", "output tok/s (8 GPUs)", "k3_1_output.png")
bars("good", "SGLang Kimi-K3: goodput (TTFT ≤ 5 s, TPOT ≤ 100 ms)", "goodput tok/s (8 GPUs)", "k3_2_goodput.png")
# TTFT p50, log
b = [d[k]["base"]["ttft50"] for k in keys]; e = [d[k]["epa"]["ttft50"] for k in keys]
x = np.arange(len(keys)); w = 0.38
fig, ax = plt.subplots(figsize=(13, 5.2), dpi=200)
ax.bar(x - w/2 - 0.01, b, w, color=B, label="Baseline"); ax.bar(x + w/2 + 0.01, e, w, color=E, label="EPA β = 6")
ax.set_yscale("log"); ax.axhline(5, color="#d0453a", lw=1.2, ls="--"); ax.text(len(keys)-0.5, 5.4, "SLO 5 s", color="#d0453a", ha="right", fontsize=9)
ax.set_xticks(x, lab, fontsize=9.5); ax.set_ylabel("TTFT p50 (s, log)"); ax.set_title("SGLang Kimi-K3: time to first token (mostly queueing)", loc="left", fontsize=14, fontweight="bold")
ax.legend(frameon=False, loc="upper left"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{out}/k3_3_ttft.png"); plt.close(fig)
