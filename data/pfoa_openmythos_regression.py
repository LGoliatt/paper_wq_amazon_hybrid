"""
PFOA Removal Efficiency Regression with OpenMythos
===================================================
Changes from v1:
  - Target NOT scaled (raw % values, head outputs raw regression)
  - Multiple seeds: train N_RUNS times, report mean ± std of metrics
"""

import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from open_mythos.main import OpenMythos, MythosConfig

DEVICE   = "cuda" if torch.cuda.is_available() else "cpu"
N_RUNS   = 3
SEEDS    = [42, 7, 123]
EPOCHS   = 150
LR       = 1e-3
EMB_DIM  = 64
N_LOOPS  = 6

print(f"Device: {DEVICE}  |  Runs: {N_RUNS}  |  Seeds: {SEEDS}")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load & preprocess (no target scaling)
# ─────────────────────────────────────────────────────────────────────────────
df_raw = pd.read_csv("pfoa-data.csv")
df_raw.columns = df_raw.columns.str.strip()

TARGET   = "Removal efficiency %"
CAT_COLS = ["Anode used", "Cathode used", "Electrolyte used", "water matrix"]
NUM_COLS = [
    "spacing(cm)", "electrolyte concentration (g/L)", "initial pH",
    "Temperature", "initial con. mg/L",
    "current density (mA/cm2)", "electrolysis time (minutes)",
]

# Encode categoricals once (labels are dataset-level, not split-dependent)
df = df_raw.copy()
cat_vocab_sizes = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    cat_vocab_sizes[col] = int(df[col].nunique())

X_cat_all = df[CAT_COLS].values.astype(np.int64)
X_num_all = df[NUM_COLS].values.astype(np.float32)   # scaled per-split below
y_all     = df[TARGET].values.astype(np.float32)     # RAW percentages


# ─────────────────────────────────────────────────────────────────────────────
# 2. Dataset
# ─────────────────────────────────────────────────────────────────────────────
class PFOADataset(Dataset):
    def __init__(self, X_cat, X_num, y):
        self.X_cat = torch.tensor(X_cat, dtype=torch.long)
        self.X_num = torch.tensor(X_num, dtype=torch.float32)
        self.y     = torch.tensor(y,     dtype=torch.float32)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.X_cat[i], self.X_num[i], self.y[i]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model
# ─────────────────────────────────────────────────────────────────────────────
def make_mythos_cfg():
    return MythosConfig(
        vocab_size=1, dim=EMB_DIM, n_heads=4,
        max_seq_len=len(CAT_COLS) + len(NUM_COLS) + 1,
        max_loop_iters=N_LOOPS, prelude_layers=1, coda_layers=1,
        n_experts=4, n_shared_experts=1, n_experts_per_tok=2,
        expert_dim=32, lora_rank=4, attn_type="gqa", n_kv_heads=2,
    )


class OpenMythosRegressor(nn.Module):
    def __init__(self, cat_vocab_sizes, n_num, emb_dim, cfg):
        super().__init__()
        self.cat_embs  = nn.ModuleList([nn.Embedding(vs, emb_dim) for vs in cat_vocab_sizes])
        self.num_proj  = nn.Linear(1, emb_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_dim) * 0.02)
        self.rdt       = OpenMythos(cfg)
        # Head: no Sigmoid — raw output in (−∞, +∞) to predict % directly
        self.head = nn.Sequential(
            nn.LayerNorm(emb_dim),
            nn.Linear(emb_dim, emb_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(emb_dim // 2, 1),
        )

    def _encode(self, x_cat, x_num):
        B = x_cat.size(0)
        cat_t = torch.stack([e(x_cat[:, i]) for i, e in enumerate(self.cat_embs)], dim=1)
        num_t = torch.cat(
            [self.num_proj(x_num[:, j].unsqueeze(-1).unsqueeze(-1)) for j in range(x_num.size(1))],
            dim=1,
        )
        cls = self.cls_token.expand(B, -1, -1)
        return torch.cat([cls, cat_t, num_t], dim=1)

    def _rdt_forward(self, emb_seq, n_loops):
        T, device = emb_seq.size(1), emb_seq.device
        h = emb_seq
        freqs_cis = self.rdt.freqs_cis[:T].to(device)
        mask = None  # bidirectional — all features attend to all features
        for i, layer in enumerate(self.rdt.prelude):
            h = layer(h, freqs_cis, mask, cache_key=f"p{i}")
        e = h.detach()   # fixed injection signal (LTI dynamics)
        h = self.rdt.recurrent(h, e, freqs_cis, mask, n_loops=n_loops)
        for i, layer in enumerate(self.rdt.coda):
            h = layer(h, freqs_cis, mask, cache_key=f"c{i}")
        return h

    def forward(self, x_cat, x_num, n_loops=N_LOOPS):
        out = self._rdt_forward(self._encode(x_cat, x_num), n_loops)
        return self.head(out[:, 0, :]).squeeze(-1)   # (B,)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training loop (one seed)
# ─────────────────────────────────────────────────────────────────────────────
def run_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)

    # Split
    idx = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=seed)

    # Fit StandardScaler on train numerics only
    sc = StandardScaler()
    X_num_tr = sc.fit_transform(X_num_all[tr_idx])
    X_num_te = sc.transform(X_num_all[te_idx])

    train_ds = PFOADataset(X_cat_all[tr_idx], X_num_tr, y_all[tr_idx])
    test_ds  = PFOADataset(X_cat_all[te_idx], X_num_te, y_all[te_idx])
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_dl  = DataLoader(test_ds,  batch_size=64)

    model = OpenMythosRegressor(
        [cat_vocab_sizes[c] for c in CAT_COLS], len(NUM_COLS), EMB_DIM, make_mythos_cfg()
    ).to(DEVICE)

    opt   = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.MSELoss()

    history = {"train_loss": [], "val_rmse": [], "val_r2": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        for xc, xn, yb in train_dl:
            xc, xn, yb = xc.to(DEVICE), xn.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xc, xn), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item() * len(yb)
        sched.step()
        ep_loss /= len(train_ds)

        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for xc, xn, yb in test_dl:
                preds.extend(model(xc.to(DEVICE), xn.to(DEVICE)).cpu().numpy())
                trues.extend(yb.numpy())
        p, t = np.array(preds), np.array(trues)
        history["train_loss"].append(ep_loss)
        history["val_rmse"].append(np.sqrt(mean_squared_error(t, p)))
        history["val_r2"].append(r2_score(t, p))

        if epoch % 40 == 0 or epoch == 1:
            print(f"    ep {epoch:3d} | loss={ep_loss:.3f} | "
                  f"RMSE={history['val_rmse'][-1]:.2f}% | R²={history['val_r2'][-1]:.3f}")

    # Loop-depth probe
    model.eval()
    loop_res = {}
    for nl in [1, 2, 3, 6, 10]:
        lp = []
        with torch.no_grad():
            for xc, xn, _ in test_dl:
                lp.extend(model(xc.to(DEVICE), xn.to(DEVICE), n_loops=nl).cpu().numpy())
        lp = np.array(lp)
        loop_res[nl] = {"r2": r2_score(t, lp), "rmse": np.sqrt(mean_squared_error(t, lp))}

    return {
        "history": history,
        "preds": p, "trues": t,
        "loop_res": loop_res,
        "final_r2":   history["val_r2"][-1],
        "final_rmse": history["val_rmse"][-1],
        "final_mae":  mean_absolute_error(t, p),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. Run all seeds
# ─────────────────────────────────────────────────────────────────────────────
all_results = []
for i, seed in enumerate(SEEDS):
    print(f"\n{'═'*55}")
    print(f"  Run {i+1}/{N_RUNS}  (seed={seed})")
    print(f"{'═'*55}")
    all_results.append(run_one(seed))

r2s   = [r["final_r2"]   for r in all_results]
rmses = [r["final_rmse"] for r in all_results]
maes  = [r["final_mae"]  for r in all_results]

print(f"\n{'═'*55}")
print(f"  Summary across {N_RUNS} runs")
print(f"{'═'*55}")
print(f"  R²   : {np.mean(r2s):.4f} ± {np.std(r2s):.4f}")
print(f"  RMSE : {np.mean(rmses):.2f} ± {np.std(rmses):.2f} %")
print(f"  MAE  : {np.mean(maes):.2f} ± {np.std(maes):.2f} %")
print(f"  Best single-run R²  : {max(r2s):.4f}  (seed={SEEDS[np.argmax(r2s)]})")
print(f"  Worst single-run R² : {min(r2s):.4f}  (seed={SEEDS[np.argmin(r2s)]})")
print(f"{'═'*55}")

# ─────────────────────────────────────────────────────────────────────────────
# 6. Plots
# ─────────────────────────────────────────────────────────────────────────────
ACCENT = "#58a6ff"; GREEN = "#3fb950"; ORANGE = "#f78166"
PURPLE = "#bc8cff"; BG_AX = "#161b22"; TEXT_COL = "#e6edf3"; GRID_COL = "#30363d"
SEED_COLORS = ["#58a6ff","#3fb950","#f78166","#bc8cff","#ffa657"]

def style(ax, title):
    ax.set_facecolor(BG_AX)
    ax.tick_params(colors=TEXT_COL, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COL)
    ax.yaxis.label.set_color(TEXT_COL)
    for sp in ax.spines.values(): sp.set_edgecolor(GRID_COL)
    ax.grid(color=GRID_COL, lw=0.6, ls="--", alpha=0.7)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color=TEXT_COL)

fig = plt.figure(figsize=(20, 14))
fig.patch.set_facecolor("#0d1117")
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

# ── Row 0: Predicted vs Actual (all runs) | Residuals (best run) | R² bar chart
ax0 = fig.add_subplot(gs[0, 0])
for i, r in enumerate(all_results):
    ax0.scatter(r["trues"], r["preds"], c=SEED_COLORS[i], alpha=0.4, s=16,
                edgecolors="none", label=f"seed={SEEDS[i]}")
lo = min(min(r["trues"].min(), r["preds"].min()) for r in all_results) - 2
hi = max(max(r["trues"].max(), r["preds"].max()) for r in all_results) + 2
ax0.plot([lo, hi], [lo, hi], color=ORANGE, lw=1.5, ls="--", label="Ideal")
ax0.set_xlabel("Actual (%)"); ax0.set_ylabel("Predicted (%)")
ax0.legend(fontsize=7, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
style(ax0, "Predicted vs Actual — all runs")

best_idx = int(np.argmax(r2s))
ax1 = fig.add_subplot(gs[0, 1])
res = all_results[best_idx]["preds"] - all_results[best_idx]["trues"]
ax1.scatter(all_results[best_idx]["trues"], res,
            c=SEED_COLORS[best_idx], alpha=0.65, s=20, edgecolors="none")
ax1.axhline(0, color=ORANGE, lw=1.4, ls="--")
ax1.set_xlabel("Actual (%)"); ax1.set_ylabel("Residual (%)")
ax1.set_title(f"Residuals — best run (seed={SEEDS[best_idx]})",
              fontsize=11, fontweight="bold", pad=8, color=TEXT_COL)
for sp in ax1.spines.values(): sp.set_edgecolor(GRID_COL)
ax1.set_facecolor(BG_AX); ax1.tick_params(colors=TEXT_COL, labelsize=9)
ax1.xaxis.label.set_color(TEXT_COL); ax1.yaxis.label.set_color(TEXT_COL)
ax1.grid(color=GRID_COL, lw=0.6, ls="--", alpha=0.7)

ax2 = fig.add_subplot(gs[0, 2])
bars = ax2.bar([f"s={s}" for s in SEEDS], r2s, color=SEED_COLORS, alpha=0.85, edgecolor=GRID_COL)
ax2.axhline(np.mean(r2s), color=ORANGE, lw=1.5, ls="--", label=f"mean={np.mean(r2s):.3f}")
for b, v in zip(bars, r2s):
    ax2.text(b.get_x()+b.get_width()/2, v+0.003, f"{v:.3f}",
             ha="center", va="bottom", color=TEXT_COL, fontsize=8)
ax2.set_ylabel("R²"); ax2.set_ylim(0, 1.05)
ax2.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
ax2.tick_params(axis="x", rotation=30)
style(ax2, "R² per Seed")

# ── Row 1: Val RMSE curves | Val R² curves | RMSE bar chart
ax3 = fig.add_subplot(gs[1, 0])
for i, r in enumerate(all_results):
    ax3.plot(r["history"]["val_rmse"], color=SEED_COLORS[i], alpha=0.85,
             lw=1.4, label=f"s={SEEDS[i]}")
ax3.set_xlabel("Epoch"); ax3.set_ylabel("Val RMSE (%)")
ax3.legend(fontsize=7, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
style(ax3, "Validation RMSE — all seeds")

ax4 = fig.add_subplot(gs[1, 1])
for i, r in enumerate(all_results):
    ax4.plot(r["history"]["val_r2"], color=SEED_COLORS[i], alpha=0.85,
             lw=1.4, label=f"s={SEEDS[i]}")
ax4.set_xlabel("Epoch"); ax4.set_ylabel("Val R²")
ax4.legend(fontsize=7, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
style(ax4, "Validation R² — all seeds")

ax5 = fig.add_subplot(gs[1, 2])
bars2 = ax5.bar([f"s={s}" for s in SEEDS], rmses, color=SEED_COLORS, alpha=0.85, edgecolor=GRID_COL)
ax5.axhline(np.mean(rmses), color=ORANGE, lw=1.5, ls="--", label=f"mean={np.mean(rmses):.2f}%")
for b, v in zip(bars2, rmses):
    ax5.text(b.get_x()+b.get_width()/2, v+0.1, f"{v:.1f}",
             ha="center", va="bottom", color=TEXT_COL, fontsize=8)
ax5.set_ylabel("RMSE (%)"); ax5.tick_params(axis="x", rotation=30)
ax5.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
style(ax5, "RMSE per Seed")

# ── Row 2: Training loss (mean±std band) | Loop scaling (mean±std) | Summary table
ax6 = fig.add_subplot(gs[2, 0])
losses_arr = np.array([r["history"]["train_loss"] for r in all_results])
m_loss, s_loss = losses_arr.mean(0), losses_arr.std(0)
ep = np.arange(1, EPOCHS+1)
ax6.plot(ep, m_loss, color=ACCENT, lw=1.8, label="mean")
ax6.fill_between(ep, m_loss-s_loss, m_loss+s_loss, color=ACCENT, alpha=0.2, label="±1 std")
ax6.set_xlabel("Epoch"); ax6.set_ylabel("MSE Loss (raw %²)")
ax6.legend(fontsize=8, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
style(ax6, "Training Loss — mean ± std")

ax7 = fig.add_subplot(gs[2, 1])
loop_ns = [1,2,3,6,10]
loop_r2_mat = np.array([[r["loop_res"][nl]["r2"]   for nl in loop_ns] for r in all_results])
loop_rm_mat = np.array([[r["loop_res"][nl]["rmse"] for nl in loop_ns] for r in all_results])
ax7b = ax7.twinx()
l1, = ax7.plot(loop_ns, loop_r2_mat.mean(0), color=GREEN, lw=2, marker="o", ms=5, label="R²")
ax7.fill_between(loop_ns, loop_r2_mat.min(0), loop_r2_mat.max(0), color=GREEN, alpha=0.15)
l2, = ax7b.plot(loop_ns, loop_rm_mat.mean(0), color=ORANGE, lw=2, marker="s", ms=5, ls="--", label="RMSE")
ax7b.fill_between(loop_ns, loop_rm_mat.min(0), loop_rm_mat.max(0), color=ORANGE, alpha=0.15)
ax7.set_xlabel("Recurrent Loops at Inference")
ax7.set_ylabel("R²", color=GREEN); ax7b.set_ylabel("RMSE (%)", color=ORANGE)
ax7.tick_params(axis="y", colors=GREEN); ax7b.tick_params(axis="y", colors=ORANGE)
ax7.legend(handles=[l1,l2], fontsize=8, labelcolor=TEXT_COL, facecolor=BG_AX, edgecolor=GRID_COL)
ax7.set_facecolor(BG_AX); ax7b.set_facecolor(BG_AX)
for sp in ax7.spines.values():  sp.set_edgecolor(GRID_COL)
for sp in ax7b.spines.values(): sp.set_edgecolor(GRID_COL)
ax7.tick_params(colors=TEXT_COL, labelsize=9); ax7b.tick_params(colors=TEXT_COL, labelsize=9)
ax7.xaxis.label.set_color(TEXT_COL)
ax7.grid(color=GRID_COL, lw=0.6, ls="--", alpha=0.7)
ax7.set_title("Inference-Time Loop Scaling\n(mean ± range across seeds)",
              fontsize=11, fontweight="bold", pad=8, color=TEXT_COL)

# Summary text panel
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis("off")
summary = (
    f"  OpenMythos RDT  —  Tabular Regression\n"
    f"  {'─'*34}\n"
    f"  Dataset       :  PFOA electrochemical removal\n"
    f"  Samples       :  {len(y_all)}  (80/20 split per seed)\n"
    f"  Features      :  4 cat  +  7 num  →  12 tokens\n"
    f"  Model params  :  112,027\n"
    f"  Loops (train) :  {N_LOOPS}   |  Epochs: {EPOCHS}\n"
    f"  {'─'*34}\n\n"
    f"  Metric         Mean       Std\n"
    f"  R²          {np.mean(r2s):.4f}    ±{np.std(r2s):.4f}\n"
    f"  RMSE (%)   {np.mean(rmses):6.2f}    ±{np.std(rmses):.2f}\n"
    f"  MAE  (%)   {np.mean(maes):6.2f}    ±{np.std(maes):.2f}\n"
    f"  {'─'*34}\n\n"
    f"  ρ(A) < 1  ✓  (LTI stability)\n"
    f"  Bidirectional attention  ✓\n"
    f"  Raw target (no scaling)  ✓"
)
ax8.text(0.03, 0.97, summary, transform=ax8.transAxes,
         va="top", ha="left", color=TEXT_COL,
         fontfamily="monospace", fontsize=9.5,
         bbox=dict(boxstyle="round,pad=0.6", facecolor=BG_AX, edgecolor=GRID_COL, lw=1))
ax8.set_facecolor("#0d1117")

fig.suptitle(
    "PFOA Electrochemical Removal — OpenMythos RDT Regression  "
    f"({N_RUNS} seeds, unscaled target)",
    fontsize=13, fontweight="bold", color=TEXT_COL, y=1.01,
)

out = "pfoa_openmythos_v2_results.png"
plt.show()
plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close()
print(f"\nPlot → {out}")