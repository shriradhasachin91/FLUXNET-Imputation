# ============================================================
# FLUXNET RECONSTRUCTION PIPELINE
# SWC + NEE + GPP + RECO + LE + H + TA + VPD
# PUBLICATION READY — BOLD FONTS
# ============================================================

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torch.utils.data import Dataset, DataLoader

# ============================================================
# SETTINGS
# ============================================================

DATA_PATH  = r"C:\Users\sachin budakoti\Downloads\network2\SCANDIVIAN_DATA\FLUXNET_PROCESSED\FLUXNET_ANALYSIS\scaled_dataset.csv"
OUTPUT_DIR = r"C:\Users\sachin budakoti\Downloads\network2\SCANDIVIAN_DATA\FLUXNET_PROCESSED\FLUXNET_ANALYSIS\SWC_DL_RESULTS"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# ============================================================
# GLOBAL PUBLICATION STYLE — BOLD
# ============================================================

plt.rcParams.update({
    'font.family':          'Arial',
    'font.size':            12,
    'font.weight':          'bold',
    'axes.titleweight':     'bold',
    'axes.labelweight':     'bold',
    'axes.linewidth':       1.3,
    'axes.spines.top':      False,
    'axes.spines.right':    False,
    'xtick.direction':      'in',
    'ytick.direction':      'in',
    'xtick.major.size':     5,
    'ytick.major.size':     5,
    'xtick.minor.size':     3,
    'ytick.minor.size':     3,
    'xtick.minor.visible':  True,
    'ytick.minor.visible':  True,
    'xtick.major.width':    1.2,
    'ytick.major.width':    1.2,
    'xtick.labelsize':      11,
    'ytick.labelsize':      11,
    'legend.fontsize':      10,
    'legend.framealpha':    0.9,
    'figure.dpi':           150,
    'savefig.dpi':          300,
    'savefig.bbox':         'tight',
    'savefig.facecolor':    'white',
})

# ============================================================
# COLOR SCHEMES
# ============================================================

MODEL_COLORS = {
    'DAE':                '#2166ac',
    'VAE':                '#4dac26',
    'Transformer':        '#f1a340',
    'Physics Transformer':'#b2182b',
}

VAR_COLORS = {
    'SWC':  '#1a9850',
    'NEE':  '#2166ac',
    'GPP':  '#d73027',
    'RECO': '#8856a7',
    'LE':   '#e08214',
    'H':    '#41b6c4',
    'TA':   '#c51b7d',
    'VPD':  '#7fbc41',
}

PANEL_LABELS = [f'({chr(97+i)})' for i in range(40)]

# ============================================================
# LOAD DATA
# ============================================================

df        = pd.read_csv(DATA_PATH)
variables = list(df.columns)
X         = df.values.astype(np.float32)

print("\nVariables:", variables)

# ============================================================
# VARIABLE INDICES
# ============================================================

SWC_IDX  = variables.index("SWC_F_MDS_1")
NEE_IDX  = variables.index("NEE_VUT_REF")
GPP_IDX  = variables.index("GPP_NT_VUT_REF")
RECO_IDX = variables.index("RECO_NT_VUT_REF")
LE_IDX   = variables.index("LE_F_MDS")
H_IDX    = variables.index("H_F_MDS")
TA_IDX   = variables.index("TA_F")
VPD_IDX  = variables.index("VPD_F")

# All target variable indices and labels
TARGET_VARS = [
    (SWC_IDX,  'SWC'),
    (NEE_IDX,  'NEE'),
    (GPP_IDX,  'GPP'),
    (RECO_IDX, 'RECO'),
    (LE_IDX,   'LE'),
    (H_IDX,    'H'),
    (TA_IDX,   'TA'),
    (VPD_IDX,  'VPD'),
]

print(f"SWC  index: {SWC_IDX}")
print(f"NEE  index: {NEE_IDX}")
print(f"GPP  index: {GPP_IDX}")
print(f"RECO index: {RECO_IDX}")
print(f"LE   index: {LE_IDX}")
print(f"H    index: {H_IDX}")
print(f"TA   index: {TA_IDX}")
print(f"VPD  index: {VPD_IDX}")

# ============================================================
# MISSINGNESS RATES
# SWC: 58%  |  Others: 20%
# ============================================================

MISSING_RATES = {
    SWC_IDX:  0.58,
    RECO_IDX: 0.203,
    LE_IDX:   0.200,
    H_IDX:    0.197,
    TA_IDX:   0.201,
    VPD_IDX:  0.197,
    NEE_IDX:  0.20,
    GPP_IDX:  0.20,
}

np.random.seed(42)
missing_mask = np.zeros_like(X, dtype=bool)

for i in range(X.shape[1]):
    rate = MISSING_RATES.get(i, 0.20)
    missing_mask[:, i] = np.random.rand(X.shape[0]) < rate

X_missing          = X.copy()
X_missing[missing_mask] = np.nan
X_true             = X.copy()

print("\nMissingness Summary:")
for i, var in enumerate(variables):
    pct = np.sum(missing_mask[:, i]) / len(missing_mask[:, i]) * 100
    print(f"  {var}: {pct:.1f}%")

# ============================================================
# MEAN IMPUTATION
# ============================================================

col_means       = np.nanmean(X_missing, axis=0)
inds            = np.where(np.isnan(X_missing))
X_missing[inds] = np.take(col_means, inds[1])

# ============================================================
# TRAIN/TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_missing, X_true, test_size=0.2, random_state=42
)

# ============================================================
# DATASET
# ============================================================

class FluxDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = FluxDataset(X_train, y_train)
test_dataset  = FluxDataset(X_test,  y_test)
train_loader  = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=128)

# ============================================================
# MODELS
# ============================================================

class DAE(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),       nn.ReLU(),
            nn.Linear(128, 64),        nn.ReLU(),
            nn.Linear(64, 32)
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64),         nn.ReLU(),
            nn.Linear(64, 128),        nn.ReLU(),
            nn.Linear(128, 256),       nn.ReLU(),
            nn.Linear(256, input_dim)
        )
    def forward(self, x):
        return self.decoder(self.encoder(x))

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32):
        super().__init__()
        self.fc1    = nn.Linear(input_dim, 256)
        self.fc2    = nn.Linear(256, 128)
        self.mu     = nn.Linear(128, latent_dim)
        self.logvar = nn.Linear(128, latent_dim)
        self.fc3    = nn.Linear(latent_dim, 128)
        self.fc4    = nn.Linear(128, 256)
        self.fc5    = nn.Linear(256, input_dim)
    def encode(self, x):
        h = torch.relu(self.fc2(torch.relu(self.fc1(x))))
        return self.mu(h), self.logvar(h)
    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    def decode(self, z):
        return self.fc5(torch.relu(self.fc4(torch.relu(self.fc3(z)))))
    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

class TransformerModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.embedding   = nn.Linear(input_dim, 128)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=128, nhead=8, batch_first=True, dropout=0.1),
            num_layers=3)
        self.fc = nn.Linear(128, input_dim)
    def forward(self, x):
        x = self.embedding(x.unsqueeze(1))
        return self.fc(self.transformer(x)[:, -1, :])

class PhysicsTransformer(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.embedding   = nn.Linear(input_dim, 128)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=128, nhead=8, batch_first=True),
            num_layers=4)
        self.fc = nn.Linear(128, input_dim)
    def forward(self, x):
        x = self.embedding(x.unsqueeze(1))
        return self.fc(self.transformer(x)[:, -1, :])

# ============================================================
# LOSS FUNCTIONS
# ============================================================

def weighted_mse_loss(preds, targets, swc_weight=5.0):
    weights = torch.ones_like(targets)
    weights[:, SWC_IDX] = swc_weight
    return torch.mean(weights * (preds - targets) ** 2)

def physics_loss(preds):
    # NEE = RECO - GPP  (carbon balance)
    residual_c = preds[:, NEE_IDX] - (preds[:, RECO_IDX] - preds[:, GPP_IDX])
    # LE + H should correlate with available energy (soft constraint)
    residual_e = torch.mean((preds[:, LE_IDX] + preds[:, H_IDX]) ** 2) * 0.01
    return torch.mean(residual_c ** 2) + residual_e

# ============================================================
# TRAINING
# ============================================================

def train_model(model, train_loader, epochs=100):
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    history   = []
    model.train()
    for epoch in range(epochs):
        total = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            out = model(X_b)
            if isinstance(out, tuple):
                recon, mu, logvar = out
                loss = weighted_mse_loss(recon, y_b) + \
                       0.001 * (-0.5 * torch.mean(
                           1 + logvar - mu.pow(2) - logvar.exp()))
            else:
                loss = weighted_mse_loss(out, y_b)
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total)
        print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {total:.4f}")
    return history

def train_physics_model(model, train_loader, epochs=100):
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    history   = []
    model.train()
    for epoch in range(epochs):
        total = 0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(DEVICE), y_b.to(DEVICE)
            optimizer.zero_grad()
            preds = model(X_b)
            loss  = weighted_mse_loss(preds, y_b) + \
                    0.1 * physics_loss(preds)
            loss.backward()
            optimizer.step()
            total += loss.item()
        history.append(total)
        print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {total:.4f}")
    return history

# ============================================================
# EVALUATION — all 8 variables
# ============================================================

def evaluate_model(model, test_loader, name):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for X_b, y_b in test_loader:
            out = model(X_b.to(DEVICE))
            if isinstance(out, tuple):
                out = out[0]
            preds.append(out.cpu().numpy())
            trues.append(y_b.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)

    results = {}
    print(f"\n  {'='*45}")
    print(f"  {name}")
    print(f"  {'='*45}")
    for var_idx, var_label in TARGET_VARS:
        r2   = r2_score(trues[:, var_idx], preds[:, var_idx])
        rmse = np.sqrt(mean_squared_error(trues[:, var_idx], preds[:, var_idx]))
        mae  = mean_absolute_error(trues[:, var_idx], preds[:, var_idx])
        results[var_label] = (r2, rmse, mae)
        print(f"  {var_label:<6} R²={r2:.3f}  RMSE={rmse:.4f}  MAE={mae:.4f}")

    return preds, trues, results

# ============================================================
# TRAIN ALL MODELS
# ============================================================

print("\n--- Training DAE ---")
dae         = DAE(len(variables))
dae_history = train_model(dae, train_loader)
dae_preds, dae_true, dae_res = evaluate_model(dae, test_loader, "DAE")

print("\n--- Training VAE ---")
vae         = VAE(len(variables))
vae_history = train_model(vae, train_loader)
vae_preds, vae_true, vae_res = evaluate_model(vae, test_loader, "VAE")

print("\n--- Training Transformer ---")
transformer   = TransformerModel(len(variables))
trans_history = train_model(transformer, train_loader)
trans_preds, trans_true, trans_res = evaluate_model(transformer, test_loader, "Transformer")

print("\n--- Training Physics Transformer ---")
phys_transformer = PhysicsTransformer(len(variables))
phys_history     = train_physics_model(phys_transformer, train_loader)
phys_preds, phys_true, phys_res = evaluate_model(phys_transformer, test_loader, "Physics Transformer")

# ============================================================
# COLLECT MODEL INFO
# ============================================================

model_names = ['DAE', 'VAE', 'Transformer', 'Physics Transformer']

models_info = {
    'DAE':                (dae_preds,   dae_true,   dae_res,   dae_history),
    'VAE':                (vae_preds,   vae_true,   vae_res,   vae_history),
    'Transformer':        (trans_preds, trans_true, trans_res, trans_history),
    'Physics Transformer':(phys_preds,  phys_true,  phys_res,  phys_history),
}

# ============================================================
# SAVE PREDICTIONS CSV
# ============================================================

save_dict = {}
for var_idx, var_label in TARGET_VARS:
    save_dict[f'Observed_{var_label}'] = phys_true[:, var_idx]
    for name in model_names:
        key = name.replace(' ', '')
        save_dict[f'{key}_{var_label}'] = models_info[name][0][:, var_idx]

pd.DataFrame(save_dict).to_csv(
    os.path.join(OUTPUT_DIR, "all_variables_predictions.csv"), index=False)
print("\nSaved all predictions CSV")

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def bold_ax(ax):
    """Make all text elements bold on an axis."""
    for item in ([ax.title, ax.xaxis.label, ax.yaxis.label] +
                 ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontweight('bold')
    for spine in ax.spines.values():
        spine.set_linewidth(1.3)

def scatter_panel(ax, obs, pred, color, r2, rmse, mae,
                  xlabel, ylabel, title, panel_label):
    vmin = min(obs.min(), pred.min())
    vmax = max(obs.max(), pred.max())
    pad  = (vmax - vmin) * 0.04
    lims = [vmin - pad, vmax + pad]

    ax.scatter(obs, pred, color=color, s=8, alpha=0.35,
               edgecolors='none', zorder=3, rasterized=True)
    ax.plot(lims, lims, 'k--', linewidth=1.4, zorder=4, label='1:1 line')

    m, b = np.polyfit(obs, pred, 1)
    xs   = np.array(lims)
    ax.plot(xs, m * xs + b, color='red', linewidth=1.4,
            zorder=5, label='Regression')

    ax.text(0.04, 0.97,
            f"R² = {r2:.3f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}",
            transform=ax.transAxes, fontsize=9.5, va='top',
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white',
                      edgecolor='#888888', alpha=0.90, linewidth=1.0))

    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_aspect('equal')
    ax.set_xlabel(xlabel, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=11, fontweight='bold')
    ax.set_title(title,   fontsize=11, fontweight='bold', pad=6)
    ax.text(-0.18, 1.07, panel_label, transform=ax.transAxes,
            fontsize=13, fontweight='bold')
    bold_ax(ax)

def save_fig(fig, path_stem):
    fig.savefig(path_stem + '.png')
    fig.savefig(path_stem + '.pdf')
    print(f"Saved {os.path.basename(path_stem)}")

# ============================================================
# FIGURES 1–8: SCATTER PLOTS (one figure per variable)
# ============================================================

VAR_AXIS_LABELS = {
    'SWC':  ('Observed SWC (m³ m⁻³)',  'Predicted SWC (m³ m⁻³)'),
    'NEE':  ('Observed NEE (μmol m⁻² s⁻¹)', 'Predicted NEE (μmol m⁻² s⁻¹)'),
    'GPP':  ('Observed GPP (μmol m⁻² s⁻¹)', 'Predicted GPP (μmol m⁻² s⁻¹)'),
    'RECO': ('Observed RECO (μmol m⁻² s⁻¹)','Predicted RECO (μmol m⁻² s⁻¹)'),
    'LE':   ('Observed LE (W m⁻²)',     'Predicted LE (W m⁻²)'),
    'H':    ('Observed H (W m⁻²)',      'Predicted H (W m⁻²)'),
    'TA':   ('Observed T_a (°C)',       'Predicted T_a (°C)'),
    'VPD':  ('Observed VPD (hPa)',      'Predicted VPD (hPa)'),
}

for fig_num, (var_idx, var_label) in enumerate(TARGET_VARS, start=1):
    xl, yl = VAR_AXIS_LABELS[var_label]
    fig, axes = plt.subplots(1, 4, figsize=(19, 5.0))
    fig.suptitle(
        f"{var_label} Reconstruction — Observed vs Predicted",
        fontsize=14, fontweight='bold', y=1.02
    )
    for idx, name in enumerate(model_names):
        info  = models_info[name]
        preds = info[0]; trues = info[1]
        r2, rmse, mae = info[2][var_label]
        scatter_panel(
            axes[idx],
            obs   = trues[:, var_idx],
            pred  = preds[:, var_idx],
            color = MODEL_COLORS[name],
            r2=r2, rmse=rmse, mae=mae,
            xlabel=xl, ylabel=yl,
            title=name,
            panel_label=PANEL_LABELS[idx]
        )
        if idx == 0:
            leg = axes[idx].legend(fontsize=9, loc='lower right',
                                   framealpha=0.9)
            for t in leg.get_texts():
                t.set_fontweight('bold')

    plt.tight_layout(w_pad=2.8)
    save_fig(fig, os.path.join(OUTPUT_DIR, f"Fig{fig_num:02d}_{var_label}_scatter"))
    plt.show()

# ============================================================
# FIGURE 9 — BENCHMARK BAR: ALL 8 VARIABLES × 4 MODELS
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle("Reconstruction performance across all variables",
             fontsize=14, fontweight='bold')

x     = np.arange(len(model_names))
width = 0.09
var_list = [v for _, v in TARGET_VARS]

metric_configs = [
    (axes[0], 'R²',   0, '(a)', True),
    (axes[1], 'RMSE', 1, '(b)', False),
    (axes[2], 'MAE',  2, '(c)', False),
]

for ax, ylabel, metric_idx, panel, higher_better in metric_configs:
    offsets = np.linspace(
        -(len(var_list)-1)/2 * width,
         (len(var_list)-1)/2 * width,
        len(var_list)
    )
    for v_offset, (_, var_label) in zip(offsets, TARGET_VARS):
        vals = [models_info[n][2][var_label][metric_idx]
                for n in model_names]
        bars = ax.bar(
            x + v_offset, vals, width,
            color=VAR_COLORS[var_label],
            edgecolor='white', linewidth=0.6,
            label=var_label, alpha=0.88, zorder=3
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=20,
                       ha='right', fontsize=10, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.yaxis.grid(True, linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.text(-0.10, 1.04, panel, transform=ax.transAxes,
            fontsize=13, fontweight='bold')
    note = "Higher = better" if higher_better else "Lower = better"
    ax.text(0.98, 0.97, note, transform=ax.transAxes,
            fontsize=9, ha='right', va='top',
            color='gray', fontweight='bold')

    if metric_idx == 0:
        leg = ax.legend(fontsize=8.5, loc='lower right',
                        ncol=2, framealpha=0.9,
                        title='Variable', title_fontsize=9)
        for t in leg.get_texts():
            t.set_fontweight('bold')

    bold_ax(ax)

plt.tight_layout(w_pad=3)
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig09_benchmark_all_variables"))
plt.show()

# ============================================================
# FIGURE 10 — TIME SERIES: 4 MODELS × 8 VARIABLES
# Each variable gets its own subplot column (4 rows × 8 cols)
# ============================================================

n_show   = min(300, len(y_test))
n_vars   = len(TARGET_VARS)
n_models = len(model_names)

fig, axes = plt.subplots(n_models, n_vars,
                         figsize=(28, 14), sharex=True)
fig.suptitle("Time series reconstruction — all variables",
             fontsize=14, fontweight='bold', y=1.01)

for row, name in enumerate(model_names):
    info  = models_info[name]
    preds = info[0]; trues = info[1]
    color = MODEL_COLORS[name]

    for col, (var_idx, var_label) in enumerate(TARGET_VARS):
        ax = axes[row, col]
        ax.plot(range(n_show), trues[:n_show, var_idx],
                color='black', linewidth=0.85, label='Observed', zorder=4)
        ax.plot(range(n_show), preds[:n_show, var_idx],
                color=color, linewidth=0.85, alpha=0.82,
                linestyle='--', label=name, zorder=3)

        if row == 0:
            ax.set_title(var_label, fontsize=10,
                         fontweight='bold', pad=4)
        if col == 0:
            ax.set_ylabel(name, fontsize=9,
                          fontweight='bold')

        r2 = models_info[name][2][var_label][0]
        ax.text(0.98, 0.97, f"R²={r2:.2f}",
                transform=ax.transAxes,
                fontsize=7.5, ha='right', va='top',
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2',
                          facecolor='white',
                          edgecolor='gray', alpha=0.8))

        panel_idx = row * n_vars + col
        ax.text(-0.05, 1.04, PANEL_LABELS[panel_idx],
                transform=ax.transAxes,
                fontsize=8, fontweight='bold')
        bold_ax(ax)

for col in range(n_vars):
    axes[-1, col].set_xlabel("Sample", fontsize=9, fontweight='bold')

# Shared legend on last row first column
handles = [
    plt.Line2D([0],[0], color='black', linewidth=1.2, label='Observed'),
    plt.Line2D([0],[0], color='gray',  linewidth=1.2,
               linestyle='--', label='Predicted'),
]
fig.legend(handles=handles, loc='lower center', ncol=2,
           fontsize=10, framealpha=0.9,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(h_pad=0.8, w_pad=0.8)
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig10_timeseries_all_variables"))
plt.show()

# ============================================================
# FIGURE 11 — RESIDUAL VIOLIN: ALL 8 VARIABLES
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
fig.suptitle("Residual distributions across all variables",
             fontsize=14, fontweight='bold')

axes_flat = axes.flatten()

for panel_idx, (var_idx, var_label) in enumerate(TARGET_VARS):
    ax        = axes_flat[panel_idx]
    residuals = [(models_info[n][0] - models_info[n][1])[:, var_idx]
                 for n in model_names]

    parts = ax.violinplot(residuals,
                          positions=range(len(model_names)),
                          showmedians=True, showextrema=True)

    for i, (pc, name) in enumerate(zip(parts['bodies'], model_names)):
        pc.set_facecolor(MODEL_COLORS[name])
        pc.set_alpha(0.68)
        pc.set_edgecolor('#888888')
        pc.set_linewidth(0.8)

    parts['cmedians'].set_color('black')
    parts['cmedians'].set_linewidth(2.0)
    parts['cbars'].set_color('#888888')
    parts['cmaxes'].set_color('#888888')
    parts['cmins'].set_color('#888888')

    ax.axhline(0, color='black', linewidth=1.2,
               linestyle='--', alpha=0.7)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(['DAE','VAE','Trans.','Phys.Trans.'],
                       fontsize=9, rotation=15,
                       ha='right', fontweight='bold')
    ax.set_ylabel(f"Residual — {var_label}",
                  fontsize=10, fontweight='bold')
    ax.set_title(var_label, fontsize=11,
                 fontweight='bold', pad=4,
                 color=VAR_COLORS.get(var_label, 'black'))
    ax.yaxis.grid(True, linestyle='--', alpha=0.4)
    ax.text(-0.12, 1.04, PANEL_LABELS[panel_idx],
            transform=ax.transAxes,
            fontsize=12, fontweight='bold')
    bold_ax(ax)

plt.tight_layout(h_pad=2.5, w_pad=2.5)
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig11_residuals_all_variables"))
plt.show()

# ============================================================
# FIGURE 12 — TRAINING LOSS CURVES
# ============================================================

fig, ax = plt.subplots(figsize=(9, 5))

for name in model_names:
    history = models_info[name][3]
    ax.plot(range(1, len(history) + 1), history,
            color=MODEL_COLORS[name], linewidth=2.0,
            label=name)

ax.set_xlabel("Epoch", fontsize=13, fontweight='bold')
ax.set_ylabel("Training Loss", fontsize=13, fontweight='bold')
ax.set_title("Training loss convergence",
             fontsize=13, fontweight='bold')
leg = ax.legend(fontsize=11, framealpha=0.9)
for t in leg.get_texts():
    t.set_fontweight('bold')
ax.yaxis.grid(True, linestyle='--', alpha=0.4)
ax.text(-0.08, 1.04, '(a)', transform=ax.transAxes,
        fontsize=13, fontweight='bold')
bold_ax(ax)

plt.tight_layout()
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig12_training_loss"))
plt.show()

# ============================================================
# FIGURE 13 — SUMMARY METRICS HEATMAP (R² only)
# ============================================================

r2_matrix = np.zeros((len(model_names), len(TARGET_VARS)))

for i, name in enumerate(model_names):
    for j, (_, var_label) in enumerate(TARGET_VARS):
        r2_matrix[i, j] = models_info[name][2][var_label][0]

var_labels_list = [v for _, v in TARGET_VARS]

fig, ax = plt.subplots(figsize=(13, 4.5))

im = ax.imshow(r2_matrix, cmap='RdYlGn', vmin=0, vmax=1,
               aspect='auto')

cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
cbar.set_label('R²', fontsize=12, fontweight='bold')
cbar.ax.tick_params(labelsize=10)

ax.set_xticks(range(len(var_labels_list)))
ax.set_xticklabels(var_labels_list, fontsize=11, fontweight='bold')
ax.set_yticks(range(len(model_names)))
ax.set_yticklabels(model_names, fontsize=11, fontweight='bold')
ax.set_title("R² heatmap — all models × all variables",
             fontsize=13, fontweight='bold', pad=10)

for i in range(len(model_names)):
    for j in range(len(TARGET_VARS)):
        val = r2_matrix[i, j]
        txt_color = 'white' if val < 0.3 or val > 0.85 else 'black'
        ax.text(j, i, f"{val:.3f}",
                ha='center', va='center',
                fontsize=10, fontweight='bold',
                color=txt_color)

ax.set_xlabel("Variable", fontsize=12, fontweight='bold')
ax.set_ylabel("Model",    fontsize=12, fontweight='bold')
ax.text(-0.05, 1.06, '(a)', transform=ax.transAxes,
        fontsize=13, fontweight='bold')

plt.tight_layout()
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig13_R2_heatmap"))
plt.show()

# ============================================================
# FIGURE 14 — SUMMARY METRICS TABLE
# ============================================================

fig, axes = plt.subplots(2, 4, figsize=(22, 6))
fig.suptitle("Summary of reconstruction performance metrics",
             fontsize=13, fontweight='bold')

axes_flat = axes.flatten()

for panel_idx, (var_idx, var_label) in enumerate(TARGET_VARS):
    ax = axes_flat[panel_idx]
    ax.axis('off')

    table_data = [["Model", "R²", "RMSE", "MAE"]]
    for name in model_names:
        r2, rmse, mae = models_info[name][2][var_label]
        table_data.append([
            name,
            f"{r2:.4f}",
            f"{rmse:.4f}",
            f"{mae:.4f}",
        ])

    cell_colors = [['#e8e8e8'] * 4] + [['white'] * 4] * len(model_names)

    tbl = ax.table(
        cellText    = table_data[1:],
        colLabels   = table_data[0],
        cellLoc     = 'center',
        loc         = 'center',
        cellColours = cell_colors[1:],
        colColours  = cell_colors[0],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.35, 1.85)

    for i, name in enumerate(model_names):
        tbl[(i + 1, 0)].set_facecolor(MODEL_COLORS[name])
        tbl[(i + 1, 0)].get_text().set_color('white')
        tbl[(i + 1, 0)].get_text().set_fontweight('bold')

    for j in range(4):
        tbl[(0, j)].get_text().set_fontweight('bold')
        tbl[(0, j)].get_text().set_fontsize(9.5)

    ax.set_title(var_label, fontsize=11, fontweight='bold',
                 pad=6, color=VAR_COLORS.get(var_label, 'black'))
    ax.text(-0.05, 1.06, PANEL_LABELS[panel_idx],
            transform=ax.transAxes,
            fontsize=12, fontweight='bold')

plt.tight_layout(h_pad=2.5, w_pad=1.5)
save_fig(fig, os.path.join(OUTPUT_DIR, "Fig14_metrics_table_all"))
plt.show()

# ============================================================
print("\n================================================")
print("ALL VARIABLES RECONSTRUCTION COMPLETE")
print("14 PUBLICATION-READY FIGURES SAVED")
print("================================================")

# ============================================================
# FEATURE IMPORTANCE ANALYSIS
# PERMUTATION FEATURE IMPORTANCE (PFI)
# ============================================================

from sklearn.metrics import r2_score

print("\n================================================")
print("PERMUTATION FEATURE IMPORTANCE")
print("================================================")

BEST_MODEL = transformer
BEST_MODEL.eval()

# ------------------------------------------------------------
# TARGET VARIABLES
# ------------------------------------------------------------

TARGET_LABELS = {
    SWC_IDX:  "SWC",
    NEE_IDX:  "NEE",
    GPP_IDX:  "GPP",
    RECO_IDX: "RECO",
    LE_IDX:   "LE",
    H_IDX:    "H",
    TA_IDX:   "TA",
    VPD_IDX:  "VPD"
}

# ------------------------------------------------------------
# BASELINE PREDICTIONS
# ------------------------------------------------------------

with torch.no_grad():

    X_tensor = torch.tensor(
        X_test,
        dtype=torch.float32
    ).to(DEVICE)

    baseline_preds = BEST_MODEL(X_tensor)

    if isinstance(baseline_preds, tuple):
        baseline_preds = baseline_preds[0]

    baseline_preds = baseline_preds.cpu().numpy()

# ------------------------------------------------------------
# FEATURE IMPORTANCE
# ------------------------------------------------------------

importance_results = {}

for target_idx, target_name in TARGET_LABELS.items():

    print(f"\nCalculating importance for {target_name}")

    baseline_r2 = r2_score(
        y_test[:, target_idx],
        baseline_preds[:, target_idx]
    )

    feature_scores = []

    for feature_idx, feature_name in enumerate(variables):

        X_perm = X_test.copy()

        np.random.shuffle(
            X_perm[:, feature_idx]
        )

        with torch.no_grad():

            X_perm_tensor = torch.tensor(
                X_perm,
                dtype=torch.float32
            ).to(DEVICE)

            perm_preds = BEST_MODEL(X_perm_tensor)

            if isinstance(perm_preds, tuple):
                perm_preds = perm_preds[0]

            perm_preds = perm_preds.cpu().numpy()

        perm_r2 = r2_score(
            y_test[:, target_idx],
            perm_preds[:, target_idx]
        )

        importance = baseline_r2 - perm_r2

        feature_scores.append([
            feature_name,
            importance
        ])

    imp_df = pd.DataFrame(
        feature_scores,
        columns=[
            "Feature",
            "Importance"
        ]
    )

    imp_df = imp_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_results[target_name] = imp_df

    csv_file = os.path.join(
        OUTPUT_DIR,
        f"FeatureImportance_{target_name}.csv"
    )

    imp_df.to_csv(
        csv_file,
        index=False
    )

    print(f"Saved: {csv_file}")

print("\nFeature importance analysis complete.")

# ============================================================
# FIGURE 15
# FEATURE IMPORTANCE
# ============================================================

fig, axes = plt.subplots(
    2,
    4,
    figsize=(22,10)
)

fig.suptitle(
    "Permutation Feature Importance for Flux Reconstruction",
    fontsize=14,
    fontweight='bold'
)

axes = axes.flatten()

for panel_idx, target_name in enumerate(
        TARGET_LABELS.values()):

    ax = axes[panel_idx]

    df_imp = importance_results[target_name]

    top_n = min(10, len(df_imp))

    df_plot = df_imp.iloc[:top_n]

    colors = [
        VAR_COLORS.get(
            target_name,
            '#2166ac'
        )
    ] * len(df_plot)

    ax.barh(
        df_plot["Feature"],
        df_plot["Importance"],
        color=colors,
        edgecolor='black',
        linewidth=0.5
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Decrease in R²",
        fontsize=10,
        fontweight='bold'
    )

    ax.set_title(
        target_name,
        fontsize=11,
        fontweight='bold'
    )

    ax.grid(
        axis='x',
        linestyle='--',
        alpha=0.4
    )

    ax.text(
        -0.12,
        1.05,
        PANEL_LABELS[panel_idx],
        transform=ax.transAxes,
        fontsize=12,
        fontweight='bold'
    )

    bold_ax(ax)

plt.tight_layout()

save_fig(
    fig,
    os.path.join(
        OUTPUT_DIR,
        "Fig15_FeatureImportance"
    )
)

plt.show()

# ============================================================
# COMBINED FEATURE IMPORTANCE TABLE
# ============================================================

summary_table = pd.DataFrame()

for target_name, df_imp in importance_results.items():

    top_feature = df_imp.iloc[0]["Feature"]
    importance  = df_imp.iloc[0]["Importance"]

    summary_table.loc[target_name, "Top Feature"] = top_feature
    summary_table.loc[target_name, "Importance"]  = importance

summary_table.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "Top_Features_All_Variables.csv"
    )
)

print(summary_table)