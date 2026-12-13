"""Recompute the LSTM predictions behind the reliability diagrams and prediction plots.

The script loads the 25 clean-scenario LSTM models (five datasets, five training
seeds), runs 30 Monte Carlo dropout passes on the validation and test windows,
and stores the predictions, their standard deviations and the conformal factors
at six nominal levels. It also evaluates one realisation of Gaussian noise at
severity 4.

The trained weights are not stored in the repository. The notebook in benchmark/
writes them to models/<dataset>/<scenario>/<architecture>_seed<seed>.pt on Google
Drive; copy that folder to the repository root, or pass its location:

    python analysis/recompute_predictions.py --models /path/to/models

Requires PyTorch. Output: results/derived/predictions_lstm.npz. Values computed on
a CPU differ slightly from the GPU run that produced results/baseline.csv.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(sys.argv[sys.argv.index("--models") + 1]) if "--models" in sys.argv else ROOT / "models"
FAULTS = [
    "gaussian_noise",
    "nongaussian_noise",
    "bias_offset",
    "drift",
    "missing_mcar",
    "missing_mar",
    "missing_mnar",
    "sensor_dropout",
    "timestamp_jitter",
    "channel_desync",
    "sampling_reduction",
    "concept_drift",
]
DSETS = ["FD001", "FD002", "FD003", "FD004", "BATT"]
LEVELS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
SEEDS = [42, 43, 44, 45, 46]


class LSTMReg(nn.Module):  # identical to the notebook
    def __init__(self, n_ch, W, p=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, 64, num_layers=2, batch_first=True, dropout=p)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(64, 32), nn.ReLU(), nn.Dropout(p), nn.Linear(32, 1))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1]).squeeze(-1)


@torch.no_grad()
def mc_predict(model, X, seed, passes=30, bs=1024):
    model.train()  # dropout stays active
    torch.manual_seed(int(seed) % (2**31))
    mu, sd = [], []
    for i in range(0, len(X), bs):
        xb = X[i : i + bs]
        p = model(xb.repeat(passes, 1, 1)).view(passes, len(xb)) * 125
        mu.append(p.mean(0))
        sd.append(p.std(0))
    return torch.cat(mu).numpy(), torch.cat(sd).clamp_min(1e-6).numpy()


def main():
    if not MODELS.is_dir():
        sys.exit(f"model folder not found: {MODELS}\nSee the header of this script for where the weights come from.")
    torch.set_num_threads(2)
    out = {"levels": np.array(LEVELS)}
    for di, ds in enumerate(DSETS):
        d = np.load(ROOT / "data" / "processed" / f"{ds}_w30_cap125.npz")
        Xva, yva, Xte, yte = d["Xva"], d["yva"], d["Xte"], d["yte"]
        N, W_, C_ = Xte.shape
        # realisation 0 of Gaussian noise at severity 4, with the random stream of the notebook
        rng = np.random.default_rng([20260, di, 0, FAULTS.index("gaussian_noise"), 4, 0, 0, 0])
        rng.choice(C_, C_, replace=False)
        rng.choice([-1.0, 1.0], size=C_)
        Xn = Xte + 0.5 * rng.standard_normal((N, W_, C_), dtype=np.float32)
        for s in SEEDS:
            model = LSTMReg(C_, 30)
            model.load_state_dict(torch.load(MODELS / ds / "clean" / f"LSTM_seed{s}.pt", map_location="cpu"))
            mv, sv = mc_predict(model, torch.from_numpy(Xva), seed=s)
            r = np.sort(np.abs(yva - mv) / sv)
            n = len(r)
            q = [float(r[min(int(math.ceil((n + 1) * lv)), n) - 1]) for lv in LEVELS]
            mt, st = mc_predict(model, torch.from_numpy(Xte), seed=7 + s)
            mn, sn = mc_predict(model, torch.from_numpy(Xn), seed=7 + s)
            k = f"{ds}_{s}_"
            out.update({k + "y": yte, k + "mu": mt, k + "sd": st, k + "mu_n": mn, k + "sd_n": sn, k + "q": np.array(q)})
        k = f"{ds}_42_"
        rmse = float(np.sqrt(((out[k + "mu"] - out[k + "y"]) ** 2).mean()))
        print(f"{ds}: seed 42 clean-input RMSE {rmse:.2f} cycles, 95% conformal factor {out[k + 'q'][-1]:.3f}")
    target = ROOT / "results" / "derived" / "predictions_lstm.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **out)
    print("written", target.relative_to(ROOT))


if __name__ == "__main__":
    main()
