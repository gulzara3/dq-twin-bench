#@title 1 · Setup, Google Drive and configuration
# Everything the notebook produces is written under ROOT on Google Drive.
# Every stage first checks what is already on Drive and skips it, so after a
# disconnect you only need:  Runtime -> Run all.
import os, sys, json, time, math, hashlib, zipfile, shutil, glob, warnings, urllib.request
import numpy as np, pandas as pd
import torch, torch.nn as nn

SMOKE = os.environ.get('DQTB_SMOKE', '0') == '1'      # tiny end-to-end test of the code, not for results
try:
    from google.colab import drive                     # noqa: F401
    drive.mount('/content/drive')
    IN_COLAB, BASE = True, '/content/drive/MyDrive'
except Exception:
    IN_COLAB, BASE = False, os.path.abspath('.')
ROOT = os.environ.get('DQTB_ROOT') or os.path.join(BASE, 'DQ_Twin_Bench_v3' + ('_smoke' if SMOKE else ''))
RAW = os.environ.get('DQTB_RAW') or ('/content/dqtb_raw' if IN_COLAB else os.path.join(ROOT, '_raw'))   # large downloads stay off Drive

CFG = dict(
    version='DQ-Twin-Bench v3.0',
    # ---- data -------------------------------------------------------------
    cmapss_subsets=['FD001', 'FD002', 'FD003', 'FD004'],
    use_battery=True,                 # second, independent dataset (MIT-Stanford-Toyota cells)
    window=30, rul_cap=125, val_fraction=0.15, split_seed=42,
    keep_sensors=['s2', 's3', 's4', 's7', 's8', 's9', 's11', 's12', 's13', 's14', 's15', 's17', 's20', 's21'],
    battery=dict(eol_capacity=0.88, last_cycles=250, test_fraction=0.25, val_fraction=0.15, test_windows_per_cell=8),
    # ---- models and training ----------------------------------------------
    models=['LSTM', 'CNN', 'Transformer'], train_seeds=[42, 43, 44, 45, 46],
    epochs_max=120, patience=15, batch_size=256, lr=1e-3, weight_decay=1e-4, grad_clip=1.0,
    lr_patience=5, lr_factor=0.5, mc_passes=30, alpha=0.05,
    # ---- faults -------------------------------------------------------------
    severities=[1, 2, 3, 4, 5], injector_seeds=list(range(10)),
    matched_rms=[0.05, 0.10, 0.25, 0.50, 1.00],      # common disturbance sizes (normalised units)
    matched_channel_fracs=[0.07, 0.21, 1.0],         # 1 channel, about a fifth of the channels, all channels
    # ---- noise already present in training and calibration data ------------
    base_noise=[0.10, 0.25], scenario_seeds=[42, 43, 44],
    # ---- decisions ----------------------------------------------------------
    decision_tau=30, cost_fp=10.0, cost_fn=50.0,
)
if SMOKE:
    CFG.update(cmapss_subsets=['FD001'], train_seeds=[42, 43], epochs_max=2, mc_passes=4, injector_seeds=[0, 1],
               base_noise=[0.10], scenario_seeds=[42], matched_channel_fracs=[0.07, 1.0])
CFG.update(json.loads(os.environ.get('DQTB_OVERRIDE', '{}')))    # optional overrides for testing; leave unset for the real run

for d in ['data', 'models', 'parts', 'results/tables', 'results/figs']:
    os.makedirs(os.path.join(ROOT, d), exist_ok=True)
os.makedirs(RAW, exist_ok=True)

def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)

def _tmp(path):
    d, b = os.path.split(path)
    return os.path.join(d, '.tmp_' + b)

def save_csv(df, path):
    df.to_csv(_tmp(path), index=False); os.replace(_tmp(path), path)

def save_json(obj, path):
    with open(_tmp(path), 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(_tmp(path), path)

def save_npz(path, **arrays):
    t = _tmp(path)                                     # ends with .npz, so numpy keeps the name
    np.savez_compressed(t, **arrays); os.replace(t, path)

def load_json(path):
    with open(path) as f:
        return json.load(f)

# A run may only be resumed with the settings it was started with.
_fp = hashlib.sha256(json.dumps(CFG, sort_keys=True).encode()).hexdigest()[:16]
_cfg_path = os.path.join(ROOT, 'config.json')
if os.path.exists(_cfg_path):
    _old = load_json(_cfg_path)
    assert _old.get('fingerprint') == _fp, (
        f'{ROOT} holds results made with different settings. Restore the original CFG, '
        'or set a new folder (os.environ["DQTB_ROOT"]) before running this cell.')
else:
    save_json(dict(CFG, fingerprint=_fp, started=time.strftime('%Y-%m-%d %H:%M:%S')), _cfg_path)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
ENV = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, torch=torch.__version__,
           gpu=torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'none')
save_json(ENV, os.path.join(ROOT, 'results', 'environment.json'))
log('ROOT  :', ROOT)
log('device:', DEVICE, '|', ENV['gpu'], '| torch', ENV['torch'], '| smoke test' if SMOKE else '')
if DEVICE.type != 'cuda' and not SMOKE:
    warnings.warn('No GPU found. In Colab choose Runtime > Change runtime type > L4 GPU, then run all again.')
log('models on Drive:', len(glob.glob(os.path.join(ROOT, 'models', '*', '*', '*.pt'))),
    '| finished sweep parts:', len(glob.glob(os.path.join(ROOT, 'parts', '*', '*', '*', '*.csv'))))
