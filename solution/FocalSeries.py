sys.path.insert(0, os.path.abspath("../"))
os.environ.setdefault("TEMVIEW_ROOT", os.path.abspath("../../TEM-view"))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from sbi.inference import NPE
from sbi.neural_nets import posterior_nn
from sbi.utils import BoxUniform

import temview_kit as tk

# 1D radial PS for FocalSeries dataset
def radial_ps(img, nbins=90):
    a = img - img.mean(); f = np.abs(np.fft.fftshift(np.fft.fft2(a * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))))) ** 2
    y, x = np.indices(f.shape); r = np.hypot(y - f.shape[0] // 2, x - f.shape[1] // 2).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return np.log(p[3:nbins])

def simulate(Cs, Cc, dE, convTEM):
    profile = {
        'format': 'tem-view-profile/1',
        'preset': 'generic200',
        'calibrated': {},
        'dVV': 1e-06,
        'dII': 5e-07,
        'brightness': 100000000,
        'magCal': 1,
        'camLCal': 1,
        'ellip': 0,
        'ellipAng': 0,
        'sourceSize': 0.7,
        'scanAspect': 1,
        'scanShear': 0,
        'edsFWHM': 128,
        'holoMu0': 0.8,
        'holoCoh': 25,
        'name': 'Generic 200 kV, Schottky FEG, aberration corrector',
        'gun': 'Schottky FEG',
        'dE': dE,
        'Cc': Cc,
        'CsUnc': Cs,
        'corrector': True,
        'convTEM': convTEM
    }
    tem.set_profile(profile)
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
    out = []
    for df in [-150., -120.,  -90.,  -60.,  -30.]:
        tem.set(defocus_nm=float(df)); out.append(tem.acquire()["image"])
    return out

def prefilter(series):  # list of 5 images -> (5, 87) float tensor of log radial spectra
    return torch.tensor(np.stack([radial_ps(i) for i in series]), dtype=torch.float32)

def block(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))

cnn = nn.Sequential(block(5, 32), block(32, 64), block(64, 64),   # 87 -> 43 -> 21 -> 10
                    nn.Flatten(), nn.Linear(64 * 10, 128), nn.ReLU(), nn.Linear(128, 32))

def sim_e(t):
    Cs, Cc, dE, convTEM = map(float, t)
    return prefilter(simulate(Cs, Cc, dE, convTEM))

def block(i, o): return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))

cnn = nn.Sequential(block(5, 32), block(32, 64), block(64, 64),   # 87 -> 43 -> 21 -> 10
                    nn.Flatten(), nn.Linear(64 * 10, 128), nn.ReLU(), nn.Linear(128, 32))

# simulate
N_SIM = 1000
torch.manual_seed(2)
prior = BoxUniform(torch.tensor([0.6, 0.5, 0.1, 0.01]), torch.tensor([3.0, 3.5, 1.2, 0.25]), device="cpu")
theta = prior.sample((N_SIM,)).cpu()

X = torch.stack([sim_e(t) for t in theta])            # (N, 5, 87)
mu, sd = X.mean(0), X.std(0) + 1e-6
X = (X - mu) / sd

# train
inference = NPE(prior, density_estimator=posterior_nn(
    "nsf", embedding_net=cnn, z_score_x="none"), device="cpu")
inference.append_simulations(theta, X, data_device="cpu").train(training_batch_size=64)
posterior = inference.build_posterior()

# test
truth = (1.9, 2.0, 0.15, 0.1)
x_test = ((prefilter(simulate(*truth)) - mu) / sd)[None]
s = posterior.sample((5000,), x=x_test).cpu()

tol = torch.tensor([0.05, 0.15, 0.08, 0.015]); t = torch.tensor(truth)
med = s.median(0).values

print("name      truth   median    std   score(median)")
for n, tr, m, sd_, tl in zip(["Cs", "Cc", "dE", "convTEM"], t, med, s.std(0), tol):
    print(f"{n:8s} {tr:6.3f} {m:8.3f} {sd_:6.3f} {100*torch.exp(-abs(m-tr)/tl):8.1f}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 5, figsize=(18, 3))
for i, n in enumerate(["Cs", "Cc", "dE", "convTEM"]):
    ax[i].hist(s[:, i], 40); ax[i].axvline(truth[i], c="r"); ax[i].set_title(n)
ax[4].scatter(s[:, 1], s[:, 2], s=2, alpha=.3); ax[4].plot(truth[1], truth[2], "r*", ms=12); ax[4].set_title("Cc vs dE")
plt.show()
