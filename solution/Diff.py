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

# 2D CNN (256x256 input) on polar diffraction patterns for elliptical distortion and camera length 
def prefilter(arr):
    arr = np.log1p(np.asarray(arr, dtype=np.float32))
    polar = cv2.warpPolar(arr, (160, 180), (127.5, 127.5), 127, cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
    polar = polar[:, 32:]
    polar = polar - np.median(polar, axis=0, keepdims=True)
    return torch.from_numpy(polar)[None]

def sim_e(t):
    camL, e1, e2 = map(float, t)
    ang = np.degrees(np.arctan2(e2, e1)) / 2
    return prefilter(simulate(float(camL), float(np.hypot(e1, e2)), float(ang)))

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 5, padding=2, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2))

cnn = nn.Sequential(block(1, 16), block(16, 32), block(32, 32), nn.Flatten(), nn.Linear(32*22*16, 128), nn.ReLU(), nn.Linear(128, 64))

# simulate
N_SIM = 1000
torch.manual_seed(2)

prior = BoxUniform(torch.tensor([500., -0.2, -0.2]), torch.tensor([2000., 0.2, 0.2]), device="cpu")
theta = prior.sample((N_SIM,)).cpu()
theta = theta[torch.hypot(theta[:, 1], theta[:, 2]) <= 0.2]
X = torch.stack([sim_e(t) for t in theta])
np.savez_compressed("theta_2k.npz", X)

# train
inference = NPE(prior, density_estimator=posterior_nn(
    "nsf", embedding_net=cnn, z_score_x="none"), device="cpu")
inference.append_simulations(theta, X, data_device="cpu").train(training_batch_size=64)
posterior = inference.build_posterior()

# test!
truth = (1600, 0.1, 30)
x_test = prefilter(simulate(*truth))[None].to("cpu")
s = posterior.sample((5000,), x=x_test).cpu()
s = s[torch.hypot(s[:, 1], s[:, 2]) <= .2]
cal, e1, e2 = s.T
e = torch.hypot(e1, e2)
ang = torch.rad2deg(torch.atan2(e2, e1)) / 2

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, vals, true, name in zip(axes, (cal, e, ang), truth, ("camL", "ellip", "ellipAng")):
    ax.hist(vals.numpy(), bins=60)
    ax.axvline(true, color="red")
    ax.set_title(f"{name}: median {vals.median().item():.6g}")
plt.tight_layout()
plt.show()
