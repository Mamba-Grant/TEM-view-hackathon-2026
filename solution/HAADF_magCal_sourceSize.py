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

# 2D CNN on the polar diffractograms for magCal, sourceSize
# wrap all of the above cells into a simulate!
def simulate(sourceSize, scanAspect, scanShear, magCal):
  profile = {
    'format': 'tem-view-profile/1',
    'preset': 'generic200',
    'calibrated': {},
    'dVV': 1e-06,
    'dII': 5e-07,
    'brightness': 100000000,
    'magCal': magCal,
    'camLCal': 1,
    'ellip': 0,
    'ellipAng': 0,
    'sourceSize': sourceSize,
    'scanAspect': scanAspect,
    'scanShear': scanShear,
    'edsFWHM': 128,
    'holoMu0': 0.8,
    'holoCoh': 95,
    'name': 'Generic 200 kV, Schottky FEG, aberration corrector',
    'gun': 'Schottky FEG',
    'dE': 0.7,
    'Cc': 1.2,
    'CsUnc': 1.2,
    'corrector': True,
    'convTEM': 0.08
  }

  tem.set_profile(profile)
  stem = tem.acquire()

  return stem.image

def prefilter(stem):
  # 1.
  cols = peak_local_max(stem, threshold_rel=0.25)
  tree = spatial.cKDTree(cols)
  _, idx = tree.query(cols, k=9)
  vecs = cols[idx[:, 1:]] - cols[:, None]
  ang = (np.arctan2(vecs[..., 0], vecs[..., 1]) % (np.pi / 4)).mean(axis=1) # deliberately set a lower symmetry for extreme aspects

  # 2.
  # coordinates near the edge are unreliable, crop!
  margin_y = 20  # pixels from top and bottom edges
  margin_x = 20  # pixels from left and right edges

  h, w = stem.shape[:2]
  in_bounds = (
      (cols[:, 0] >= margin_y) & (cols[:, 0] < h - margin_y) &
      (cols[:, 1] >= margin_x) & (cols[:, 1] < w - margin_x)
  )

  cols = cols[in_bounds]
  ang = ang[in_bounds]

  # filter the histogram for domain areas
  diff = ang-np.mean(ang)
  counts, x_edges = np.histogram(diff, bins=30)
  domains = np.where(counts > 0.7 * counts.max())
  bin_idx = np.digitize(diff, x_edges[1:-1])  # 0..29 matching np.histogram bins
  mask = np.isin(bin_idx, domains[0])
  selected_cols = cols[mask]
  selected_ang = diff[mask]

  # pick points in the same distribution
  b0 = np.argmax(counts)
  span = 3 # bins +- 3 around b0 should be in the same distribution. Smarter to fit a gaussian but no time!
  dist_bins = np.arange(b0-span, b0+span, 1)
  dist_mask = np.isin(bin_idx, dist_bins)

  # pick two furthest points in the distribution
  pts = cols[dist_mask]  # (row, col) coordinates in the selected distribution
  dist_mat = squareform(pdist(pts))
  i, j = np.unravel_index(np.argmax(dist_mat), dist_mat.shape)
  p1, p2 = pts[i], pts[j]  # each is (row, col)

  # p1 and p2 are (row, col)
  r0, r1 = sorted((int(p1[0]), int(p2[0])))
  c0, c1 = sorted((int(p1[1]), int(p2[1])))

  # Include the endpoint pixels; clamp to image bounds
  h, w = stem.shape[:2]
  r0, r1 = max(0, r0), min(h, r1 + 1)
  c0, c1 = max(0, c0), min(w, c1 + 1)

  bbox = stem[r0:r1, c0:c1]

  # Largest square that fits inside the bounding box, anchored at its top-left
  side = min(r1 - r0, c1 - c0)
  sqbox = stem[r0:r0 + side, c0:c0 + side]

  arr = np.log1p(np.abs(fftshift(fft2(sqbox))))
  polar = cv2.warpPolar(arr, np.array(arr.shape), np.array(arr.shape)/2, (np.array(arr.shape)/2)[0], cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR)
  polar /= polar.std() + 1e-6

  return torch.from_numpy(cv2.resize(polar, (64, 64), interpolation=cv2.INTER_LINEAR))[None].float() # fix size for stack

def sim_e(t):
    sourceSize, scanAspect, scanShear, magCal = map(float, t)
    return prefilter(simulate(sourceSize, scanAspect, scanShear, magCal))

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 5, padding=2, padding_mode="circular"), nn.ReLU(), nn.MaxPool2d(2))

cnn = nn.Sequential(
    block(1, 16),
    block(16, 32),
    block(32, 32),
    nn.AdaptiveAvgPool2d((4, 4)),
    nn.Flatten(),
    nn.Linear(32 * 4 * 4, 128),
    nn.ReLU(),
    nn.Linear(128, 64),
)

# simulate
N_SIM = 500
torch.manual_seed(2)

prior = BoxUniform(torch.tensor([0.2, 0.85, -4, 0.82]), torch.tensor([2, 1.25, 4, 1.18]), device="cpu")
theta = prior.sample((N_SIM,)).cpu()

X = torch.stack([sim_e(t) for t in theta])

# train
inference = NPE(prior, density_estimator=posterior_nn(
    "nsf", embedding_net=cnn, z_score_x="none"), device="cpu")
inference.append_simulations(theta, X, data_device="cpu").train(training_batch_size=64)
posterior = inference.build_posterior()

# test!
truth = (1.4, 1, 2, 1.0)
x_test = prefilter(simulate(*truth))[None].to("cpu")
s = posterior.sample((5000,), x=x_test).cpu()
sourceSize, scanAspect, scanShear, magCal = s.T

fig, axes = plt.subplots(4,1)
for ax, vals, true, name in zip(axes, (sourceSize, scanAspect, scanShear, magCal), truth, ("sourceSize", 'scanAspect', 'scanShear', 'magCal')):
    ax.hist(vals.numpy(), bins=60)
    ax.axvline(true, color="red")
    ax.set_title(f"{name}: median {vals.median().item():.6g}")
plt.tight_layout()
plt.show()
