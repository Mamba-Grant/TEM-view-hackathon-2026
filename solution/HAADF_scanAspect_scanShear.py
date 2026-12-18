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

# HAADF/STO model for scanShear, scanAspect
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

  return cv2.resize(sqbox, (64, 64), interpolation=cv2.INTER_LINEAR)

def moments(img, r0=16, s=0.5):
    """Spot-free features. Radii are in cycles per field of view (SrTiO3 shells sit near 12.8 and 18.1)."""
    h, w = img.shape
    P = np.abs(fft2((img - img.mean()) * np.outer(np.hanning(h), np.hanning(w)))) ** 2
    fy, fx = np.fft.fftfreq(h)[:, None] * h, np.fft.fftfreq(w)[None] * w
    R = np.hypot(fy, fx)
    P = np.clip(P - P[R > 0.8 * min(h, w) / 2].mean(), 0, None)              # subtract the Poisson floor
    W = P * np.exp(-0.5 * (np.log((R + 1e-9) / r0) / s) ** 2); W /= W.sum()  # smooth log-radial window
    qxx, qyy, qxy = (W * fx * fx).sum(), (W * fy * fy).sum(), (W * fx * fy).sum()
    hi = np.log(P[(R > 1.6 * r0) & (R < 3 * r0)].sum() / P[(R > 0.6 * r0) & (R < 1.6 * r0)].sum())  # sourceSize
    return [np.log(qyy / qxx), 2 * qxy / (qxx + qyy), 0.5 * np.log(qxx * qyy - qxy ** 2), hi]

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

# prepare training data
N_SIM = 1000
torch.manual_seed(2)
prior = BoxUniform(torch.tensor([0.2, 0.85, -4, 0.82]), torch.tensor([2, 1.25, 4, 1.18]), device="cpu")
theta = prior.sample((N_SIM,)).cpu()

imgs = np.stack([sim_e(t) for t in theta]).astype(np.float32)
feats = torch.tensor([moments(i) for i in imgs], dtype=torch.float32)

# train
N_TEST = 500
idx = torch.where(ok)[0]; tr, te = idx[:-N_TEST], idx[-N_TEST:]
fm, fs = feats[tr].mean(0), feats[tr].std(0)       # training-set stats, reuse on real data
X = (feats - fm) / fs

inference = NPE(prior, density_estimator=posterior_nn("nsf", z_score_x="none"), device="cpu")
inference.append_simulations(theta[tr], X[tr]).train(training_batch_size=64)
posterior = inference.build_posterior()

# batch test
tol = torch.tensor([0.1, 0.005, 0.3, 0.005])
names = ["sourceSize", "scanAspect", "scanShear", "magCal"]
S = torch.stack([posterior.sample((500,), x=X[i], show_progress_bars=False) for i in te])   # (N_TEST, 500, 4)
med, sd, tru = S.median(1).values, S.std(1), theta[te]
score = 100 * torch.exp(-(med - tru).abs() / tol)
rank = (S < tru[:, None]).float().mean(1)

print(f"{'param':11s} {'score':>6s} {'|err| med':>10s} {'post std':>9s} {'tol':>6s} {'cover68':>8s}")
for j, n in enumerate(names):
    cov = ((rank[:, j] > 0.16) & (rank[:, j] < 0.84)).float().mean()
    print(f"{n:11s} {score[:, j].mean():6.1f} {(med[:, j]-tru[:, j]).abs().median():10.4f} {sd[:, j].mean():9.4f} {tol[j]:6.3f} {cov:8.2f}")

# focused test!
img = sim_e(truth).astype(np.float32)
x_test = (torch.tensor([moments(img)], dtype=torch.float32) - fm) / fs

s = posterior.sample((5000,), x=x_test[0]).cpu()
sourceSize, scanAspect, scanShear, magCal = s.T

fig, axes = plt.subplots(4, 1, figsize=(6, 9))
for ax, vals, true, name in zip(axes, (sourceSize, scanAspect, scanShear, magCal), truth,
                                ("sourceSize", "scanAspect", "scanShear", "magCal")):
    ax.hist(vals.numpy(), bins=60)
    ax.axvline(true, color="red")
    ax.set_title(f"{name}: median {vals.median().item():.6g}, std {vals.std().item():.3g}")
plt.tight_layout()
plt.show()
