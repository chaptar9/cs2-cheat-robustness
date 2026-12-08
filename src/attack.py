import numpy as np
from scipy.ndimage import uniform_filter1d
from features import CI

AIM = ["attacker_pitch_delta", "attacker_yaw_delta",
       "attacker_pitch_head_delta", "attacker_yaw_head_delta"]
AIM_IDX = [CI[c] for c in AIM]


def aim_bounds(S_noncheater):
    """Non-cheater windows (train fold) se aim columns ki plausible range aur std."""
    A = S_noncheater[:, :, AIM_IDX].reshape(-1, len(AIM_IDX))
    return dict(lo=np.percentile(A, 0.5, axis=0).astype(np.float32),
                hi=np.percentile(A, 99.5, axis=0).astype(np.float32),
                sd=A.std(0).astype(np.float32))


def humanise(S, alpha, bounds, seed=0):
    """Humanisation sweep: S (n, 256, 44); sirf aim columns badalte hain."""
    out = S.copy()
    if alpha == 0:
        return out
    rng = np.random.default_rng(seed)
    k = 1 + 2 * int(round(alpha * 8))        # smoothing window: 5, 9, 13
    d = int(round(alpha * 8))                # delay (ticks): 2, 4, 6
    A = uniform_filter1d(out[:, :, AIM_IDX], size=k, axis=1, mode="nearest")
    if d > 0:
        A = np.concatenate([np.repeat(A[:, :1], d, axis=1), A[:, :-d]], axis=1)
    noise = rng.normal(0.0, 1.0, A.shape) * (alpha * 0.5 * bounds["sd"])
    A = np.clip(A + noise, bounds["lo"], bounds["hi"]).astype(np.float32)
    out[:, :, AIM_IDX] = A
    return out


def _apply(A, k, d, s, sd, rng):
    if k > 1:
        A = uniform_filter1d(A, size=k, axis=1, mode="nearest")
    if d > 0:
        A = np.concatenate([np.repeat(A[:, :1], d, axis=1), A[:, :-d]], axis=1)
    if s > 0:
        A = A + rng.normal(0.0, 1.0, A.shape) * (s * sd)
    return A


def perturb(S, p, bounds, seed=0):
    """Speed columns (pitch/yaw delta) aur head columns ke liye alag parameters."""
    rng = np.random.default_rng(seed)
    out = S.copy()
    A = out[:, :, AIM_IDX]
    sp = _apply(A[:, :, :2], p["ks"], p["ds"], p["ss"], bounds["sd"][:2], rng)
    hd = _apply(A[:, :, 2:], p["kh"], p["dh"], p["sh"], bounds["sd"][2:], rng)
    A2 = np.concatenate([sp, hd], axis=2)
    A2 = np.clip(A2, bounds["lo"], bounds["hi"]).astype(np.float32)
    out[:, :, AIM_IDX] = A2
    return out


def sample_params(rng):
    odd = np.arange(1, 26, 2)
    return dict(ks=int(rng.choice(odd)), ds=int(rng.integers(0, 13)),
                ss=float(rng.uniform(0, 1.0)),
                kh=int(rng.choice(odd)), dh=int(rng.integers(0, 13)),
                sh=float(rng.uniform(0, 1.0)))


def search_attack(score_fn, S, bounds, n_trials=40, seed=0):
    """Har window ke liye n_trials settings mein se woh rakho jis par detector score sab se kam ho."""
    rng = np.random.default_rng(seed)
    best_S = S.copy()
    best = np.array(score_fn(S), dtype=np.float64)
    for t in range(n_trials):
        p = sample_params(rng)
        Sp = perturb(S, p, bounds, seed=seed * 1000 + t)
        sc = np.asarray(score_fn(Sp), dtype=np.float64)
        better = sc < best
        best_S[better] = Sp[better]
        best[better] = sc[better]
    return best_S, best