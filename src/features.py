import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

cfg = yaml.safe_load(open("configs/config.yaml"))
COLS = cfg["columns"]["all"]
CI = {c: i for i, c in enumerate(COLS)}
KILL = cfg["window"]["kill_tick"] - 1          # = 223 (data se verify kiya)

CONT = ["attacker_vel", "attacker_pitch_delta", "attacker_yaw_delta",
        "attacker_pitch_head_delta", "attacker_yaw_head_delta",
        "victim_health", "victim_noise"]
BIN = ["attacker_flashed", "attacker_shot", "attacker_kill", "is_kill_headshot",
       "is_kill_through_smoke", "is_kill_wallbang", "attacker_midair",
       "attacker_weapon_knife", "attacker_weapon_auto_rifle", "attacker_weapon_semi_rifle",
       "attacker_weapon_pistol", "attacker_weapon_grenade", "attacker_weapon_smg",
       "attacker_weapon_shotgun"]
BEHAV = CONT + BIN                              # 21 behavioural columns
BEHAV_IDX = [CI[c] for c in BEHAV]
W = 32                                          # kill se pehle aakhri 32 ticks (aim features)


def make_features(S):
    """S: (n, 256, 44) float32 -> DataFrame (n, ~70 features)."""
    f = {}
    for c in CONT:
        x = S[:, :, CI[c]]
        f[f"{c}_mean"] = x.mean(1)
        f[f"{c}_std"] = x.std(1)
        f[f"{c}_min"] = x.min(1)
        f[f"{c}_max"] = x.max(1)
    for c in BIN:
        f[f"{c}_mean"] = S[:, :, CI[c]].mean(1)

    sl = slice(KILL - W + 1, KILL + 1)          # ticks 192..223
    py = S[:, sl, CI["attacker_pitch_delta"]]
    yw = S[:, sl, CI["attacker_yaw_delta"]]
    ph = S[:, sl, CI["attacker_pitch_head_delta"]]
    yh = S[:, sl, CI["attacker_yaw_head_delta"]]
    speed = np.sqrt(py ** 2 + yw ** 2)
    dist = np.sqrt(ph ** 2 + yh ** 2)
    acc = np.diff(speed, axis=1)

    f["aim_speed_mean"] = speed.mean(1)
    f["aim_speed_max"] = speed.max(1)
    f["aim_speed_std"] = speed.std(1)
    f["aim_acc_absmean"] = np.abs(acc).mean(1)
    f["aim_acc_absmax"] = np.abs(acc).max(1)
    f["snap_ratio"] = speed.max(1) / (speed.mean(1) + 1e-6)
    f["head_dist_mean"] = dist.mean(1)
    f["head_dist_min"] = dist.min(1)
    f["head_dist_last"] = dist[:, -1]
    f["head_dist_drop"] = dist[:, 0] - dist[:, -1]
    f["pitch_head_last"] = ph[:, -1]
    f["yaw_head_last"] = yh[:, -1]
    return pd.DataFrame(f).astype(np.float32)

def make_features_v2(S):
    """v1 ke saath extra: multi-scale, timing, smoothness, post-kill, shot timing, geometry."""
    base = make_features(S)
    py = S[:, :, CI["attacker_pitch_delta"]]
    yw = S[:, :, CI["attacker_yaw_delta"]]
    ph = S[:, :, CI["attacker_pitch_head_delta"]]
    yh = S[:, :, CI["attacker_yaw_head_delta"]]
    shot = S[:, :, CI["attacker_shot"]]
    speed = np.sqrt(py ** 2 + yw ** 2)
    dist = np.sqrt(ph ** 2 + yh ** 2)
    pre = slice(KILL - 63, KILL + 1)                    # kill se pehle 64 ticks
    f = {}

    for w in (8, 16, 64):                               # multi-scale aim
        sl = slice(KILL - w + 1, KILL + 1)
        f[f"aim_speed_mean_{w}"] = speed[:, sl].mean(1)
        f[f"aim_speed_max_{w}"] = speed[:, sl].max(1)
        f[f"head_dist_min_{w}"] = dist[:, sl].min(1)
    f["speed_ratio_8_64"] = f["aim_speed_mean_8"] / (f["aim_speed_mean_64"] + 1e-6)

    s64, d64 = speed[:, pre], dist[:, pre]              # timing (kill se kitne tick pehle)
    f["ticks_since_max_speed"] = 63 - s64.argmax(1)
    f["ticks_since_min_head_dist"] = 63 - d64.argmin(1)

    acc = np.diff(s64, axis=1)                          # smoothness
    jerk = np.diff(acc, axis=1)
    f["jerk_absmax"] = np.abs(jerk).max(1)
    f["jerk_absmean"] = np.abs(jerk).mean(1)
    f["yaw_zero_frac"] = (yw[:, pre] == 0).mean(1)
    f["pitch_zero_frac"] = (py[:, pre] == 0).mean(1)
    f["yaw_sign_changes"] = (np.diff(np.sign(yw[:, pre]), axis=1) != 0).sum(1)

    post = slice(KILL + 1, S.shape[1])                  # kill ke baad ke 32 ticks
    f["post_speed_mean"] = speed[:, post].mean(1)
    f["post_speed_max"] = speed[:, post].max(1)
    f["post_shots"] = shot[:, post].sum(1)

    f["pre_shots_64"] = shot[:, pre].sum(1)             # shot timing
    f["first_shot_ticks_before"] = np.where(shot[:, pre].any(1), 63 - shot[:, pre].argmax(1), -1)

    d3 = np.sqrt((S[:, :, CI["attacker_X"]] - S[:, :, CI["victim_X"]]) ** 2 +
                 (S[:, :, CI["attacker_Y"]] - S[:, :, CI["victim_Y"]]) ** 2 +
                 (S[:, :, CI["attacker_Z"]] - S[:, :, CI["victim_Z"]]) ** 2)
    f["engage_dist"] = d3[:, KILL]
    f["engage_dist_mean_64"] = d3[:, pre].mean(1)
    f["approach_64"] = d3[:, KILL - 63] - d3[:, KILL]

    return pd.concat([base, pd.DataFrame(f).astype(np.float32)], axis=1)


if __name__ == "__main__":
    import sys
    ver = sys.argv[1] if len(sys.argv) > 1 else "v1"
    fn = make_features_v2 if ver == "v2" else make_features
    name = "features_v2" if ver == "v2" else "features"
    OUT = cfg["paths"]["processed"]
    X = np.load(f"{OUT}/sequences.npy", mmap_mode="r")
    meta = pd.read_parquet(f"{OUT}/meta.parquet")
    parts = [fn(np.asarray(X[s:s + 5000])) for s in tqdm(range(0, len(X), 5000))]
    F = pd.concat(parts, ignore_index=True)
    assert len(F) == len(meta)
    F.to_parquet(f"{OUT}/{name}.parquet", index=False)
    print(name, F.shape, "| NaN:", int(F.isna().sum().sum()))