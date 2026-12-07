import numpy as np, yaml

cols = yaml.safe_load(open("configs/config.yaml"))["columns"]["all"]
X = np.load("data/processed/sequences.npy", mmap_mode="r")
S = np.asarray(X[:5000])                      # pehli 5000 windows

for name in ["attacker_kill", "attacker_shot", "is_kill_headshot"]:
    m = S[:, :, cols.index(name)].mean(axis=0)  # har tick ka mean
    top = np.argsort(-m)[:5]
    print(name, "| top ticks:", top.tolist(), "| values:", np.round(m[top], 4).tolist())

k = cols.index("attacker_kill")
has = (S[:, :, k] > 0).sum(axis=1)
print("windows with 0 kill flags:", int((has == 0).sum()), "| with 1:", int((has == 1).sum()), "| with 2+:", int((has >= 2).sum()))
print("unique values of attacker_kill:", np.unique(S[:, :, k])[:10])

hd = cols.index("attacker_pitch_head_delta")
m2 = np.abs(S[:, :, hd]).mean(axis=0)
print("pitch_head_delta |mean| at ticks 0,100,200,220,224,230,255:", np.round(m2[[0,100,200,220,224,230,255]], 4).tolist())