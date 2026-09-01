import sys, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
p = sys.argv[1]
ea = EventAccumulator(p, size_guidance={'scalars': 0}); ea.Reload()
def S(t):
    s = ea.Scalars(t); return np.array([x.step for x in s]), np.array([x.value for x in s])
tags = ea.Tags()['scalars']
D = {t: S(t)[1] for t in tags}
steps = S('Train/mean_reward')[0]
iv = D['Metrics/v5s/in_view_frac']
def sm(x, k=21):
    return np.convolve(x, np.ones(k)/k, mode='same')
ivs = sm(iv)
pk = int(np.argmax(ivs))
print(f"in_view_frac  raw peak {iv.max():.4f} @{steps[iv.argmax()]}   smoothed(21) peak {ivs[pk]:.4f} @{steps[pk]}   final {iv[-1]:.4f}")
rew = D['Train/mean_reward']; rs = sm(rew); rpk = int(np.argmax(rs))
print(f"mean_reward   raw peak {rew.max():.3f} @{steps[rew.argmax()]}   smoothed peak {rs[rpk]:.3f} @{steps[rpk]}   final {rew[-1]:.3f}")

order = ['Metrics/v5s/in_view_frac','Metrics/v5s/in_rect_frac','Metrics/v5s/bearing_deg_mean',
         'Train/mean_reward','Train/mean_episode_length','Episode_Termination/time_out',
         'Episode_Reward/camera_align_coarse','Episode_Reward/camera_align_fine',
         'Episode_Reward/left_camera_pointing_cone','Episode_Reward/inter_arm_collision_penalty',
         'Episode_Reward/command_lead','Episode_Reward/action_l2','Episode_Reward/action_rate_l2',
         'Policy/mean_noise_std','Loss/entropy','Loss/value_function','Loss/surrogate','Loss/learning_rate',
         'Metrics/v5s/mean_abs_action','Metrics/v5s/frac_pinned_on_envelope',
         'Metrics/v5s/envelope_margin_min_rad','Metrics/v5s/inter_arm_min_dist',
         'Metrics/v5s/cam_target_dist_min','Metrics/v5s/abs_a_j6',
         'Metrics/v5r/command_lead_p_mean']
marks = [0,50,100,200,300,377,400,500,543,600,700,800,900,1000,1100,1200,1300,1400,1499]
idx = [int(np.argmin(np.abs(steps-m))) for m in marks]
w = 34
hdr = "metric".ljust(w) + "".join(f"{steps[i]:>9d}" for i in idx)
print("\n"+hdr); print("-"*len(hdr))
for t in order:
    if t not in D: continue
    v = D[t]
    print(t.replace('Episode_Reward/','R:').replace('Metrics/v5s/','M:').replace('Metrics/v5r/','M:').ljust(w) +
          "".join(f"{v[i]:>9.4g}" for i in idx))

print("\n=== change from smoothed-peak window (iters 360-400) to end (1460-1499), per-second reward terms ===")
a = slice(360,401); b = slice(1460,1500)
rows=[]
for t in sorted(tags):
    if not t.startswith('Episode_Reward/'): continue
    v=D[t]; x,y=v[a].mean(), v[b].mean(); rows.append((y-x, t, x, y))
tot0=sum(r[2] for r in rows); tot1=sum(r[3] for r in rows)
for d,t,x,y in sorted(rows):
    print(f"  {t.replace('Episode_Reward/',''):32s} {x:>9.4f} -> {y:>9.4f}   delta {d:>+9.4f}")
print(f"  {'TOTAL (per-second)':32s} {tot0:>9.4f} -> {tot1:>9.4f}   delta {tot1-tot0:>+9.4f}")
