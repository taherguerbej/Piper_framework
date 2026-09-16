"""Item 3, two-window rule: at the end of block b, fire if mean(A[b-K+1..b]) - mean(A[b-2K+1..b-K]) <= delta.
Effective floor = 200K iterations (needs 2K blocks). SE of the difference = sqrt(2/K) * SE_block."""
import json, numpy as np
c = json.load(open('/mnt/data/oscbf-piper-fork/artifacts/sprint1_prereg_2026-09-16/item3_calibration.json'))['curves']
SE = 0.0127
print(f"SE_block = {SE}  ->  SE of the two-window difference: " + "  ".join(f"K={K}: {np.sqrt(2/K)*SE:.4f}" for K in (2,3,4,5)))
print("\nSlope blindness: the rule cannot see a rise slower than delta/K per block (per 100 it) -> over 1500 remaining iterations:")
for K in (2,3,4,5):
    print(f"  K={K}: " + "  ".join(f"d={d:.3f}: {d/K:.4f}/blk = +{15*d/K:.3f} missed" for d in (0.010,0.015,0.020,0.030)))
print(f"\n{'(K,delta)':14s} " + " ".join(f"{n:>14s}" for n in c) + "   no-fire   fire-it range   forgone gain (A last quarter - A at fire) range")
res = {}
for K in (2,3,4,5):
    for d in (0.010, 0.015, 0.020, 0.030):
        row=[]; its=[]; gains=[]; nf=0
        for name, r in c.items():
            A=np.array(r['A']); fired=None
            for b in range(2*K-1, 20):
                if A[b-K+1:b+1].mean() - A[b-2*K+1:b-K+1].mean() <= d:
                    fired=b; break
            if fired is None: nf+=1; row.append("     no-fire ")
            else:
                g=A[15:].mean()-A[fired]; its.append(100*(fired+1)); gains.append(g); row.append(f"it{100*(fired+1):5d} {g:+.3f}")
        res[f"K{K}_d{d}"]=dict(fired=its, gain=gains, no_fire=nf)
        print(f"K={K} d={d:.3f}   " + " ".join(f"{x:>14s}" for x in row) + f"   {nf}       {min(its) if its else '-':>4}-{max(its) if its else '-':<4}      {min(gains) if gains else 0:+.3f}..{max(gains) if gains else 0:+.3f}")
json.dump(res, open('/mnt/data/oscbf-piper-fork/artifacts/sprint1_prereg_2026-09-16/item3_calibration_v2.json','w'), indent=1)
