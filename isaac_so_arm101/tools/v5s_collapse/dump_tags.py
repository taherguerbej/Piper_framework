import sys
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
p = sys.argv[1]
ea = EventAccumulator(p, size_guidance={'scalars': 0})
ea.Reload()
tags = ea.Tags()['scalars']
print(f"{len(tags)} scalar tags")
for t in sorted(tags):
    s = ea.Scalars(t)
    print(f"  {t:55s} n={len(s):5d}  first={s[0].value:.6g} last={s[-1].value:.6g}")
