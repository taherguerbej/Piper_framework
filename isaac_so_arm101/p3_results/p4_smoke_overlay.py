"""Phase A failure overlays: 4 frames, BOTH heads, GT vs prediction."""
import sys; sys.path.insert(0,"src")
from pathlib import Path
import numpy as np, torch, imageio.v3 as iio
sys.argv=["x","--phase","a"]
import importlib.util
spec=importlib.util.spec_from_file_location("sm","scripts/vision/p4_smoke.py")
sm=importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)   # reuses model+predict

OD=Path("p3_results/p4_smoke/spotcheck"); OD.mkdir(parents=True, exist_ok=True)
idx=sm.where("train", regime=0)[:64][[3,17,31,55]]
K=sm.K_np
def mark(img,x,y,c,k=6,r=8,thick=1):
    Hh,Ww=img.shape[:2]
    for dd in range(-r,r+1):
        for t in range(-thick,thick+1):
            for (a,b) in ((int(y*k)+dd,int(x*k)+t),(int(y*k)+t,int(x*k)+dd)):
                if 0<=a<Hh and 0<=b<Ww: img[a,b]=c
rows=[]
nets={}
for kind,ck in (("a","p3_results/p4_smoke/phaseA_heada.pt"),("b","p3_results/p4_smoke/phaseA_headb.pt")):
    n=sm.Net(sm.HeadDirect() if kind=="a" else sm.HeadGeom()).to(sm.DEV)
    n.load_state_dict(torch.load(ck,map_location=sm.DEV)); n.eval(); nets[kind]=n
for i in idx:
    ii=np.array([i])
    img=np.kron(sm.z["rgb"][i],np.ones((6,6,1),np.uint8))
    uvt=sm.UV[i]; mark(img,uvt[0],uvt[1],np.array([255,255,255],np.uint8))   # GT: white
    line=[f"frame {i}"]
    for kind,col in (("a",np.array([0,0,0],np.uint8)),("b",np.array([255,215,0],np.uint8))):
        p=sm.predict(nets[kind],kind,ii)[0]
        e=np.linalg.norm(p-sm.PC[i])*1000
        u=p[0]/p[2]*K[0,0]+K[0,2]; v=p[1]/p[2]*K[1,1]+K[1,2]
        mark(img,u,v,col)
        line.append(f"head {kind}: {e:7.3f} mm")
    name=f"phaseA_frame{i:04d}.png"; iio.imwrite(OD/name,img); rows.append((name,line))
print("GT = white +   head (a) = black +   head (b) = gold +\n")
for name,line in rows: print(f"  {name:<26}" + "   ".join(line[1:]))
print(f"\nwrote {len(rows)} overlays -> {OD}")
