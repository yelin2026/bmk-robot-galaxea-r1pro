"""recorded episode: every robot body (head, left arm and base included) against the lobby scan + the closed microwave body"""
import gzip, json, math, os, sys, collections, numpy as np
import serve_design as D
from serve_design import *
D.init(); from pxr import Usd, UsdGeom
rs=Usd.Stage.Open(M.ROB); xc=UsdGeom.XformCache(); links=[p.GetName() for p in rs.GetPrimAtPath("/r1pro").GetChildren()]; print(links)
import xml.etree.ElementTree as ET
R=ET.parse(M.URDF).getroot(); J={}
for j in R.findall("joint"):
    o=j.find("origin"); J[j.find("child").get("link")]=(j.get("name"),j.get("type"),j.find("parent").get("link"),[float(v) for v in (o.get("xyz") or "0 0 0").split()] if o is not None else [0,0,0],[float(v) for v in (o.get("rpy") or "0 0 0").split()] if o is not None else [0,0,0],[float(v) for v in (j.find("axis").get("xyz").split() if j.find("axis") is not None else (0,0,1))])
from scipy.spatial.transform import Rotation as Ro
def fk(q):
    c={}
    def T(l):
        if l in c: return c[l]
        if l=="base_link" or l not in J: c[l]=np.eye(4); return c[l]
        n,t,p,x,r,a=J[l]; A=np.eye(4); A[:3,:3]=Ro.from_euler("xyz",r).as_matrix(); A[:3,3]=x; v=q.get(n,0.)
        if t in ("revolute","continuous"): B=np.eye(4); B[:3,:3]=Ro.from_rotvec(np.array(a)*v).as_matrix(); A=A@B
        elif t=="prismatic": A[:3,3]+=A[:3,:3]@(np.array(a)*v)
        c[l]=T(p)@A; return c[l]
    return T
C={}
for l in links:
    pr=rs.GetPrimAtPath("/r1pro/"+l)
    try: p=M.sample(M.tris(rs,pr),8000)
    except Exception: continue
    if len(p) and l in J: C[l]=M.thin((np.c_[p,np.ones(len(p))]@np.linalg.inv(np.array(xc.GetLocalToWorldTransform(pr))))[:,:3],.02)
print("bodies",list(C)); W_=collections.defaultdict(lambda:(9,None))
L0={"left_arm_joint1":0.,"left_arm_joint2":1.5,"left_arm_joint4":-1.5}
for s in json.load(gzip.open(sys.argv[1],"rt")):
    q=dict(s["q"]); T=fk({**(json.loads(os.environ.get("LEFT","{}"))),**q}); Tb=M._T(s["base"])
    for l,P in C.items():
        if "wheel" in l or "steer" in l or l.startswith("base"): continue
        A=Tb@T(l); d=float(D.E_.k.query(P@A[:3,:3].T+A[:3,3],distance_upper_bound=.4)[0].min()); d=min(d,.4)
        if d<W_[l][0]: W_[l]=(round(d,3),s["t"])
for l,v in sorted(W_.items(),key=lambda x:x[1][0]): print(l,v)
