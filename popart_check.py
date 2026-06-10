"""Find PopArt state and value heads in checkpoint + confirm denormalize in GAE."""
import torch, glob, os
ROOT="/workspace/webagent_rl_plus"
RUN=os.environ.get("AUDIT_RUN","v25f")
ck=sorted(glob.glob(f"{ROOT}/checkpoints/{RUN}/*.pt"))
sd=torch.load(ck[-1],map_location="cpu")
keys=list(sd.keys()) if isinstance(sd,dict) else []
print("checkpoint:",os.path.basename(ck[-1]),"| total keys:",len(keys))
# is it wrapped? (policy_state_dict + popart + iteration)
if isinstance(sd,dict):
    top=[k for k in sd.keys() if not hasattr(sd[k],"shape")]
    print("non-tensor top keys:",top)
    for k in sd.keys():
        if not hasattr(sd[k],"shape") and k!="policy_state_dict":
            print(f"  {k}: {sd[k] if not isinstance(sd[k],dict) else list(sd[k].keys())[:8]}")
# look for value/popart anywhere
allk = keys
if "policy_state_dict" in (keys if isinstance(sd,dict) else []):
    allk = list(sd["policy_state_dict"].keys())
    print("\n(unwrapped policy_state_dict, keys:",len(allk),")")
val=[k for k in allk if "value" in k.lower()]
pa=[k for k in allk if any(x in k.lower() for x in ("popart","mu","sigma","running_mean","running_var"))]
print("value heads:",val[:6])
print("popart tensors:",pa[:6])
