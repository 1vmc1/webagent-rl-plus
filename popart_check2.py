import torch, glob, os
ROOT="/workspace/webagent_rl_plus"; RUN=os.environ.get("AUDIT_RUN","v25f")
ck=sorted(glob.glob(f"{ROOT}/checkpoints/{RUN}/*.pt"))
sd=torch.load(ck[-1],map_location="cpu")
psd=sd["policy_state_dict"]
# find the actual critic head (value_net) not attention value_proj
critic=[k for k in psd if "value_net" in k]
print("CRITIC (value_net) keys:", critic)
for k in critic:
    print(f"  {k}: shape {tuple(psd[k].shape)}")
# heads
heads=[k for k in psd if any(x in k for x in ("actor","pointer","value_net","gru"))]
print("\npolicy heads:", heads)
# is popart saved anywhere in full checkpoint?
print("\nfull checkpoint top keys:", list(sd.keys()))
# check popart.py: is state saved/loaded at all?
src=open(f"{ROOT}/executor/popart.py").read() if os.path.exists(f"{ROOT}/executor/popart.py") else ""
print("\npopart.py has state_dict/save?:", "state_dict" in src or "save" in src)
print("popart.py mu/sigma persisted?:", "self.mu" in src, "self.sigma" in src)
