import os, json
import numpy as np
import torch; torch.set_num_threads(4)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from gymnasium.wrappers import FlattenObservation
from obstacle_avoidance_env import (ObstacleAvoidanceAviary, GOAL_POS, GOAL_RADIUS,
                                    START_POS, OBSTACLE_CONFIGS)
RUN="logs/run"
def mk(): return FlattenObservation(ObstacleAvoidanceAviary(gui=False))
env=VecNormalize.load(RUN+"/vec_normalize.pkl", DummyVecEnv([mk]))
env.training=False; env.norm_reward=False
model=PPO.load(RUN+"/model.zip", env=env, device="cpu")

results=[]
for ep in range(8):
    obs=env.reset(); done=False; tot=0.0; steps=0; traj=[]
    while not done:
        a,_=model.predict(obs, deterministic=True)
        obs,r,d,info=env.step(a); done=bool(d[0]); tot+=float(r[0]); steps+=1
        traj.append(env.envs[0].env._getDroneStateVector(0)[0:3].copy())
    fp=traj[-1]; dist=float(np.linalg.norm(GOAL_POS-fp))
    results.append(dict(total=tot,steps=steps,dist=dist,success=dist<GOAL_RADIUS,traj=np.array(traj)))
    print("ep%d reward=%.1f steps=%d dist=%.2f %s"%(ep+1,tot,steps,dist,"OK" if dist<GOAL_RADIUS else "x"))

succ=np.mean([r["success"] for r in results]); mr=np.mean([r["total"] for r in results])
print("=== mean reward %.2f, success %.0f%% ==="%(mr,succ*100))

# 1) 궤적 3D
fig=plt.figure(figsize=(10,8)); ax=fig.add_subplot(111,projection="3d")
for ox,oy,oz,rad in OBSTACLE_CONFIGS:
    th=np.linspace(0,2*np.pi,30); zc=np.linspace(0,oz*2,10); T,Z=np.meshgrid(th,zc)
    ax.plot_surface(ox+rad*np.cos(T), oy+rad*np.sin(T), Z, alpha=0.3, color="red")
for res in results:
    tr=res["traj"]; c="green" if res["success"] else "gray"; a=0.85 if res["success"] else 0.45
    ax.plot(tr[:,0],tr[:,1],tr[:,2],color=c,alpha=a,linewidth=1.6)
ax.scatter(*START_POS,color="blue",s=120,label="Start")
ax.scatter(*GOAL_POS,color="green",s=220,marker="*",label="Goal")
ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
ax.set_title("Drone Trajectories (green=success, gray=fail) | retrained %dk steps"%(model.num_timesteps//1000))
ax.legend(); plt.tight_layout(); plt.savefig("images/trajectories.png",dpi=150); plt.close()
print("saved images/trajectories.png")

# 2) 보상 곡선 from history
hist=json.load(open(RUN+"/history.json"))
xs=[h["timesteps"] for h in hist]; ys=[h["eval_mean"] for h in hist]; es=[h["eval_std"] for h in hist]
plt.figure(figsize=(9,5))
plt.errorbar(xs,ys,yerr=es,marker="o",capsize=3,color="#1f77b4")
plt.axhline(0,color="gray",ls="--",lw=0.8)
plt.xlabel("Timesteps"); plt.ylabel("Eval mean reward (5 ep)")
plt.title("PPO Learning Curve (re-trained in sandbox)")
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig("images/reward_curve.png",dpi=150); plt.close()
print("saved images/reward_curve.png")

json.dump(dict(mean_reward=mr,success_rate=succ,timesteps=int(model.num_timesteps),
               episodes=[dict(reward=r["total"],steps=r["steps"],dist=r["dist"],success=bool(r["success"])) for r in results]),
          open(RUN+"/eval_summary.json","w"),indent=2)
env.close()
