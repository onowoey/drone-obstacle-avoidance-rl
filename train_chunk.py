import os, json, time
import numpy as np
import torch
torch.set_num_threads(4)
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
from gymnasium.wrappers import FlattenObservation
from obstacle_avoidance_env import ObstacleAvoidanceAviary, GOAL_POS, GOAL_RADIUS

RUN_DIR="logs/run"; MODEL_F=RUN_DIR+"/model.zip"; VECN_F=RUN_DIR+"/vec_normalize.pkl"; HIST_F=RUN_DIR+"/history.json"
N_ENVS=4; CHUNK=int(os.environ.get("CHUNK_STEPS","50000"))
os.makedirs(RUN_DIR, exist_ok=True)
def mk(): return FlattenObservation(ObstacleAvoidanceAviary(gui=False))
def evaluate(model, vecn, n_ep=5):
    ee=VecNormalize(DummyVecEnv([mk]), norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    ee.obs_rms=vecn.obs_rms
    R=[]; S=[]
    for _ in range(n_ep):
        obs=ee.reset(); done=False; tot=0.0; last=None
        while not done:
            a,_=model.predict(obs, deterministic=True)
            obs,r,d,info=ee.step(a); tot+=float(r[0]); done=bool(d[0])
            last=ee.envs[0].env._getDroneStateVector(0)[0:3].copy()
        R.append(tot); S.append(float(np.linalg.norm(GOAL_POS-last)<GOAL_RADIUS))
    ee.close(); return float(np.mean(R)), float(np.std(R)), float(np.mean(S))
def main():
    if os.path.exists(MODEL_F) and os.path.exists(VECN_F):
        train_env=VecNormalize.load(VECN_F, make_vec_env(mk,n_envs=N_ENVS))
        train_env.training=True; train_env.norm_reward=True
        model=PPO.load(MODEL_F, env=train_env, device="cpu")
        hist=json.load(open(HIST_F)) if os.path.exists(HIST_F) else []
        print("[RESUME] so far =", model.num_timesteps)
    else:
        train_env=VecNormalize(make_vec_env(mk,n_envs=N_ENVS), norm_obs=True, norm_reward=True, clip_obs=10.0)
        model=PPO("MlpPolicy", train_env, n_steps=2048, batch_size=64, n_epochs=10,
                  gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01, vf_coef=0.5,
                  max_grad_norm=0.5, learning_rate=3e-4,
                  policy_kwargs=dict(net_arch=[dict(pi=[256,256],vf=[256,256])]),
                  verbose=0, device="cpu")
        hist=[]; print("[NEW] fresh model")
    t=time.time(); model.learn(total_timesteps=CHUNK, reset_num_timesteps=False); dt=time.time()-t
    mr,sr,su=evaluate(model, train_env, 5)
    hist.append({"timesteps":int(model.num_timesteps),"eval_mean":mr,"eval_std":sr,"success":su})
    model.save(MODEL_F); train_env.save(VECN_F); json.dump(hist, open(HIST_F,"w"), indent=2)
    print("[CHUNK] +%d in %.1fs total=%d eval=%.1f±%.1f success=%.0f%%"%(CHUNK,dt,model.num_timesteps,mr,sr,su*100))
    train_env.close()
main()
