import pybullet as p
import pybullet_data
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import collections
import random
import os
import time
import signal
import sys

DEVICE = torch.device("cuda")
NUM_ENVS = 64
BATCH_SIZE = 32768       
TRAIN_ITERATIONS = 4     
MEMORY_SIZE = 1000000     
SAVE_DIR = "autostop_crossq"
os.makedirs(SAVE_DIR, exist_ok=True)

class CrossQNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim)
        )
    def forward(self, x): return self.net(x)

class Worker:
    def __init__(self):
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.MAX_STEPS = 150 

    def reset(self):
        p.resetSimulation(physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.target_x = np.random.uniform(3.0, 5.0)
        self.car_id = p.loadURDF("car.urdf", [0, 0, 0.1], physicsClientId=self.client)
        self.wall_id = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 1.0, 0.5]), 
                                        basePosition=[self.target_x, 0, 0.5], physicsClientId=self.client)
        p.changeDynamics(self.car_id, -1, mass=10.0)
        self.steps = 0
        return self.get_state()

    def get_state(self):
        pos, _ = p.getBasePositionAndOrientation(self.car_id, physicsClientId=self.client)
        vel, _ = p.getBaseVelocity(self.car_id, physicsClientId=self.client)
        return [(self.target_x - pos[0]) * 0.2, vel[0] * 0.1]

    def step(self, action):
        force, target_v = (200.0, 60.0) if action == 0 else (450.0, 0.0)
        for _ in range(8):
            for j in [0,1,2,3]:
                p.setJointMotorControl2(self.car_id, j, p.VELOCITY_CONTROL, 
                                        targetVelocity=target_v, force=force, physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)
        self.steps += 1
        s = self.get_state()
        dist, speed = s[0] / 0.2, s[1] / 0.1 
        done, status = False, 0
        reward = (speed * 2.0) - (dist * 1.0)
        if speed < 1.5 and dist < 0.7:
            reward, done, status = 50000.0, True, 1
        elif dist < 0.0:
            reward, done, status = -5000.0, True, 2
        elif self.steps >= self.MAX_STEPS:
            reward, done, status = -1000.0, True, 3
        return s, reward, done, status

q_global = None
def signal_handler(sig, frame):
    print('\n[!] Saved to emergency_exit_model.pt...')
    if q_global:
        torch.save(q_global.state_dict(), os.path.join(SAVE_DIR, "emergency_exit_model.pt"))
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)

def train():
    global q_global
    envs = [Worker() for _ in range(NUM_ENVS)]
    q1 = CrossQNet(2, 2).to(DEVICE)
    q_global = q1 
    optimizer = optim.AdamW(q1.parameters(), lr=1e-3)
    buffer = collections.deque(maxlen=MEMORY_SIZE)
    reward_history, success_history = collections.deque(maxlen=500), collections.deque(maxlen=500)
    
    epsilon = 1.0 
    states = [e.reset() for e in envs]
    best_success = 0.0

    print(f"{'Epoch':>6} | {'Avg Reward':>10} | {'Success%':>10} | {'Eps':>6} | {'Speed'}")
    print("-" * 65)

    for epoch in range(1, 1000000):
        t0 = time.time()
        for i in range(NUM_ENVS):
            if random.random() < epsilon:
                action = 0 if random.random() < 0.85 else 1
            else:
                with torch.no_grad():
                    state_t = torch.as_tensor(states[i], dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    action = q1(state_t).argmax().item()
            
            ns, r, done, status = envs[i].step(action)
            buffer.append((states[i], action, r, ns, float(done)))
            if done:
                reward_history.append(r)
                success_history.append(1 if status == 1 else 0)
                states[i] = envs[i].reset()
            else:
                states[i] = ns

        if len(buffer) >= BATCH_SIZE:
            for _ in range(TRAIN_ITERATIONS):
                batch = random.sample(buffer, BATCH_SIZE)
                s_b = torch.from_numpy(np.array([x[0] for x in batch], dtype=np.float32)).to(DEVICE)
                a_b = torch.tensor([x[1] for x in batch], dtype=torch.long, device=DEVICE)
                r_b = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=DEVICE)
                ns_b = torch.from_numpy(np.array([x[3] for x in batch], dtype=np.float32)).to(DEVICE)
                d_b = torch.tensor([x[4] for x in batch], dtype=torch.float32, device=DEVICE)

                q_v = q1(s_b).gather(1, a_b.unsqueeze(1)).squeeze()
                with torch.no_grad():
                    target = r_b + 0.99 * q1(ns_b).max(1)[0] * (1 - d_b)
                
                loss = nn.functional.mse_loss(q_v, target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        epsilon = max(0.01, epsilon * 0.9997)
        if epoch % 50 == 0:
            elapsed = time.time() - t0
            avg_r = np.mean(reward_history) if reward_history else 0
            suc_p = (np.mean(success_history) * 100) if success_history else 0
            print(f"{epoch:6d} | {avg_r:10.1f} | {suc_p:9.1f}% | {epsilon:6.3f} | {50/elapsed:4.1f} ep/s")

            if suc_p > best_success:
                best_success = suc_p
                torch.save(q1.state_dict(), os.path.join(SAVE_DIR, "crossq_best.pt"))
                print(f" [PEAK] Saved best: {suc_p:.1f}%")

            if epoch % 500 == 0:
                torch.save(q1.state_dict(), os.path.join(SAVE_DIR, f"checkpoint_{epoch}.pt"))

if __name__ == "__main__":
    train()