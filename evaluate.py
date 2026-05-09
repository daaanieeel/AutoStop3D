import pybullet as p
import pybullet_data
import numpy as np
import torch
import torch.nn as nn
import time
import os
import pandas as pd  # Make sure to install pandas: pip install pandas

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FOLDER_PATH = "autostop_crossq"
CSV_PATH = "training_stats.csv"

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

def run_eval():
    if not os.path.exists(CSV_PATH):
        print(f"Error: {CSV_PATH} not found.")
        return
    
    df = pd.read_csv(CSV_PATH)
    client = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.resetDebugVisualizerCamera(cameraDistance=6, cameraYaw=0, cameraPitch=-30, cameraTargetPosition=[2, 0, 0])
    time.sleep(20)

    model = CrossQNet(2, 2).to(DEVICE)

    for index, row in df.iterrows():
        epoch = int(row['Epoch'])
        avg_reward = row['Avg_Reward']
        epsilon = row['Epsilon']
        
        checkpoint_path = os.path.join(FOLDER_PATH, f"checkpoint_{epoch}.pt")

        if not os.path.exists(checkpoint_path):
            continue

        # Load weights
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint)
        model.eval()

        print(f"\nEvaluating Epoch {epoch}")

        for trial in range(3):
            p.resetSimulation() # <--- THIS IS THE CULPRIT (wipes the GUI)
            p.setGravity(0, 0, -9.81)
            p.loadURDF("plane.urdf")
            
            # --- REDRAW TEXT HERE ---
            # We put it after resetSimulation so it actually stays on screen
            info_text = f"Epoch: {epoch} | Reward: {avg_reward} | Eps: {epsilon}"
            p.addUserDebugText(info_text, [0, 0, 2.5], textColorRGB=[0, 0, 0], textSize=1.8, lifeTime=0)
            
            target_x = np.random.uniform(3.0, 5.0) 
            car_id = p.loadURDF("car.urdf", [0, 0, 0.1])
            p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.1, 1.0, 0.5]), 
                              basePosition=[target_x, 0, 0.5])
            
            done = False
            steps = 0
            while not done and steps < 150:
                pos, _ = p.getBasePositionAndOrientation(car_id)
                vel, _ = p.getBaseVelocity(car_id)
                state = np.array([(target_x - pos[0]) * 0.2, vel[0] * 0.1], dtype=np.float32)
                
                with torch.no_grad():
                    action = model(torch.as_tensor(state, device=DEVICE).unsqueeze(0)).argmax().item()
                
                force, target_v = (200.0, 60.0) if action == 0 else (450.0, 0.0)
                for _ in range(8):
                    for j in [0,1,2,3]:
                        p.setJointMotorControl2(car_id, j, p.VELOCITY_CONTROL, targetVelocity=target_v, force=force)
                    p.stepSimulation()
                
                time.sleep(0.01)
                steps += 1
                if (target_x - pos[0]) < 0.0 or (vel[0] < 1.5 and (target_x - pos[0]) < 0.7) or steps >= 149:
                    done = True

    print("Finished.")

if __name__ == "__main__":
    run_eval()