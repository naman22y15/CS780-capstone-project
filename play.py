import torch
import cv2
import numpy as np
from obelix import OBELIX

# --------- MUST MATCH TRAINING ----------
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
OBS_DIM = 18
HIDDEN = 64   # same as training


# --------- COPY SAME MODEL CLASS ----------
class ActorCritic(torch.nn.Module):
    def __init__(self, obs_dim=18, hidden=64, num_actions=5):
        super().__init__()

        def layer(in_f, out_f, gain=np.sqrt(2)):
            lin = torch.nn.Linear(in_f, out_f)
            torch.nn.init.orthogonal_(lin.weight, gain=gain)
            torch.nn.init.constant_(lin.bias, 0.0)
            return lin

        self.backbone = torch.nn.Sequential(
            layer(obs_dim, hidden), torch.nn.LayerNorm(hidden), torch.nn.ReLU(),
            layer(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.ReLU(),
            layer(hidden, hidden), torch.nn.LayerNorm(hidden), torch.nn.ReLU(),
        )

        self.actor_head  = layer(hidden, num_actions, gain=0.01)
        self.critic_head = layer(hidden, 1, gain=1.0)

    def forward(self, x):
        h = self.backbone(x)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)


# --------- LOAD CHECKPOINT ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load("weights_icm_ppo/icm_ppo_best.pt", map_location=device)

model = ActorCritic(OBS_DIM, HIDDEN, len(ACTIONS)).to(device)
model.load_state_dict(ckpt["model"])   # IMPORTANT
model.eval()


# --------- ENV ----------
bot = OBELIX(
    scaling_factor=5,
    arena_size=500,
    max_steps=2000,
    wall_obstacles=True,     # match training
    difficulty=3             # match training
)

state = bot.reset()
state = torch.tensor(state, dtype=torch.float32).to(device)

episode_reward = 0


# --------- PLAY ----------
for step in range(2000):

    with torch.no_grad():
        logits, _ = model(state.unsqueeze(0))
        action = torch.argmax(logits, dim=-1).item()

    move = ACTIONS[action]

    next_state, reward, done = bot.step(move, render=True)

    state = torch.tensor(next_state, dtype=torch.float32).to(device)
    episode_reward += reward

    print(f"Step {step} | Action {move} | Reward {reward} | Total {episode_reward}")

    # slow down for visibility
    cv2.waitKey(30)

    if done:
        print("Finished! Total reward:", episode_reward)
        break

cv2.waitKey(0)