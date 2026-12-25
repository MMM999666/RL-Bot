"""
Lokale Decision Network voor Rocket League bot.
Neemt observatie als input en geeft acties terug.
"""

import torch
import torch.nn as nn
import numpy as np

class DecisionNetwork(nn.Module):
    def __init__(self, input_size=20, hidden_size=128, output_size=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size),
            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)

# Globaal model (kan later geladen worden vanuit een getraind bestand)
model = DecisionNetwork()
model.eval()

def make_decision(observation: np.ndarray) -> dict:
    """
    Neem een beslissing op basis van de observatie.
    
    Args:
        observation: numpy array met game state (genormaliseerd)
    
    Returns:
        dict met acties voor RLBot
    """
    with torch.no_grad():
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0)
        action = model(obs_tensor).squeeze(0).numpy()
    
    return {
        "throttle": float(np.clip(action[0], -1.0, 1.0)),
        "steer": float(np.clip(action[1], -1.0, 1.0)),
        "pitch": float(np.clip(action[2], -1.0, 1.0)),
        "yaw": float(np.clip(action[3], -1.0, 1.0)),
        "roll": float(np.clip(action[4], -1.0, 1.0)),
        "jump": bool(action[5] > 0.5),
        "boost": bool(action[6] > 0.3),
        "handbrake": bool(action[7] > 0.5),
    }

def save_model(path: str = "model.pth"):
    torch.save(model.state_dict(), path)

def load_model(path: str = "model.pth"):
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
