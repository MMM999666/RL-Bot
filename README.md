# RL-Bot

Lokale neuraal netwerk bot voor Rocket League via RLBot + RLGym.

Dit is een **apart project** van Nexus-AI. Het bevat een volledig lokale AI-bot die getraind kan worden en daarna in Rocket League kan spelen.

## Functies

- Lokaal neuraal netwerk (PyTorch + Stable-Baselines3)
- Directe integratie met RLBot
- **Fast Frame Stacking + Lichte Attention** (standaard aan)
- Advanced Observation Builder (optioneel)
- Advanced Rewards (kickoff, boost pickup, sterke aerials)
- Multi-agent ondersteuning (1v1, 2v2, 3v3)
- Automatisch laden van getraind model
- **Training curve analyse**
- **PPO en SAC** ondersteuning

## Installatie

```bash
git clone https://github.com/MMM999666/RL-Bot.git
cd RL-Bot
pip install -r requirements.txt
```

## Gebruik met RLBot (spelen)

1. Installeer [RLBot](https://rlbot.org)
2. Zet deze map als bot in de RLBot GUI
3. Start een match

## Training

### PPO (aanbevolen voor begin)
```bash
python train.py
```

### SAC (alternatief, vaak sample-efficienter)
```bash
python train_sac.py
```

## PPO vs SAC

| Aspect | PPO | SAC |
|--------|-----|-----|
| Type | On-policy | Off-policy |
| Sample efficiency | Lager | Hoger |
| Stabiliteit | Zeer stabiel | Goed, maar gevoeliger |
| Snelheid per update | Snel | Iets trager |
| Aanbevolen stappen | 15M | 5M |
| Beste voor | Betrouwbare training | Snellere progressie met minder data |

**Aanbeveling:** Start met PPO. Probeer SAC als je sneller resultaat wilt met minder stappen.

## Analyse van training curves

```bash
python analyze_curves.py
```

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — PPO training
- `train_sac.py` — SAC training
- `analyze_curves.py` — analyse van training curves
- `fast_obs.py` — snelle frame stacking + lichte attention
- `advanced_obs.py` — originele advanced observation
- `advanced_rewards.py` — advanced rewards
- `requirements.txt`
