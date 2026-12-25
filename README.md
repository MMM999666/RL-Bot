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
- **PPO (sterkste), SAC en TD3** ondersteuning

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

### PPO — Sterkste configuratie (aanbevolen)
```bash
python train.py
```
- Groter netwerk (256x256)
- 20 miljoen stappen
- Geoptimaliseerde hyperparameters

### SAC (alternatief)
```bash
python train_sac.py
```

### TD3 (experimenteel)
```bash
python train_td3.py
```

## Vergelijking

| Aspect | PPO (beste) | SAC | TD3 |
|--------|-------------|-----|-----|
| Stabiliteit | **Hoogste** | Goed | Goed |
| Eindprestatie | **Sterkst** | Goed | Matig |
| Sample efficiency | Lager | **Hoog** | Hoog |
| Aanbevolen stappen | 20M | 5M | 5M |

**Aanbeveling:** Gebruik **PPO** (`python train.py`). Dit is de sterkste en meest betrouwbare configuratie.

## Analyse van training curves

```bash
python analyze_curves.py
```

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — **sterkste PPO training**
- `train_sac.py` — SAC training
- `train_td3.py` — TD3 training
- `analyze_curves.py` — analyse van training curves
- `fast_obs.py` — snelle frame stacking + lichte attention
- `advanced_obs.py` — originele advanced observation
- `advanced_rewards.py` — advanced rewards
- `requirements.txt`
