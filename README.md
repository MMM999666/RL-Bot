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
- **PPO, SAC en TD3** ondersteuning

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

### SAC
```bash
python train_sac.py
```

### TD3
```bash
python train_td3.py
```

## Vergelijking: PPO vs SAC vs TD3

| Aspect | PPO | SAC | TD3 |
|--------|-----|-----|-----|
| Type | On-policy | Off-policy | Off-policy |
| Policy | Stochastisch | Stochastisch | **Deterministisch** |
| Sample efficiency | Lager | Hoog | Hoog |
| Exploratie | Entropy | Entropy (auto) | Noise |
| Stabiliteit | Zeer hoog | Goed | Goed |
| Snelheid per update | Snel | Middel | Middel |
| Aanbevolen stappen | 15M | 5M | 5M |
| Beste voor | Betrouwbaar | Snelle progressie | Precieze controle |

### SAC vs TD3
- **SAC**: beter in exploratie door entropy. Vaak stabieler in complexe omgevingen.
- **TD3**: deterministisch, soms iets efficiënter als de optimale policy weinig random is. Minder exploratie.
- **Voor Rocket League**: SAC is meestal de betere keuze van de twee off-policy algoritmes.

**Aanbeveling:**
1. Start met **PPO**
2. Probeer **SAC** voor snellere progressie
3. TD3 is optioneel (vaak minder sterk dan SAC in Rocket League)

## Analyse van training curves

```bash
python analyze_curves.py
```

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — PPO training
- `train_sac.py` — SAC training
- `train_td3.py` — TD3 training
- `analyze_curves.py` — analyse van training curves
- `fast_obs.py` — snelle frame stacking + lichte attention
- `advanced_obs.py` — originele advanced observation
- `advanced_rewards.py` — advanced rewards
- `requirements.txt`
