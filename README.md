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

1. Start Rocket League + BakkesMod met de RLGym plugin
2. In `train.py` kun je kiezen:
   - `USE_FAST_OBS = True` → snelle frame stacking + lichte attention (aanbevolen)
   - `USE_FAST_OBS = False` → originele AdvancedObsBuilder
3. Run:

```bash
python train.py
```

## Analyse van training curves

Na de training:

```bash
python analyze_curves.py
```

Dit maakt:
- Een tekstuele samenvatting in de terminal
- Een grafiek: `training_curves.png`

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — training
- `analyze_curves.py` — analyse van training curves
- `fast_obs.py` — snelle frame stacking + lichte attention
- `advanced_obs.py` — originele advanced observation
- `advanced_rewards.py` — advanced rewards
- `requirements.txt`

## Fast Frame Stacking + Attention

- Stack van slechts **2 frames** (geen merkbare vertraging)
- Lichte attention (gemiddelde + max over entities)
- Compacte observatie (64 features per frame)
- Doel: betere context zonder snelheidsverlies

**Let op:** Training duurt lang. De fast versie is ontworpen om even snel of sneller te zijn dan de vorige AdvancedObs.
