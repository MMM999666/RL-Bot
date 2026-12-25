# RL-Bot

Lokale neuraal netwerk bot voor Rocket League via RLBot + RLGym.

Dit is een **apart project** van Nexus-AI. Het bevat een volledig lokale AI-bot die getraind kan worden en daarna in Rocket League kan spelen.

## Functies

- Lokaal neuraal netwerk (PyTorch + Stable-Baselines3)
- Directe integratie met RLBot
- Uitgebreide observatie (positie, snelheid, rotatie, boost, wheel contact, etc.)
- Volledige beloningsfunctie inclusief **aerials**
- **Multi-agent** ondersteuning (1v1, 2v2, 3v3)
- Automatisch laden van getraind model
- Training met RLGym + PPO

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

Als er een `rocket_league_bot.zip` in de map staat, wordt dat getrainde model automatisch geladen. Anders valt de bot terug op het basisnetwerk.

## Training

1. Start Rocket League + BakkesMod met de RLGym plugin
2. Pas in `train.py` de variabelen aan als je wilt:
   - `TEAM_SIZE = 1` → 1, 2 of 3 voor 1v1 / 2v2 / 3v3
   - `NUM_INSTANCES = 1` → verhoog voor meer parallelle matches
3. Run:

```bash
python train.py
```

Checkpoints worden opgeslagen in `./checkpoints/`. Het eindmodel wordt `rocket_league_bot.zip`.

## Bestanden

- `bot.py` — RLBot agent (laadt automatisch getraind model)
- `decision_network.py` — basis neuraal netwerk
- `train.py` — volledige training met aerial + multi-agent
- `requirements.txt`

## Beloningsfunctie (samenvatting)

- Snelheid richting bal / bal richting doel
- Bal aanraken + shot + goal
- Afstand tot bal en doel
- Boost bewaren
- **Aerials** (hoogte, verticale snelheid, bal aanraken in de lucht)
- Negatieve beloning voor concede

**Let op:** Training duurt lang (miljoenen stappen) en vereist Rocket League + BakkesMod. Een ongetraind model speelt nog niet goed. Multi-agent training is zwaarder voor je PC.
