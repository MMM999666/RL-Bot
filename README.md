# RL-Bot

Lokale neuraal netwerk bot voor Rocket League via RLBot + RLGym.

Dit is een **apart project** van Nexus-AI. Het bevat een volledig lokale AI-bot die getraind kan worden en daarna in Rocket League kan spelen.

## Functies

- Lokaal neuraal netwerk (PyTorch + Stable-Baselines3)
- Directe integratie met RLBot
- Uitgebreide observatie
- **Geoptimaliseerde beloningsfunctie** gericht op competitief spelen
- **Sterke aerial beloning** (alleen nuttige aerials)
- **Multi-agent** ondersteuning (1v1, 2v2, 3v3)
- Automatisch laden van getraind model
- Geoptimaliseerde PPO hyperparameters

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

Als er een `rocket_league_bot.zip` in de map staat, wordt dat getrainde model automatisch geladen.

## Training (geoptimaliseerd)

1. Start Rocket League + BakkesMod met de RLGym plugin
2. Pas in `train.py` indien nodig:
   - `TEAM_SIZE = 1` → 1, 2 of 3
   - `NUM_INSTANCES = 2` → verhoog als je genoeg RAM hebt
3. Run:

```bash
python train.py
```

Training is ingesteld op 20 miljoen stappen met sterkere hyperparameters. Checkpoints worden opgeslagen in `./checkpoints/`.

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — geoptimaliseerde training
- `requirements.txt`

## Beloningsfunctie (geoptimaliseerd)

- Hoge beloning voor goals en shots
- Sterke straf voor concede
- Nuttige aerials (dicht bij de bal, hoge snelheid)
- Positionering en boost management
- Bal naar het doel duwen

**Let op:** Training duurt lang en is zwaar. Dit is de sterkste configuratie die praktisch haalbaar is zonder custom complexere rewards of observation builders.
