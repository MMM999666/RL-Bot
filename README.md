# RL-Bot

Lokale neuraal netwerk bot voor Rocket League via RLBot.

Dit is een **apart project** van Nexus-AI. Het bevat een simpel PyTorch neuraal netwerk dat beslissingen neemt op basis van de game state.

## Functies

- Lokaal neuraal netwerk (PyTorch)
- Directe integratie met RLBot
- Genormaliseerde observaties (positie, snelheid, boost, etc.)
- Acties: throttle, steer, pitch, yaw, roll, jump, boost, handbrake

## Installatie

```bash
git clone https://github.com/MMM999666/RL-Bot.git
cd RL-Bot
pip install -r requirements.txt
```

## Gebruik met RLBot

1. Installeer [RLBot](https://rlbot.org)
2. Zet deze map als bot in de RLBot GUI
3. Start een match

De bot gebruikt standaard een ongetraind netwerk (random-achtig gedrag). 
Vervang `model.pth` later door een getraind model voor betere prestaties.

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — het neurale netwerk + `make_decision()`
- `requirements.txt`

## Toekomstige uitbreidingen

- Training met RLGym
- Betere observatie features
- Model opslaan/laden
- Multi-agent ondersteuning

**Let op:** Dit is een basisproject. Een ongetraind netwerk speelt nog niet goed. 
Voor goede bots is training met RLGym aanbevolen.
