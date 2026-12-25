# RL-Bot

Lokale neuraal netwerk bot voor Rocket League via RLBot + RLGym.

Dit is een **apart project** van Nexus-AI. Het bevat een volledig lokale AI-bot die getraind kan worden en daarna in Rocket League kan spelen.

## Functies

- Lokaal neuraal netwerk (PyTorch + Stable-Baselines3)
- Directe integratie met RLBot
- **Advanced Observation Builder** (relatieve posities, boost pads, tegenstanders, allies)
- **Advanced Rewards** (kickoff, boost pickup, sterke aerials)
- **Geoptimaliseerde beloningsfunctie** gericht op competitief spelen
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

Training is ingesteld op 20 miljoen stappen. Checkpoints worden opgeslagen in `./checkpoints/`.

## Bestanden

- `bot.py` — RLBot agent
- `decision_network.py` — basis neuraal netwerk
- `train.py` — geoptimaliseerde training
- `advanced_obs.py` — Advanced Observation Builder
- `advanced_rewards.py` — Advanced Rewards (kickoff, boost pickup)
- `requirements.txt`

## Advanced Observation Builder

Geeft de bot:
- Relatieve positie en snelheid tot de bal
- Boost pads
- Informatie over allies en tegenstanders
- Orientatie (forward / up)
- Boost, on_ground, has_flip, is_demoed

## Advanced Rewards

- KickoffReward — beloning voor goede kickoff
- BoostPickupReward — beloning voor het pakken van boost
- StrongAerialReward — alleen nuttige aerials
- EventReward — goals, shots, saves, concede

**Let op:** Training duurt lang en is zwaar. Dit is de sterkste configuratie die praktisch haalbaar is.
