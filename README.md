# Super XV Predictor 🏉

Weekly predictions for the **Super XV**, the Portuguese rugby championship: the probability of each team winning, the expected score and tries of every game, and how the season is likely to end (top 8, semi-finals, final, title and relegation).

Every prediction is saved before the games are played, and checked against the real results the following week.

## Latest predictions

*15 Dec 2026, after round 7 (39 of 66 regular-phase games played).*

### Round 8

| Home | Away | Pts home | Pts away | Tries home | Tries away | Home win | Away win |
|---|---|:-:|:-:|:-:|:-:|:-:|:-:|
| CR São Miguel | GDS Cascais | 14 | 38 | 1.8 | 5.5 | 9% | 90% |
| CDUL | CF Belenenses | 27 | 25 | 3.3 | 3.0 | 53% | 44% |
| GD Direito | SL Benfica | 29 | 23 | 3.6 | 2.7 | 60% | 37% |
| CDUP | RC Santarém | 31 | 20 | 4.0 | 2.4 | 70% | 29% |
| AAC | CR Técnico | 21 | 30 | 2.5 | 3.8 | 31% | 67% |
| CR Setúbal | Agronomia Rugby | 9 | 57 | 1.2 | 8.6 | 1% | 99% |

### Season

| Team | Exp. points | Top 8 | Semis | Final | Champion | Relegated |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| GDS Cascais | 47 | 100% | 86% | 57% | **37%** | 0% |
| GD Direito | 41 | 100% | 76% | 44% | 23% | 0% |
| SL Benfica | 41 | 100% | 66% | 31% | 14% | 0% |
| CDUL | 37 | 100% | 59% | 26% | 11% | 0% |
| CF Belenenses | 33 | 100% | 56% | 25% | 11% | 0% |
| CR Técnico | 31 | 97% | 16% | 3% | 1% | 0% |
| Agronomia Rugby | 27 | 92% | 34% | 13% | 4% | 0% |
| CR São Miguel | 24 | 76% | 6% | 1% | 0% | 0% |
| AAC | 22 | 35% | 1% | 0% | 0% | 0% |
| CDUP | 8 | 0% | 0% | 0% | 0% | 7% |
| RC Santarém | 6 | 0% | 0% | 0% | 0% | 29% |
| CR Setúbal | 3 | 0% | 0% | 0% | 0% | **64%** |

*All predictions: [`predictions/history.csv`](predictions/history.csv) (season, week by week) and [`predictions/games/`](predictions/games/) (one file per round, with the real results added once played).*

### Title and relegation chances by round

<p align="center">
  <img src="figures/evolution.png" alt="Probability of winning the title and of relegation after each round" width="700">
</p>

*Figure 1. Probability of winning the title (left) and of being relegated (right) after each round, for teams with at least a 5% chance at some point. Each point comes from 10,000 simulations of the rest of the season, using only the games played up to that round. Rounds 0–7 were rebuilt afterwards; from round 8 on, each prediction is saved before the games.*

## Model

The model has three layers. All parameters (home advantage, team ratings, a, b, c0 and c1) are estimated from past games and re-estimated every week.

**1. Team strength (Massey-tanh).** Every game gives one equation:

```
50·tanh(margin/50) = home advantage + rating_home − rating_away
```

The ratings that best fit all games at once are found by least squares. The tanh saturates the margin, so blowouts count less: a 10-point win counts as 10, a 50-point win as 38 and a 100-point win as 48. Last season's games count with half weight.

**2. Tries (Poisson).** The expected margin d = home advantage + rating_home − rating_away sets the expected tries of each team:

```
expected tries_home = e^(a + b·d)
expected tries_away = e^(a − b·d)
```

In each simulation, the actual number of tries is drawn from a Poisson distribution around these values, so a team expecting 5.5 tries sometimes scores 3 and sometimes 8, as in real games.

**3. Kicking.** Each try is converted 75% of the time. Penalties depend on how close the game is expected to be before kick-off (|d|):

```
conversions ~ Binomial(tries, 0.75)
penalties   ~ Poisson(e^(c0 + c1·|d|)), with c1 < 0
```

Penalties per game are not recorded, so c0 and c1 are estimated by maximum likelihood from kicking points (points − 5·tries).

**Points = 5·tries + 2·conversions + 3·penalties.**

Each game is simulated 10,000 times, including the uncertainty in the ratings. For the season, the whole competition is simulated 10,000 times with the official format: regular phase, final-phase groups, semi-finals, final, Plate and relegation play-off, with the official bonus-point and tie-break rules.

## Evaluation

All results come from a **backtest**: games are processed in chronological order, and each one is predicted using only the games played before it (122 games from 2025/26 and 2026/27).

### Match outcomes

<p align="center">
  <img src="figures/brier.png" alt="Prediction error of the three models, on all games and on games expected to be close" width="500">
</p>

*Figure 2. Brier score of each model: the average of (predicted probability − result)², where lower is better and 0.25 is the same as always saying 50%. "Games expected to be close" are the 50 games where Elo gave the home team between 30% and 70% before kick-off.*

The model cuts Elo's error by 20% on all games (Brier 0.102 vs 0.128) and on games expected to be close (0.168 vs 0.210), and picks the winner in 86% of games. A paired bootstrap confirms the gain on all games (0.025, 95% interval 0.006–0.043). On close games the gain is larger (0.041) but still uncertain with only 50 games (−0.002 to 0.081).

### Tries

Across all games, tries vary 2.8 times more than their mean, which usually points to a Negative Binomial. Once the expected margin is known, the extra spread disappears (dispersion 0.92): it came from differences between teams, not from randomness within games. A Poisson is enough.

<p align="center">
  <img src="figures/tries.png" alt="Tries scored vs expected margin, with the expected tries of the model" width="600">
</p>

*Figure 3. Tries scored by the home (blue) and away (orange) team against the expected margin d before the game. The lines are the expected tries of the model, e^(a ± b·d).*

### Bonus points

Predicting the offensive bonus from the expected tries halves the error of the base rate (Brier 0.095 vs 0.199), and the predictions are well calibrated.

### Penalties

Teams kick far more penalties when the game is expected to be close: 2.4 per team at |d| = 0, 0.5 at |d| = 30. Making penalties depend on |d| clearly improves the fit (log-likelihood +32 over a constant rate).

<p align="center">
  <img src="figures/penalties.png" alt="Estimated penalties per team vs final margin" width="600">
</p>

*Figure 4. Estimated penalty points per team against the final margin, in both seasons (estimated as points − 5·tries − 2·0.75·tries). Games decided by 10 points or fewer have about twice as many penalties. The model uses the same idea with the margin expected before the game, |d|.*

## Data

- **2026/27:** the FPR's public Google Sheet (results, tries and bonus points), downloaded each week. The raw sheet is not stored in this repository.
- **2025/26:** scores from Flashscore, validated against the official standings. Tries from the English Wikipedia season page, for the regular phase and title group only (66 games). Bonus points computed from these tries match the Wikipedia tables exactly.
- Técnico–Santarém (relegation, round 1) was played but has no public result, so it is excluded. Direito–São Miguel (title, round 4) is 38–9 on Flashscore and 38–3 on Wikipedia; 38–9 is used.

## Assumptions and limitations

- **Format details not in the regulation:** final-phase groups are A = 1st, 4th, 5th, 8th and B = 2nd, 3rd, 6th, 7th; points do not carry over between phases; the final phase is played on neutral ground.
- **Rounds 0–7** were rebuilt assuming games were played in their scheduled round. From round 8 on, predictions are saved each week before the games.
- **Close games are slightly under-predicted:** 19.7% of simulated games end within 7 points, against 23.7% of real ones. A likely cause is that home and away scores are simulated independently, while real teams react to the score.
- **Blowouts may be exaggerated in size** (not in winner) by the exponential tries model.
- **Small sample:** 134 games over two seasons.

## Code

```
src/superxv/
  data/          download (fetch.py), cleaning (clean.py), common format (matches.py)
  massey.py      layer 1: team strength
  tries.py       layer 2: tries
  kicking.py     layer 3: conversions and penalties
  match.py       full match model
  season.py      Monte Carlo simulation of the season
  predict.py     predictions for the next round
  history.py     predictions round by round
  backtest.py    evaluation helpers and Elo baseline
  update.py      weekly update
notebooks/       01 data exploration → 02 baselines → 03 layer 1 → 04 layer 2 → 05 layer 3 → 06 season
predictions/     history.csv (season, week by week) and games/ (one file per round)
figures/         figures used in this README
data/manual/     2025/26 results and tries
```

The notebooks show how each layer was built and tested; the final code is in `src/superxv`.

## Usage

```bash
uv sync
uv run python -m superxv.update
```

Downloads the latest results, checks last week's predictions against what happened, and saves new predictions for the season and the next round.

## License

MIT.
