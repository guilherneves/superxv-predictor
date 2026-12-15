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

![How the title and relegation probabilities evolved](figures/evolution.png)

## How it works

The model has three layers. Each one is fitted only on games played before the prediction.

**1. Team strength (Massey-tanh).** Every game gives one equation:

```
50·tanh(margin/50) = home advantage + rating_home − rating_away
```

The ratings that best fit all games at once are found by least squares. The tanh saturates the margin, so blowouts count less: a 10-point win counts as 10, a 50-point win as 38 and a 100-point win as 48. Last season's games count with half weight.

**2. Tries (Poisson).** The expected margin d = home advantage + rating_home − rating_away gives the expected tries of each team:

```
tries_home ~ Poisson(e^(a + b·d))
tries_away ~ Poisson(e^(a − b·d))
```

**3. Kicking.** Each try is converted 75% of the time, and penalties are more frequent when the game is expected to be close:

```
conversions ~ Binomial(tries, 0.75)
penalties   ~ Poisson(e^(c0 + c1·|d|))
```

**Points = 5·tries + 2·conversions + 3·penalties.**

Each game is simulated 10,000 times, including the uncertainty in the ratings. For the season, the whole competition is simulated 10,000 times with the official format: regular phase, final-phase groups, semi-finals, final, Plate and relegation play-off, with the official bonus-point and tie-break rules.

## Results

All results come from a **backtest**: games are processed in chronological order, and each one is predicted using only the games played before it (122 games from 2025/26 and 2026/27).

### 1. Who wins: better than Elo

| Model | Brier (all games) | Brier (expected close) | Winner picked |
|---|:-:|:-:|:-:|
| Home team always wins | 0.253 | 0.258 | 46% |
| Elo with margin of victory | 0.128 | 0.210 | 84% |
| **Massey-tanh (this model)** | **0.102** | **0.168** | **86%** |

*Brier score: average of (predicted probability − result)²; lower is better, 0.25 = always saying 50%. Expected close: the 50 games where Elo gave the home team 30–70% before kick-off.*

The model cuts Elo's error by 20%. A paired bootstrap confirms the gain on all games (0.025, 95% interval 0.006–0.043). On games expected to be close the gain is larger (0.041) but still uncertain with 50 games (−0.002 to 0.081).

### 2. Tries: Poisson once team strength is known

Across all games, tries vary 2.8 times more than their mean, which usually points to a Negative Binomial. Once the expected margin is known, the extra spread disappears (dispersion 0.92): it came from differences between teams, not from randomness within games. A Poisson is enough.

### 3. Bonus points

Predicting the offensive bonus from the expected tries halves the error of the base rate (Brier 0.095 vs 0.199), and the predictions are well calibrated.

### 4. Penalties

Teams kick far more penalties when the game is expected to be close: 2.4 per team at |d| = 0, 0.5 at |d| = 30. Making penalties depend on |d| clearly improves the fit (log-likelihood +32 over a constant rate).

### 5. Do simulated games look real?

| | Real | Simulated |
|---|:-:|:-:|
| Points per game | 55.3 | 55.4 |
| Offensive bonuses per game | 0.57 | 0.57 |
| Draws | 1.1% | 1.5% |
| Margin ≤ 7 | 23.7% | 19.7% |

Simulated games match real ones, except that close games are slightly under-predicted (see limitations).
