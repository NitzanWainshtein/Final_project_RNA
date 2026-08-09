# Threat scoring

The final notebook uses a weapon-aware fusion rule.

## Behavioral component

Pose and emotion scores are combined using their configured weights:

```text
behavioral =
    (pose_score * pose_weight + emotion_score * emotion_weight)
    / (pose_weight + emotion_weight)
```

## Final score

```text
if weapon is present:
    score = min(0.50 + 0.50 * behavioral, 1.0)
else:
    score = min(behavioral, 0.49)
```

The `0.49` no-weapon cap is intentional: behavior alone cannot cross into the `HIGH` band.

## Levels

| Score | Level |
|---:|---|
| `>= 0.75` | CRITICAL |
| `>= 0.50` | HIGH |
| `>= 0.25` | MEDIUM |
| `< 0.25` | LOW |

Pose and emotion values are smoothed over time with exponential moving averages and decay when fresh evidence is unavailable. In the final rendering pass, SAM2 mask presence is used as the weapon signal and the weapon mask is assigned to the nearest tracked person.

> This is an academic prototype and the score is an engineered project metric, not a validated real-world risk assessment or a production security decision.
