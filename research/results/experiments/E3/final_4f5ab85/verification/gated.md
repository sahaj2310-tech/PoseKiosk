# E3 verification: Sword-like gated sign cascade vs the minimum over the sign

Reproduction of the stored E3-A scores (max |diff| over 28800 observations): P 5e-07, P+cue6 5e-07, A:cue6 5e-07, A:cue10 5e-07

## E3-A false penalty % by target tilt (deg)

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product: minimum over the sign | 1.3 | 1.0 | 1.2 | 1.4 | 1.3 | 0.9 |
| product + soft cue 6 cm (shipped) | 1.3 | 1.0 | 1.3 | 1.4 | 1.3 | 0.9 |
| hard sign from cue 6 cm, every segment (E3 'a') | 2.7 | 5.7 | 4.4 | 2.8 | 1.3 | 0.9 |
| hard sign from cue 10 cm, every segment | 3.2 | 9.9 | 7.7 | 9.0 | 5.4 | 2.4 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.25, else exercise sign | 1.3 | 1.1 | 1.4 | 1.4 | 1.3 | 0.9 |
| Sword-like cascade: cue 10 cm when |sin tilt|>0.25, else exercise sign | 1.3 | 1.2 | 2.8 | 4.0 | 1.8 | 1.2 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.50, else exercise sign | 1.3 | 1.0 | 1.2 | 1.4 | 1.3 | 0.9 |
| Sword-like cascade: cue 10 cm when |sin tilt|>0.50, else exercise sign | 1.3 | 1.0 | 1.2 | 1.9 | 1.3 | 0.9 |

## E3-A twin accepted % by target tilt (deg)

| variant | 0-10 | 10-20 | 20-30 | 30-45 | 45-60 | 60-90 |
|---|---|---|---|---|---|---|
| product: minimum over the sign | 97.6 | 97.1 | 96.6 | 93.0 | 95.5 | 98.9 |
| product + soft cue 6 cm (shipped) | 97.6 | 91.2 | 72.2 | 16.0 | 5.6 | 1.6 |
| hard sign from cue 6 cm, every segment (E3 'a') | 90.7 | 64.0 | 59.3 | 6.0 | 0.8 | 0.1 |
| hard sign from cue 10 cm, every segment | 91.3 | 67.6 | 63.2 | 10.9 | 5.1 | 3.3 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.25, else exercise sign | 97.6 | 86.5 | 68.3 | 15.3 | 5.8 | 1.6 |
| Sword-like cascade: cue 10 cm when |sin tilt|>0.25, else exercise sign | 97.6 | 87.7 | 71.8 | 21.4 | 12.6 | 9.7 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.50, else exercise sign | 97.6 | 97.1 | 96.6 | 33.5 | 20.4 | 9.9 |
| Sword-like cascade: cue 10 cm when |sin tilt|>0.50, else exercise sign | 97.6 | 97.1 | 96.6 | 38.7 | 27.1 | 20.9 |

## E3-A paired differences against the product, points [95% CI]

- P+cue6 minus P | false_penalty: +0.0 [+0.0, +0.1]
- P+cue6 minus P | twin_accepted: -54.6 [-55.2, -53.8]
- P+cue6 minus P | false_penalty_all_tilts: +0.0 [+0.0, +0.0]
- P+cue6 minus P | twin_accepted_tilt>=30: -86.4 [-87.3, -85.4]
- A:cue6 minus P | false_penalty: +1.9 [+1.6, +2.2]
- A:cue6 minus P | twin_accepted: -64.2 [-64.8, -63.6]
- A:cue6 minus P | false_penalty_all_tilts: +2.2 [+1.9, +2.4]
- A:cue6 minus P | twin_accepted_tilt>=30: -92.5 [-93.2, -91.7]
- A:cue10 minus P | false_penalty: +5.7 [+5.2, +6.2]
- A:cue10 minus P | twin_accepted: -60.1 [-60.8, -59.4]
- A:cue10 minus P | false_penalty_all_tilts: +4.8 [+4.5, +5.1]
- A:cue10 minus P | twin_accepted_tilt>=30: -88.2 [-89.2, -87.2]
- G:cue6_g25 minus P | false_penalty: +0.1 [+0.0, +0.2]
- G:cue6_g25 minus P | twin_accepted: -56.7 [-57.4, -56.0]
- G:cue6_g25 minus P | false_penalty_all_tilts: +0.1 [+0.0, +0.1]
- G:cue6_g25 minus P | twin_accepted_tilt>=30: -86.6 [-87.6, -85.6]
- G:cue10_g25 minus P | false_penalty: +1.5 [+1.2, +1.8]
- G:cue10_g25 minus P | twin_accepted: -51.6 [-52.4, -50.8]
- G:cue10_g25 minus P | false_penalty_all_tilts: +0.8 [+0.6, +0.9]
- G:cue10_g25 minus P | twin_accepted_tilt>=30: -79.8 [-81.0, -78.5]
- G:cue6_g50 minus P | false_penalty: +0.0 [+0.0, +0.0]
- G:cue6_g50 minus P | twin_accepted: -35.2 [-35.7, -34.5]
- G:cue6_g50 minus P | false_penalty_all_tilts: +0.0 [+0.0, +0.0]
- G:cue6_g50 minus P | twin_accepted_tilt>=30: -72.2 [-73.4, -71.0]
- G:cue10_g50 minus P | false_penalty: +0.1 [+0.0, +0.2]
- G:cue10_g50 minus P | twin_accepted: -31.7 [-32.4, -31.0]
- G:cue10_g50 minus P | false_penalty_all_tilts: +0.1 [+0.0, +0.1]
- G:cue10_g50 minus P | twin_accepted_tilt>=30: -65.0 [-66.4, -63.5]

## E3-B (22 legs, product runner)

Reproduction of stored runner scores (max |diff|): P 5e-07, A:cue6 5e-07

| variant | FR@0.70 nominal cell % | FR@0.70 all cells % | matched threshold | FR matched, all % | FR matched, nominal % | AUC goal vs half | mean goal score |
|---|---|---|---|---|---|---|---|
| product: minimum over the sign | 3.0 | 14.0 | 0.544 | 8.7 | 0.0 | 0.937 | 0.822 |
| hard sign from cue 6 cm, every segment (E3 'a') | 19.7 | 30.6 | 0.523 | 15.7 | 5.3 | 0.917 | 0.734 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.25, else exercise sign | 7.6 | 16.6 | 0.541 | 9.9 | 1.5 | 0.934 | 0.806 |
| Sword-like cascade: cue 6 cm when |sin tilt|>0.50, else exercise sign | 4.5 | 14.4 | 0.544 | 8.8 | 0.0 | 0.937 | 0.820 |

- A:cue6 minus P | FR@0.70 all: +16.6 [+15.6, +17.7]
- A:cue6 minus P | FR@0.70 nominal: +16.7 [+10.6, +22.7]
- G:cue6_g25 minus P | FR@0.70 all: +2.7 [+2.2, +3.1]
- G:cue6_g25 minus P | FR@0.70 nominal: +4.5 [+1.5, +8.3]
- G:cue6_g50 minus P | FR@0.70 all: +0.4 [+0.2, +0.6]
- G:cue6_g50 minus P | FR@0.70 nominal: +1.5 [+0.0, +3.8]

run time 487 s