# Biomimetic Reinforcement Learning for Li-ion Battery Thermal Management

Code accompanying the paper:

> Yağcı, M., Aydın, A., & Bilir, A. (2026). **Biomimetic reinforcement learning based on animal behaviors: An intelligent decision architecture for lithium-ion battery thermal management in electric vehicles.** *Intelligent Data Analysis* (SAGE), OnlineFirst, November 27, 2026.
> DOI: [10.1177/1088467X261510475](https://doi.org/10.1177/1088467X261510475)

**Status: published.** The paper is available at https://journals.sagepub.com/doi/10.1177/1088467X261510475 (restricted access on the publisher site).

## Overview

A PPO (Proximal Policy Optimization) agent manages the thermal state of a simulated lithium-ion battery pack by choosing among four discrete actions. The decision architecture is conceptually inspired by two biological principles:

- **Arctic ground squirrel (*Urocitellus parryii*)**: hibernation keeps energy use minimal, with short rewarming episodes triggered when freezing becomes a risk. In the environment this appears as a low parking target temperature (15 °C) and a bonus for preventive heating when the battery drops below 0 °C.
- **Bee colony**: local observations are fused into one collective decision. In the environment this appears as a single policy acting on a 10-dimensional fused observation vector.

Both are used as conceptual guidance for the reward design and observation structure. The Artificial Bee Colony (ABC) optimisation algorithm is **not** implemented.

The PPO agent is compared with a classical thermostat in four scenarios (a SAC baseline is reported in the paper, see [Limitations](#limitations)).

## What the code does

`battery_env_v51_test.py` contains:

1. **Dataset loader**: reads discharge current profiles from the NASA Randomized Battery Usage dataset.
2. **`BatteryEnvV51`**: a custom Gymnasium environment.
3. **Test script**: loads a trained PPO model, runs 5000 steps in each of four scenarios against a rule-based thermostat, and saves SOH and cumulative energy plots.

### Environment

| Item | Value |
|---|---|
| Action space | `Discrete(4)`: 0 passive, 1 eco-cooling, 2 max-cooling, 3 heating |
| Cooling / heating power | 3.0 (eco), 7.0 (max), 6.0 (heating) normalised units |
| Energy cost per action | 0.5 (eco), 1.5 (max), 1.0 (heating) |
| Thermal state | 16 virtual cells, observations use mean / max / std |
| Heat generation | Joule heating, `I² · R_int`, with SOH- and temperature-dependent resistance |
| Ambient exchange | natural convection coefficient 0.03 |
| Aging | base degradation 2e-6 per step, scaled by high-temperature (exponential), freezing and lithium-plating stress terms |
| Target temperature | 25 °C driving, 15 °C parking |
| Training episodes | 300 steps, randomised start temperature (−15 to 35 °C), ambient (−20 to 40 °C) and scenario (parking / driving) |
| Test episodes | 5000 steps, sinusoidal day/night ambient profile, fixed seed 100 |

**Observation (10 dimensions):** normalised mean temperature, max cell temperature, cell temperature std, normalised current load, SOC, normalised ambient temperature, normalised SOH, temperature change rate, mean thermal effort over the last 20 steps, deviation from target temperature.

**Reward (4 terms):**

1. +2 if the mean temperature is within ±1 °C of the target, otherwise −0.5 × |deviation|
2. −5 for any active intervention while the temperature is in the 22–28 °C comfort band
3. +10 for heating when the temperature is below 0 °C
4. −0.5 × energy cost of the chosen action

### Test scenarios

| # | Scenario | Ambient range |
|---|---|---|
| 1 | Parking, cold night | −20 / −10 °C |
| 2 | Parking, hot noon | 22 / 32 °C |
| 3 | Driving, winter | −10 / 0 °C |
| 4 | Driving, summer | 20 / 30 °C |

The thermostat stays passive while parked. While driving it heats below 10 °C, eco-cools above 26 °C and max-cools above 28 °C.

## Reported results

From the paper abstract: in the cold parking scenario the final SOH was **98.9884 %** for PPO and **95.9998 %** for the passive thermostat, at thermal effort scores of **4731** and **0**.

Further numbers reported in the manuscript for the other scenarios (SOH at the end of 5000 steps, normalised thermal effort units):

| Scenario | PPO SOH (%) | Thermostat SOH (%) | PPO energy | Thermostat energy |
|---|---|---|---|---|
| Park −20 / −10 °C | 98.9884 | 95.9998 | 4731 | 0 |
| Park 22 / 32 °C | 99.0000 | 98.7267 | 2505 | 0 |
| Drive −10 / 0 °C | 98.9683 | 98.9077 | 4378 | 2502 |
| Drive 20 / 30 °C | 98.9738 | 98.9660 | 306 | 201.5 |

Energy values are normalised thermal-effort units, not Wh. See the paper for the full discussion.

## Setup

```bash
git clone https://github.com/alperenblr/biomimetic-ppo-battery-thermal-management.git
cd biomimetic-ppo-battery-thermal-management
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the **NASA Randomized Battery Usage** dataset (`.mat` files) from the [NASA Ames Prognostics Data Repository](https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk).
2. In `load_dataset()`, change the hard-coded `path` to the folder containing the `.mat` files.
3. Place a trained model named `FINAL_PPO_500K.zip` in the repository root (not included; a PPO model trained on `BatteryEnvV51` with Stable-Baselines3 is required).
4. Run:

```bash
python battery_env_v51_test.py
```

The script saves `Test_Sonuclari_Grafik.png` (SOH and cumulative energy for the four scenarios).

## Limitations

The paper's data availability statement also notes that the code does not identify the specific dataset files behind the reported results and that it includes a synthetic-current fallback.

- `load_dataset()` uses the **first 10** `.mat` files found in the folder, keeps discharge steps longer than 100 samples with mean current above 5 A, and **falls back to a synthetic current profile** if no file can be read. A silent fallback changes the results, so check that real data was loaded.
- The test uses a single random seed (100).
- The environment is a simplified thermal and stress-based degradation model. It has not been validated against hardware.
- This repository contains the test and evaluation script only. The training script, the trained model (`FINAL_PPO_500K.zip`) and the SAC baseline are not included, so the reported numbers cannot be reproduced from this repository alone.
- Energy values are in normalised units.

## Citation

```bibtex
@article{yagci2026biomimetic,
  title   = {Biomimetic reinforcement learning based on animal behaviors: An intelligent decision architecture for lithium-ion battery thermal management in electric vehicles},
  author  = {Ya{\u{g}}c{\i}, Mustafa and Ayd{\i}n, Alperen and Bilir, Alperen},
  journal = {Intelligent Data Analysis},
  publisher = {SAGE Publications},
  year    = {2026},
  doi     = {10.1177/1088467X261510475},
  note    = {OnlineFirst}
}
```

## License

The code is released under the [MIT License](LICENSE). The article itself is not covered by this license.

## Özet (TR)

Bu depo, lityum-iyon bataryaların termal yönetimi için Arktik yer sincabının enerji koruma stratejisinden ve arı kolonisinin kolektif karar prensibinden kavramsal olarak esinlenen PPO tabanlı bir karar mimarisinin simülasyon ortamını ve test kodunu içerir. Ajan; pasif bekleme, eko-soğutma, maksimum soğutma ve ısıtma arasında karar verir ve dört senaryoda klasik termostatla karşılaştırılır. Makale *Intelligent Data Analysis* dergisinde yayımlanmıştır (DOI: 10.1177/1088467X261510475).
