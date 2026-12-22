"""Generate a synthetic dataset of road accidents for the Traffic Police Dashboard."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_accidents_dataset(n_samples: int = 700, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic road accident dataset with realistic risk patterns."""
    # Create a random number generator with a fixed seed (42) so every run
    # produces the exact same 700 records (reproducibility).
    rng = np.random.default_rng(seed)

    # 1) Road Type: pick one of 4 road categories for each accident using realistic frequencies
    #    (Urban crashes are most common at 35%, Highways/Rural 20% each, Intersections 25%).
    road_types = np.array(["Urban", "Intersection", "Rural", "Highway"])
    road_probs = np.array([0.35, 0.25, 0.20, 0.20])
    road_type = rng.choice(road_types, size=n_samples, p=road_probs)

    # 2) Speed Limit: sample realistic speed limits based on the road type above.
    #    For example, Urban roads get 30–60 km/h while Highways get 80–120 km/h.
    speed_options = {
        "Urban": ([30, 40, 50, 60], [0.25, 0.35, 0.30, 0.10]),
        "Intersection": ([30, 40, 50, 60, 80], [0.15, 0.30, 0.35, 0.15, 0.05]),
        "Rural": ([50, 60, 80, 100], [0.15, 0.25, 0.40, 0.20]),
        "Highway": ([80, 100, 120], [0.20, 0.45, 0.35]),
    }
    # Allocate an empty integer array of length 700 to fill in row by row per road type
    speed_limit = np.empty(n_samples, dtype=int)
    for rt, (choices, probs) in speed_options.items():
        # mask is a True/False array marking which rows have road_type == rt
        mask = road_type == rt
        # Fill only those matching rows with random speed limits valid for that road type
        speed_limit[mask] = rng.choice(choices, size=int(mask.sum()), p=probs)

    # 3) Lighting Condition: most crashes happen in Daylight (58%), fewer at night
    light_condition = rng.choice(
        ["Daylight", "Dark - Lit", "Dark - Unlit"],
        size=n_samples,
        p=[0.58, 0.24, 0.18],
    )

    # 4) Weather: Clear weather is most frequent (55%), followed by Rain, Fog, and Snow
    weather = rng.choice(
        ["Clear", "Rain", "Fog", "Snow"],
        size=n_samples,
        p=[0.55, 0.25, 0.11, 0.09],
    )

    # 5) Vehicles Involved: 1 to 6 vehicles (2-vehicle collisions are most common at 42%)
    vehicles_involved = rng.choice(
        [1, 2, 3, 4, 5, 6],
        size=n_samples,
        p=[0.20, 0.42, 0.19, 0.10, 0.05, 0.04],
    )

    # --- Risk Scoring Model (used to assign "Serious" vs "Minor") ---
    # Positive weights increase the chance of a Serious accident; 0.0 is the baseline.
    light_weights = {
        "Daylight": 0.0,
        "Dark - Lit": 0.35,
        "Dark - Unlit": 1.35,  # Unlit darkness strongly raises crash severity
    }
    weather_weights = {
        "Clear": 0.0,
        "Rain": 0.45,
        "Fog": 1.25,   # Low visibility (Fog) strongly increases risk
        "Snow": 1.40,  # Slippery + low visibility (Snow) increases risk most
    }
    road_weights = {
        "Urban": 0.0,
        "Intersection": 0.25,
        "Rural": 0.30,
        "Highway": 0.35,
    }

    # Combine all risk factors into a "log-odds" score for each accident:
    # - Base intercept (-3.15) keeps overall Serious cases around ~30–35% (realistic imbalance)
    # - Higher speed_limit above 50 km/h adds positive risk; lower speed subtracts risk
    # - np.vectorize(dict.get)(array) converts each text label into its numeric risk weight
    # - Each extra vehicle above 1 adds +0.48 to the risk score
    # - rng.normal(0.0, 0.45) adds slight random noise so data isn't 100% deterministic
    log_odds = (
        -3.15
        + 0.032 * (speed_limit - 50)
        + np.vectorize(light_weights.get)(light_condition)
        + np.vectorize(weather_weights.get)(weather)
        + np.vectorize(road_weights.get)(road_type)
        + 0.48 * (vehicles_involved - 1)
        + rng.normal(0.0, 0.45, size=n_samples)
    )

    # Sigmoid function: squashes any log-odds number into a valid probability between 0 and 1
    prob_serious = 1.0 / (1.0 + np.exp(-log_odds))

    # Draw a random number in [0, 1) for each row; if it's less than prob_serious, mark Serious
    is_serious = rng.random(size=n_samples) < prob_serious
    severity = np.where(is_serious, "Serious", "Minor")

    # Assemble all 5 features + the target column ("severity") into a Pandas DataFrame
    return pd.DataFrame(
        {
            "speed_limit": speed_limit,
            "road_type": road_type,
            "light_condition": light_condition,
            "weather": weather,
            "vehicles_involved": vehicles_involved,
            "severity": severity,
        }
    )


def main() -> None:
    # Save the CSV in the exact same folder as this script
    output_path = Path(__file__).resolve().parent / "accidents_dataset.csv"

    # Generate 700 rows and export to CSV (index=False avoids adding an extra unnamed index column)
    df = generate_accidents_dataset(n_samples=700, seed=42)
    df.to_csv(output_path, index=False)

    # Print a quick preview and Minor vs Serious distribution to verify the file
    print(f"Saved {len(df)} records to {output_path.name}\n")
    print("First 5 rows:")
    print(df.head(5).to_string(index=False))

    print("\nSeverity class distribution:")
    counts = df["severity"].value_counts()
    percentages = df["severity"].value_counts(normalize=True) * 100
    summary = pd.DataFrame({"count": counts, "percentage": percentages.round(2)})
    print(summary.to_string())


# Standard Python guard: only run main() when this file is executed directly
if __name__ == "__main__":
    main()
