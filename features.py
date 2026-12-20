"""Feature engineering shared by the training notebook and the Streamlit app.

The saved scikit-learn pipeline calls ``add_engineered_features`` through a
``FunctionTransformer``, so this file must sit next to ``app.py`` for the model
to load.
"""

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "Type",
    "Air_temperature",
    "Process_temperature",
    "Rotational_speed",
    "Torque",
    "Tool_wear",
]

ENGINEERED_FEATURES = ["Temp_diff", "Power", "Wear_x_Torque"]


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with three physically motivated features.

    - Temp_diff: process temperature minus air temperature (K). Poor heat
      dissipation shows up as a small difference.
    - Power: mechanical power in watts, torque (Nm) x angular speed (rad/s).
    - Wear_x_Torque: tool wear (min) x torque (Nm), a proxy for overstrain.
    """
    X = X.copy()
    X["Temp_diff"] = X["Process_temperature"] - X["Air_temperature"]
    X["Power"] = X["Torque"] * X["Rotational_speed"] * 2 * np.pi / 60
    X["Wear_x_Torque"] = X["Tool_wear"] * X["Torque"]
    return X
