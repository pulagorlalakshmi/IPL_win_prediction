"""Create live-match features from delivery-level IPL data."""

import numpy as np
import pandas as pd


def create_live_features(deliveries):
    """Create cumulative second-innings features without using future information."""
    if deliveries.empty:
        return deliveries.copy()

    frame = deliveries.copy()
    frame = frame.sort_values(
        ["match_id", "over_number", "ball_number"],
        kind="stable",
    ).reset_index(drop=True)

    frame["is_legal_ball"] = (
        (frame["is_wide"] == 0) & (frame["is_no_ball"] == 0)
    ).astype(int)

    frame["current_score"] = frame.groupby("match_id", sort=False)["total_runs"].cumsum()
    frame["wickets_lost"] = frame.groupby("match_id", sort=False)["wicket"].cumsum()
    frame["legal_balls_bowled"] = frame.groupby("match_id", sort=False)["is_legal_ball"].cumsum()
    frame["runs_remaining"] = frame["target_score"] - frame["current_score"]
    frame["runs_remaining"] = frame["runs_remaining"].clip(lower=0)
    frame["balls_remaining"] = (
        frame["target_overs"] * 6 - frame["legal_balls_bowled"]
    ).clip(lower=0)

    frame["current_run_rate"] = np.where(
        frame["legal_balls_bowled"] > 0,
        frame["current_score"] * 6 / frame["legal_balls_bowled"],
        0.0,
    )
    frame["required_run_rate"] = np.where(
        frame["balls_remaining"] > 0,
        frame["runs_remaining"] * 6 / frame["balls_remaining"],
        np.where(frame["runs_remaining"] > 0, np.inf, 0.0),
    )
    frame["target"] = (
        frame["batting_team"] == frame["match_winner"]
    ).astype(int)

    # Remove completed-match rows/overs and unusable states.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=[
        "batting_team", "bowling_team", "venue", "target_score",
        "current_score", "wickets_lost", "runs_remaining", "balls_remaining",
    ])
    print("Feature-engineered shape:", frame.shape)
    return frame
