"""Create live-match features from delivery-level IPL data."""

import numpy as np
import pandas as pd


def create_live_features(deliveries, live_only=True):
    """Create cumulative second-innings features without using future information.

    Parameters
    ----------
    deliveries : pd.DataFrame
        Cleaned second-innings delivery-level data.
    live_only : bool, default=True
        When True, remove completed-match states (runs_remaining <= 0,
        balls_remaining <= 0, or wickets_lost >= 10) so the model trains
        strictly on in-progress second-innings deliveries without NaN/inf
        required run rates.
    """
    if deliveries.empty:
        return deliveries.copy()

    frame = deliveries.copy()
    frame = frame.sort_values(
        ["match_id", "over_number", "ball_number"],
        kind="stable",
    ).reset_index(drop=True)

    # Wides and no-balls add runs to the score but do not count as legal deliveries.
    frame["is_legal_ball"] = (
        (frame["is_wide"] == 0) & (frame["is_no_ball"] == 0)
    ).astype(int)

    # Recompute cumulative state strictly up to the current delivery (no future leakage).
    frame["current_score"] = frame.groupby("match_id", sort=False)["total_runs"].cumsum()
    frame["wickets_lost"] = frame.groupby("match_id", sort=False)["wicket"].cumsum()
    frame["legal_balls_bowled"] = frame.groupby("match_id", sort=False)["is_legal_ball"].cumsum()

    # Keep wicket count bounded to legal cricket limits [0, 10].
    frame = frame[(frame["wickets_lost"] >= 0) & (frame["wickets_lost"] <= 10)].copy()

    # Decimal overs completed (e.g. 63 legal balls = 10.5 overs) so rates stay linear.
    frame["overs_completed"] = frame["legal_balls_bowled"] / 6.0

    frame["runs_remaining"] = (frame["target_score"] - frame["current_score"]).clip(lower=0)
    frame["balls_remaining"] = (
        frame["target_overs"] * 6 - frame["legal_balls_bowled"]
    ).clip(lower=0)

    frame["current_run_rate"] = np.where(
        frame["legal_balls_bowled"] > 0,
        frame["current_score"] * 6.0 / frame["legal_balls_bowled"],
        0.0,
    )
    frame["required_run_rate"] = np.where(
        frame["balls_remaining"] > 0,
        frame["runs_remaining"] * 6.0 / frame["balls_remaining"],
        np.where(frame["runs_remaining"] > 0, np.inf, 0.0),
    )

    # Target variable: 1 if the chasing (batting) team won the match, else 0.
    frame["target"] = (
        frame["batting_team"] == frame["match_winner"]
    ).astype(int)

    if live_only:
        before = len(frame)
        frame = frame[
            (frame["runs_remaining"] > 0)
            & (frame["balls_remaining"] > 0)
            & (frame["wickets_lost"] < 10)
        ].copy()
        print(f"Filtered out {before - len(frame)} completed-state rows (live_only=True)")

    # Drop any residual inf/-inf or missing required feature/target rows.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.dropna(subset=[
        "batting_team",
        "bowling_team",
        "venue",
        "target_score",
        "current_score",
        "wickets_lost",
        "runs_remaining",
        "balls_remaining",
        "current_run_rate",
        "required_run_rate",
        "overs_completed",
        "target",
    ]).reset_index(drop=True)

    print("Feature-engineered shape:", frame.shape)
    return frame

