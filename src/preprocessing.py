"""Load and clean Cricsheet IPL JSON match files."""

from pathlib import Path
import json

import pandas as pd


def _safe_score(runs):
    if not isinstance(runs, dict):
        return 0
    return int(runs.get("total", 0) or 0)


def _match_winner(info):
    outcome = info.get("outcome", {})
    if outcome.get("winner"):
        return outcome["winner"]
    # For tied matches Cricsheet records the Super Over/bowl-out winner as eliminator.
    if outcome.get("result") == "tie" and outcome.get("eliminator"):
        return outcome["eliminator"]
    return None


def load_match_deliveries(dataset_dir):
    """Return cleaned second-innings deliveries and match metadata."""
    dataset_dir = Path(dataset_dir)
    rows = []
    no_result_matches = 0
    tie_matches = 0

    for file_path in sorted(dataset_dir.glob("*.json")):
        try:
            with file_path.open("r", encoding="utf-8") as file:
                match = json.load(file)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Skipping unreadable match {file_path.name}: {exc}")
            continue

        info = match.get("info", {})
        winner = _match_winner(info)
        if not winner:
            no_result_matches += 1
            continue

        outcome = info.get("outcome", {})
        if outcome.get("result") == "tie":
            tie_matches += 1

        innings = match.get("innings", [])
        if len(innings) < 2:
            continue

        first_innings = innings[0]
        second_innings = innings[1]
        if first_innings.get("super_over") or second_innings.get("super_over"):
            continue

        teams = info.get("teams", [])
        batting_team = second_innings.get("team")
        bowling_team = next((team for team in teams if team != batting_team), None)
        if not bowling_team:
            bowling_team = first_innings.get("team")

        target = second_innings.get("target", {})
        target_runs = target.get("runs") if isinstance(target, dict) else None
        if target_runs is None:
            target_runs = sum(
                _safe_score(delivery.get("runs"))
                for over in first_innings.get("overs", [])
                for delivery in over.get("deliveries", [])
            ) + 1

        target_overs = target.get("overs") if isinstance(target, dict) else None
        if target_overs is None:
            target_overs = info.get("overs", 20)

        dates = info.get("dates", [])
        match_date = dates[0] if dates else None
        toss = info.get("toss", {})

        for over in second_innings.get("overs", []):
            over_number = int(over.get("over", 0)) + 1
            for ball_number, delivery in enumerate(over.get("deliveries", []), start=1):
                runs = delivery.get("runs", {}) or {}
                extras = runs.get("extras", 0) or 0
                batter_runs = runs.get("batter", 0) or 0
                total_runs = runs.get("total", 0) or 0
                extras_detail = delivery.get("extras", {}) or {}

                wickets = delivery.get("wickets", []) or []
                counted_wicket = any(
                    str(wicket.get("kind", "")).lower()
                    not in {"retired hurt", "retired not out"}
                    for wicket in wickets
                )
                dismissal_kind = None
                dismissed_player = None
                if wickets:
                    dismissal_kind = wickets[0].get("kind")
                    dismissed_player = wickets[0].get("player_out")

                rows.append({
                    "match_id": file_path.stem,
                    "match_date": match_date,
                    "venue": info.get("venue"),
                    "city": info.get("city"),
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "innings_number": 2,
                    "over_number": over_number,
                    "ball_number": ball_number,
                    "batter": delivery.get("batter"),
                    "bowler": delivery.get("bowler"),
                    "batter_runs": int(batter_runs),
                    "extra_runs": int(extras),
                    "total_runs": int(total_runs),
                    "wicket": int(counted_wicket),
                    "dismissal_kind": dismissal_kind,
                    "dismissed_player": dismissed_player,
                    "extras_detail": ",".join(sorted(extras_detail.keys())),
                    "is_wide": int("wides" in extras_detail),
                    "is_no_ball": int("noballs" in extras_detail),
                    "target_score": int(target_runs),
                    "target_overs": int(target_overs),
                    "match_winner": winner,
                    "toss_winner": toss.get("winner"),
                    "toss_decision": toss.get("decision"),
                })

    deliveries = pd.DataFrame(rows)
    for column in ("venue", "city", "batting_team", "bowling_team", "batter",
                   "bowler", "dismissal_kind", "dismissed_player", "extras_detail",
                   "toss_winner", "toss_decision"):
        if column in deliveries:
            deliveries[column] = deliveries[column].fillna("Unknown")
    if "match_date" in deliveries:
        deliveries["match_date"] = pd.to_datetime(deliveries["match_date"], errors="coerce")

    print(f"Loaded {deliveries['match_id'].nunique() if not deliveries.empty else 0} matches")
    print(f"Excluded {no_result_matches} matches with no valid winner")
    print(f"Incorporated eliminator/Super Over winners for {tie_matches} tied matches")
    print("Cleaned delivery shape:", deliveries.shape)
    return deliveries


# Canonical names for renamed IPL franchises (defunct franchises such as
# Deccan Chargers, Pune Warriors, Gujarat Lions, Kochi Tuskers Kerala, and
# Rising Pune Supergiant remain distinct because they are separate entities).
TEAM_NAME_MAPPING = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Canonical names for stadiums that changed names or formatting across seasons.
VENUE_NAME_MAPPING = {
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": (
        "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh"
    ),
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
}

REQUIRED_CSV_COLUMNS = [
    "match_id",
    "match_date",
    "venue",
    "batting_team",
    "bowling_team",
    "over_number",
    "ball_number",
    "total_runs",
    "wicket",
    "is_wide",
    "is_no_ball",
    "target_score",
    "target_overs",
    "match_winner",
]

NUMERIC_DELIVERY_COLUMNS = [
    "over_number",
    "ball_number",
    "batter_runs",
    "extra_runs",
    "total_runs",
    "wicket",
    "is_wide",
    "is_no_ball",
    "target_score",
    "target_overs",
]


def load_processed_dataset(csv_path):
    """Load the existing processed IPL CSV dataset without modifying it."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Processed dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in REQUIRED_CSV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    print(f"Loaded processed CSV: {csv_path} | shape={df.shape}")
    return df


def standardize_names(frame):
    """Standardize renamed IPL franchises and duplicate stadium names."""
    df = frame.copy()
    for col in ("batting_team", "bowling_team", "match_winner", "toss_winner"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().replace(TEAM_NAME_MAPPING)
    if "venue" in df.columns:
        df["venue"] = df["venue"].astype(str).str.strip().replace(VENUE_NAME_MAPPING)
    return df


def clean_deliveries_data(deliveries):
    """Validate types, remove invalid/duplicate records, and standardize names.

    Returns a cleaned copy along with a summary dictionary of audit actions.
    """
    df = deliveries.copy()
    initial_rows = len(df)
    initial_matches = int(df["match_id"].nunique()) if "match_id" in df.columns else 0

    # Parse dates and enforce clean string/numeric types.
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["match_id"] = df["match_id"].astype(str).str.strip()

    for col in NUMERIC_DELIVERY_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "extras_detail" in df.columns:
        df["extras_detail"] = df["extras_detail"].fillna("")
    for col in (
        "city",
        "batter",
        "bowler",
        "dismissal_kind",
        "dismissed_player",
        "toss_winner",
        "toss_decision",
    ):
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # Drop exact duplicates and duplicate delivery keys within a match.
    exact_dups = int(df.duplicated().sum())
    if exact_dups:
        df = df.drop_duplicates()

    key_dups = int(df.duplicated(subset=["match_id", "over_number", "ball_number"]).sum())
    if key_dups:
        df = df.drop_duplicates(subset=["match_id", "over_number", "ball_number"], keep="first")

    # Require essential identifiers, labels, and valid match dates.
    df = df.dropna(
        subset=[
            "match_id",
            "match_date",
            "venue",
            "batting_team",
            "bowling_team",
            "match_winner",
            "over_number",
            "ball_number",
            "total_runs",
            "wicket",
            "is_wide",
            "is_no_ball",
            "target_score",
            "target_overs",
        ]
    ).copy()

    # Standardize renamed team and venue names.
    df = standardize_names(df)

    # Remove records with missing/unknown teams, venues, or winners.
    invalid_label_mask = (
        df["match_winner"].isin(["", "Unknown", "nan", "None"])
        | df["batting_team"].isin(["", "Unknown", "nan", "None"])
        | df["bowling_team"].isin(["", "Unknown", "nan", "None"])
        | df["venue"].isin(["", "Unknown", "nan", "None"])
        | (df["batting_team"] == df["bowling_team"])
    )
    invalid_labels_dropped = int(invalid_label_mask.sum())
    df = df[~invalid_label_mask].copy()

    # Keep only valid second-innings delivery values.
    if "innings_number" in df.columns:
        df = df[pd.to_numeric(df["innings_number"], errors="coerce") == 2].copy()

    valid_numeric_mask = (
        (df["over_number"] >= 1)
        & (df["ball_number"] >= 1)
        & (df["total_runs"] >= 0)
        & (df["wicket"].isin([0, 1]))
        & (df["is_wide"].isin([0, 1]))
        & (df["is_no_ball"].isin([0, 1]))
        & (df["target_score"] > 0)
        & (df["target_overs"] > 0)
    )
    invalid_numeric_dropped = int((~valid_numeric_mask).sum())
    df = df[valid_numeric_mask].copy()

    # Convert integer delivery flags and counts cleanly.
    for col in (
        "over_number",
        "ball_number",
        "total_runs",
        "wicket",
        "is_wide",
        "is_no_ball",
        "target_score",
        "target_overs",
    ):
        df[col] = df[col].astype(int)

    # Identify matches with retroactive DLS par targets where cumulative runs
    # exceed target + 6 or legal balls exceed target_overs * 6.
    df = df.sort_values(["match_id", "over_number", "ball_number"], kind="stable").reset_index(drop=True)
    tmp_legal = ((df["is_wide"] == 0) & (df["is_no_ball"] == 0)).astype(int)
    tmp_score = df.groupby("match_id", sort=False)["total_runs"].cumsum()
    tmp_balls = tmp_legal.groupby(df["match_id"], sort=False).cumsum()
    bad_dls_mask = (tmp_score > df["target_score"] + 6) | (tmp_balls > df["target_overs"] * 6)
    bad_match_ids = sorted(df.loc[bad_dls_mask, "match_id"].unique().tolist())
    dls_rows_dropped = int(df["match_id"].isin(bad_match_ids).sum())
    if bad_match_ids:
        df = df[~df["match_id"].isin(bad_match_ids)].copy()

    report = {
        "initial_rows": initial_rows,
        "initial_matches": initial_matches,
        "exact_duplicates_dropped": exact_dups,
        "key_duplicates_dropped": key_dups,
        "invalid_labels_dropped": invalid_labels_dropped,
        "invalid_numeric_dropped": invalid_numeric_dropped,
        "retroactive_dls_matches_dropped": bad_match_ids,
        "retroactive_dls_rows_dropped": dls_rows_dropped,
        "cleaned_rows": len(df),
        "cleaned_matches": int(df["match_id"].nunique()),
        "unique_teams": int(len(set(df["batting_team"]) | set(df["bowling_team"]))),
        "unique_venues": int(df["venue"].nunique()),
    }
    print(
        f"Cleaned deliveries: {report['cleaned_rows']} rows across "
        f"{report['cleaned_matches']} matches "
        f"(dropped {initial_rows - report['cleaned_rows']} rows, "
        f"{initial_matches - report['cleaned_matches']} matches)"
    )
    return df.reset_index(drop=True), report

