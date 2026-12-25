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
