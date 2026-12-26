"""Streamlit web application for IPL Live Second-Innings Win Prediction."""

from pathlib import Path
import html
import sys

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import TEAM_NAME_MAPPING, VENUE_NAME_MAPPING, standardize_names


MODEL_PATH = PROJECT_ROOT / "models" / "ipl_win_prediction_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "ipl_win_prediction_metadata.joblib"

TEAM_COLORS = {
    "Chennai Super Kings": ("#F9CD05", "#1F2937"),
    "Mumbai Indians": ("#004BA0", "#FFFFFF"),
    "Royal Challengers Bengaluru": ("#D11D26", "#FFFFFF"),
    "Kolkata Knight Riders": ("#5A2D82", "#FFFFFF"),
    "Sunrisers Hyderabad": ("#F26522", "#FFFFFF"),
    "Rajasthan Royals": ("#EA1A85", "#FFFFFF"),
    "Delhi Capitals": ("#17479E", "#FFFFFF"),
    "Punjab Kings": ("#DD1F2D", "#FFFFFF"),
    "Gujarat Titans": ("#2C3E50", "#F5D076"),
    "Lucknow Super Giants": ("#00AEEF", "#0B1120"),
    "Deccan Chargers": ("#3B4A6B", "#FFFFFF"),
    "Pune Warriors": ("#1D4E89", "#FFFFFF"),
    "Gujarat Lions": ("#F05A28", "#FFFFFF"),
    "Kochi Tuskers Kerala": ("#6A1B9A", "#FFFFFF"),
    "Rising Pune Supergiant": ("#C2185B", "#FFFFFF"),
}

TEAM_SHORT = {
    "Chennai Super Kings": "CSK",
    "Mumbai Indians": "MI",
    "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR",
    "Sunrisers Hyderabad": "SRH",
    "Rajasthan Royals": "RR",
    "Delhi Capitals": "DC",
    "Punjab Kings": "PBKS",
    "Gujarat Titans": "GT",
    "Lucknow Super Giants": "LSG",
    "Deccan Chargers": "DEC",
    "Pune Warriors": "PWI",
    "Gujarat Lions": "GL",
    "Kochi Tuskers Kerala": "KTK",
    "Rising Pune Supergiant": "RPS",
}


def get_team_style(team_name):
    """Return (primary_color, text_color) for a given IPL team."""
    return TEAM_COLORS.get(team_name, ("#38BDF8", "#0B1120"))


def get_team_abbr(team_name):
    """Return a short scoreboard abbreviation for a team."""
    if team_name in TEAM_SHORT:
        return TEAM_SHORT[team_name]
    parts = [p[0].upper() for p in str(team_name).split() if p]
    return "".join(parts[:3]) or "IPL"


@st.cache_resource
def load_artifacts(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    """Load the saved Joblib pipeline and training metadata."""
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model pipeline not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Saved model metadata not found: {metadata_path}")

    pipeline = joblib.load(model_path)
    metadata = joblib.load(metadata_path)
    return pipeline, metadata


def compute_match_state(
    target_score,
    current_score,
    wickets_lost,
    completed_overs,
    balls_in_over,
    total_overs=20,
):
    """Compute derived second-innings chase metrics using legal deliveries."""
    target_score = int(target_score)
    current_score = int(current_score)
    wickets_lost = int(wickets_lost)
    completed_overs = int(completed_overs)
    balls_in_over = int(balls_in_over)
    total_overs = int(total_overs)

    total_balls = total_overs * 6
    legal_balls_bowled = completed_overs * 6 + balls_in_over
    overs_decimal = legal_balls_bowled / 6.0
    overs_notation = f"{completed_overs}.{balls_in_over}"

    runs_remaining = max(target_score - current_score, 0)
    balls_remaining = max(total_balls - legal_balls_bowled, 0)
    wickets_in_hand = max(10 - wickets_lost, 0)

    current_run_rate = (
        (current_score * 6.0 / legal_balls_bowled) if legal_balls_bowled > 0 else 0.0
    )
    required_run_rate = (
        (runs_remaining * 6.0 / balls_remaining)
        if balls_remaining > 0
        else (float("inf") if runs_remaining > 0 else 0.0)
    )
    projected_score = int(round(current_run_rate * total_overs)) if legal_balls_bowled > 0 else 0

    return {
        "total_overs": total_overs,
        "total_balls": total_balls,
        "legal_balls_bowled": legal_balls_bowled,
        "overs_completed": overs_decimal,
        "overs_notation": overs_notation,
        "runs_remaining": runs_remaining,
        "balls_remaining": balls_remaining,
        "wickets_in_hand": wickets_in_hand,
        "current_run_rate": current_run_rate,
        "required_run_rate": required_run_rate,
        "projected_score": projected_score,
    }


def validate_match_inputs(
    batting_team,
    bowling_team,
    venue,
    target_score,
    current_score,
    wickets_lost,
    completed_overs,
    balls_in_over,
    total_overs=20,
):
    """Validate match inputs and return (errors, warnings)."""
    errors = []
    warnings = []

    if not batting_team or not bowling_team:
        errors.append("Please select both a batting team and a bowling team.")
    elif batting_team == bowling_team:
        errors.append("Batting team and bowling team must be different.")

    if not venue:
        errors.append("Please select a match venue.")

    if total_overs < 5 or total_overs > 20:
        errors.append("Total innings overs must be between 5 and 20.")

    if target_score < 1:
        errors.append("Target score must be at least 1.")

    if current_score < 0:
        errors.append("Current score cannot be negative.")

    if wickets_lost < 0 or wickets_lost > 10:
        errors.append("Wickets lost must be between 0 and 10.")

    if completed_overs < 0 or completed_overs > total_overs:
        errors.append(f"Completed overs must be between 0 and {total_overs}.")

    if balls_in_over < 0 or balls_in_over > 5:
        errors.append("Balls in current over must be between 0 and 5 (legal deliveries).")

    legal_balls_bowled = completed_overs * 6 + balls_in_over
    total_balls = total_overs * 6

    if legal_balls_bowled > total_balls:
        errors.append(
            f"Overs bowled ({completed_overs}.{balls_in_over}) cannot exceed "
            f"the match limit of {total_overs}.0 overs ({total_balls} legal balls)."
        )

    # A six off the winning shot (or no-ball + six) can push score slightly past target.
    if current_score > target_score + 6:
        errors.append(
            f"Current score ({current_score}) is unrealistically above the target "
            f"({target_score}). Maximum allowed is {target_score + 6}."
        )

    if wickets_lost == 10 and current_score >= target_score:
        errors.append(
            "Invalid state: the batting team cannot be all out (10 wickets lost) "
            "while also having reached the target."
        )

    if not errors and legal_balls_bowled == 0 and (current_score > 0 or wickets_lost > 0):
        warnings.append(
            "0.0 legal overs bowled with runs/wickets on the board (e.g., extras or "
            "run-out before the first legal delivery). Current run rate is set to 0.00."
        )

    if not errors and completed_overs == total_overs and balls_in_over == 0 and current_score < target_score:
        warnings.append(
            f"All {total_overs}.0 overs have been completed; required run rate is not applicable."
        )

    return errors, warnings


def build_feature_row(
    batting_team,
    bowling_team,
    venue,
    target_score,
    current_score,
    wickets_lost,
    state,
    feature_columns,
):
    """Build a single-row DataFrame matching training feature names and order."""
    raw = pd.DataFrame(
        [
            {
                "batting_team": batting_team,
                "bowling_team": bowling_team,
                "venue": venue,
                "target_score": int(target_score),
                "current_score": int(current_score),
                "wickets_lost": int(wickets_lost),
                "runs_remaining": int(state["runs_remaining"]),
                "balls_remaining": int(state["balls_remaining"]),
                "current_run_rate": float(state["current_run_rate"]),
                "required_run_rate": float(state["required_run_rate"]),
                "overs_completed": float(state["overs_completed"]),
            }
        ]
    )
    standardized = standardize_names(raw)
    return standardized[feature_columns]


def predict_win_probability(
    pipeline,
    metadata,
    batting_team,
    bowling_team,
    venue,
    target_score,
    current_score,
    wickets_lost,
    completed_overs,
    balls_in_over,
    total_overs=20,
):
    """Validate inputs, resolve terminal states, or call pipeline.predict_proba()."""
    state = compute_match_state(
        target_score=target_score,
        current_score=current_score,
        wickets_lost=wickets_lost,
        completed_overs=completed_overs,
        balls_in_over=balls_in_over,
        total_overs=total_overs,
    )
    errors, warnings = validate_match_inputs(
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue,
        target_score=target_score,
        current_score=current_score,
        wickets_lost=wickets_lost,
        completed_overs=completed_overs,
        balls_in_over=balls_in_over,
        total_overs=total_overs,
    )

    if errors:
        return {
            "status": "invalid",
            "errors": errors,
            "warnings": warnings,
            "state": state,
            "feature_row": None,
        }

    # Standardize team & venue names identically to training preprocessing.
    std_batting = TEAM_NAME_MAPPING.get(str(batting_team).strip(), str(batting_team).strip())
    std_bowling = TEAM_NAME_MAPPING.get(str(bowling_team).strip(), str(bowling_team).strip())
    std_venue = VENUE_NAME_MAPPING.get(str(venue).strip(), str(venue).strip())

    # Handle completed/terminal match situations without feeding inf/NaN to the model.
    if state["runs_remaining"] <= 0:
        margin = state["wickets_in_hand"]
        wicket_label = "wicket" if margin == 1 else "wickets"
        return {
            "status": "batting_won",
            "headline": f"{std_batting} Won!",
            "summary": (
                f"Target achieved — {std_batting} won by {margin} {wicket_label} "
                f"with {state['balls_remaining']} balls remaining."
            ),
            "batting_win_prob": 1.0,
            "bowling_win_prob": 0.0,
            "used_model": False,
            "warnings": warnings,
            "errors": [],
            "state": state,
            "feature_row": None,
        }

    if state["balls_remaining"] == 0 or wickets_lost == 10:
        if state["runs_remaining"] == 1:
            reason = "overs exhausted" if state["balls_remaining"] == 0 else "all out"
            return {
                "status": "tie",
                "headline": "Match Tied — Super Over!",
                "summary": (
                    f"Scores are level at {current_score} ({reason}). "
                    "Regulation play ended in a tie; a Super Over decides the winner."
                ),
                "batting_win_prob": 0.5,
                "bowling_win_prob": 0.5,
                "used_model": False,
                "warnings": warnings,
                "errors": [],
                "state": state,
                "feature_row": None,
            }

        run_margin = state["runs_remaining"] - 1
        run_label = "run" if run_margin == 1 else "runs"
        reason = "All out" if wickets_lost == 10 else "Innings completed"
        return {
            "status": "bowling_won",
            "headline": f"{std_bowling} Won!",
            "summary": (
                f"{reason} — {std_bowling} defended the target and won by "
                f"{run_margin} {run_label}."
            ),
            "batting_win_prob": 0.0,
            "bowling_win_prob": 1.0,
            "used_model": False,
            "warnings": warnings,
            "errors": [],
            "state": state,
            "feature_row": None,
        }

    feature_columns = metadata["feature_columns"]
    feature_row = build_feature_row(
        batting_team=std_batting,
        bowling_team=std_bowling,
        venue=std_venue,
        target_score=target_score,
        current_score=current_score,
        wickets_lost=wickets_lost,
        state=state,
        feature_columns=feature_columns,
    )

    proba = pipeline.predict_proba(feature_row)[0]
    classes = list(pipeline.classes_)
    pos_idx = classes.index(1)
    neg_idx = classes.index(0)
    batting_prob = float(proba[pos_idx])
    bowling_prob = float(proba[neg_idx])

    return {
        "status": "live",
        "headline": (
            f"{std_batting} Ahead"
            if batting_prob > 0.52
            else (f"{std_bowling} Ahead" if bowling_prob > 0.52 else "Dead Heat")
        ),
        "summary": (
            f"Need {state['runs_remaining']} runs from {state['balls_remaining']} balls "
            f"({state['wickets_in_hand']} wickets in hand)."
        ),
        "batting_win_prob": batting_prob,
        "bowling_win_prob": bowling_prob,
        "used_model": True,
        "warnings": warnings,
        "errors": [],
        "state": state,
        "feature_row": feature_row,
    }


def classify_chase_pressure(required_rr, current_rr, wickets_in_hand):
    """Return a concise chase-difficulty badge label and accent color."""
    if required_rr == float("inf"):
        return "Target Out of Reach", "#EF4444"
    gap = required_rr - current_rr
    if required_rr <= 6.5 and wickets_in_hand >= 6:
        return "Cruising", "#22C55E"
    if gap <= 1.0 and wickets_in_hand >= 5:
        return "Under Control", "#10B981"
    if required_rr <= 10.5 and wickets_in_hand >= 4:
        return "Tight Contest", "#F59E0B"
    if required_rr <= 13.5 or wickets_in_hand >= 3:
        return "High Pressure", "#F97316"
    return "Steep Climb", "#EF4444"


def inject_custom_css():
    """Apply a clean, IPL-inspired dark stadium theme."""
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, #172554 0%, #0B1120 48%, #070B14 100%);
            color: #F1F5F9;
        }
        [data-testid="stHeader"] {
            background: rgba(11, 17, 32, 0.72);
            backdrop-filter: blur(8px);
        }
        .block-container {
            padding-top: 4.2rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        /* Ensure high contrast for all Streamlit widget labels, captions, icons, and tabs */
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] label,
        [data-testid="stCheckbox"] p,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #E2E8F0 !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #CBD5E1 !important;
        }
        [data-testid="stTooltipIcon"] svg,
        [data-testid="stTooltipHoverTarget"] svg {
            color: #94A3B8 !important;
            fill: #94A3B8 !important;
        }
        /* Dark-styled inputs and bordered container */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            border-radius: 16px;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: #1E293B !important;
            border-color: rgba(148, 163, 184, 0.35) !important;
            color: #F8FAFC !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="input"] input {
            color: #F8FAFC !important;
        }
        div[data-baseweb="select"] svg {
            fill: #CBD5E1 !important;
        }
        div[data-baseweb="input"] button {
            background-color: #334155 !important;
            color: #F8FAFC !important;
        }
        /* Tabs readability on dark background */
        button[data-baseweb="tab"] {
            color: #94A3B8 !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #FDE047 !important;
        }
        [data-testid="stProgress"] > div > div {
            background-color: rgba(30, 41, 59, 0.95) !important;
        }
        .stApp header button,
        .stApp header span {
            color: #E2E8F0 !important;
        }
        .hero-banner {
            background: linear-gradient(120deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 58, 138, 0.85) 55%, rgba(124, 45, 18, 0.72) 100%);
            border: 1px solid rgba(245, 176, 65, 0.35);
            border-radius: 18px;
            padding: 1.45rem 1.8rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #0B1120;
            background: linear-gradient(90deg, #F5B041, #FDE047);
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.6rem;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0;
            line-height: 1.15;
            color: #FFFFFF;
        }
        .hero-sub {
            margin: 0.45rem 0 0 0;
            color: #CBD5E1;
            font-size: 0.96rem;
        }
        .panel-card {
            background: rgba(15, 23, 42, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.24rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }
        .team-card {
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            background: rgba(15, 23, 42, 0.92);
            border: 1px solid rgba(148, 163, 184, 0.18);
            text-align: center;
        }
        .team-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 800;
            letter-spacing: 0.08em;
            padding: 0.22rem 0.62rem;
            border-radius: 8px;
            margin-bottom: 0.45rem;
        }
        .team-name {
            font-size: 0.98rem;
            font-weight: 700;
            color: #E2E8F0;
            min-height: 2.3rem;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .team-role {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #94A3B8;
            margin-top: 0.15rem;
        }
        .team-prob {
            font-size: 2.5rem;
            font-weight: 800;
            line-height: 1.05;
            margin-top: 0.35rem;
            color: #FFFFFF;
        }
        .split-bar-wrap {
            margin: 1.1rem 0 0.35rem 0;
        }
        .split-bar-track {
            width: 100%;
            height: 26px;
            border-radius: 999px;
            overflow: hidden;
            display: flex;
            background: rgba(30, 41, 59, 0.9);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .split-bar-labels {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            font-weight: 600;
            color: #CBD5E1;
            margin-top: 0.35rem;
        }
        .metric-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 0.9rem;
        }
        .metric-tile {
            background: rgba(30, 41, 59, 0.65);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 0.72rem 0.85rem;
        }
        .metric-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
        }
        .metric-value {
            font-size: 1.32rem;
            font-weight: 800;
            color: #F8FAFC;
            margin-top: 0.18rem;
        }
        .metric-sub {
            font-size: 0.72rem;
            color: #94A3B8;
            margin-top: 0.1rem;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #F5B041 0%, #F59E0B 100%);
            color: #0B1120;
            font-weight: 800;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1rem;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #FCD34D 0%, #F5B041 100%);
            color: #0B1120;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_probability_dashboard(result, batting_team, bowling_team, venue, target_score, current_score, wickets_lost):
    """Render the live prediction hero cards, split bar, and match metrics."""
    state = result["state"]
    bat_prob = result["batting_win_prob"]
    bowl_prob = result["bowling_win_prob"]
    bat_pct = bat_prob * 100.0
    bowl_pct = bowl_prob * 100.0

    bat_bg, bat_fg = get_team_style(batting_team)
    bowl_bg, bowl_fg = get_team_style(bowling_team)
    bat_abbr = html.escape(get_team_abbr(batting_team))
    bowl_abbr = html.escape(get_team_abbr(bowling_team))
    bat_safe = html.escape(batting_team)
    bowl_safe = html.escape(bowling_team)
    venue_safe = html.escape(venue)

    status = result["status"]
    if status == "live":
        pill_text = "LIVE CHASE PREDICTION"
        pill_bg = "#22C55E"
        pill_fg = "#052E16"
    elif status == "batting_won":
        pill_text = "MATCH COMPLETED · CHASE WON"
        pill_bg = "#F5B041"
        pill_fg = "#0B1120"
    elif status == "tie":
        pill_text = "MATCH TIED · SUPER OVER"
        pill_bg = "#38BDF8"
        pill_fg = "#082F49"
    else:
        pill_text = "MATCH COMPLETED · TARGET DEFENDED"
        pill_bg = "#EF4444"
        pill_fg = "#FFFFFF"

    pressure_label, pressure_color = classify_chase_pressure(
        state["required_run_rate"], state["current_run_rate"], state["wickets_in_hand"]
    )
    if status != "live":
        pressure_label = "Final Result"
        pressure_color = pill_bg

    st.markdown(
        f"""
        <div class="panel-card">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <span class="status-pill" style="background:{pill_bg}; color:{pill_fg};">{pill_text}</span>
                <span class="status-pill" style="background:rgba(15,23,42,0.9); color:{pressure_color}; border:1px solid {pressure_color};">{html.escape(pressure_label)}</span>
            </div>
            <div style="margin-top:0.85rem; display:flex; justify-content:space-between; align-items:baseline; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div style="font-size:1.45rem; font-weight:800; color:#FFFFFF;">{html.escape(result['headline'])}</div>
                    <div style="color:#CBD5E1; font-size:0.9rem; margin-top:0.15rem;">{html.escape(result['summary'])}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:1.25rem; font-weight:800; color:#FDE047;">{current_score}/{wickets_lost} <span style="font-size:0.9rem; color:#94A3B8; font-weight:600;">({state['overs_notation']} / {state['total_overs']}.0 ov)</span></div>
                    <div style="font-size:0.78rem; color:#94A3B8;">Target: {target_score} · {venue_safe}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_bat, col_bowl = st.columns(2)
    with col_bat:
        st.markdown(
            f"""
            <div class="team-card" style="border-top:4px solid {bat_bg};">
                <span class="team-badge" style="background:{bat_bg}; color:{bat_fg};">{bat_abbr}</span>
                <div class="team-name">{bat_safe}</div>
                <div class="team-role">Batting Team (Chasing)</div>
                <div class="team-prob">{bat_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, bat_prob)), text=f"{batting_team} Win Probability")

    with col_bowl:
        st.markdown(
            f"""
            <div class="team-card" style="border-top:4px solid {bowl_bg};">
                <span class="team-badge" style="background:{bowl_bg}; color:{bowl_fg};">{bowl_abbr}</span>
                <div class="team-name">{bowl_safe}</div>
                <div class="team-role">Bowling Team (Defending)</div>
                <div class="team-prob">{bowl_pct:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, bowl_prob)), text=f"{bowling_team} Win Probability")

    st.markdown(
        f"""
        <div class="panel-card" style="margin-top:0.85rem;">
            <div style="font-size:0.8rem; font-weight:700; text-transform:uppercase; letter-spacing:0.08em; color:#CBD5E1;">
                Win Probability Split
            </div>
            <div class="split-bar-wrap">
                <div class="split-bar-track">
                    <div style="width:{bat_pct:.2f}%; background:{bat_bg}; transition:width 0.3s ease;"></div>
                    <div style="width:{bowl_pct:.2f}%; background:{bowl_bg}; transition:width 0.3s ease;"></div>
                </div>
                <div class="split-bar-labels">
                    <span>{bat_abbr}: {bat_pct:.2f}%</span>
                    <span>{bowl_abbr}: {bowl_pct:.2f}%</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    rrr_display = (
        "N/A"
        if state["required_run_rate"] == float("inf")
        else f"{state['required_run_rate']:.2f}"
    )
    rr_gap_display = (
        "N/A"
        if state["required_run_rate"] == float("inf")
        else f"{state['required_run_rate'] - state['current_run_rate']:+.2f}"
    )
    proj_display = str(state["projected_score"]) if state["legal_balls_bowled"] > 0 else "—"

    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-tile">
                <div class="metric-label">Runs Remaining</div>
                <div class="metric-value">{state['runs_remaining']}</div>
                <div class="metric-sub">Target {target_score} · Score {current_score}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">Balls Remaining</div>
                <div class="metric-value">{state['balls_remaining']}</div>
                <div class="metric-sub">{state['legal_balls_bowled']} legal balls bowled</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">Wickets in Hand</div>
                <div class="metric-value">{state['wickets_in_hand']}</div>
                <div class="metric-sub">{wickets_lost} lost of 10</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">Current Run Rate</div>
                <div class="metric-value">{state['current_run_rate']:.2f}</div>
                <div class="metric-sub">Projected @ CRR: {proj_display}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">Required Run Rate</div>
                <div class="metric-value">{rrr_display}</div>
                <div class="metric-sub">Gap (RRR − CRR): {rr_gap_display}</div>
            </div>
            <div class="metric-tile">
                <div class="metric-label">Overs Completed</div>
                <div class="metric-value">{state['overs_notation']}</div>
                <div class="metric-sub">Model value: {state['overs_completed']:.2f} ov</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_model_details(metadata, feature_row):
    """Show model benchmark table from metadata and exact inference inputs."""
    tab_inputs, tab_metrics, tab_notes = st.tabs(
        ["Model Input Features", "Model Benchmark", "About & Notes"]
    )

    with tab_inputs:
        if feature_row is not None:
            st.caption(
                "Exact 11-feature row passed to `pipeline.predict_proba()` "
                "(column names and order match training)."
            )
            st.dataframe(feature_row, width="stretch", hide_index=True)
        else:
            st.info(
                "This match situation is resolved directly by terminal cricket rules "
                "(completed chase, tie, all out, or overs exhausted) rather than calling "
                "the statistical model."
            )

    with tab_metrics:
        comp = metadata.get("model_comparison", {})
        if comp:
            comp_df = pd.DataFrame(comp).T
            comp_df.index.name = "Algorithm"
            st.caption(
                f"Selected model: **{metadata.get('best_model', 'Logistic Regression')}** "
                f"({metadata.get('selection_criterion', 'ROC-AUC')}) · "
                f"Chronological test split: {metadata.get('split_info', {}).get('test_matches', 'N/A')} matches "
                f"({metadata.get('split_info', {}).get('test_date_min', '')} to "
                f"{metadata.get('split_info', {}).get('test_date_max', '')})."
            )
            st.dataframe(
                comp_df.style.format("{:.4f}"),
                width="stretch",
            )
        else:
            st.write("No comparison metrics recorded in metadata.")

    with tab_notes:
        split = metadata.get("split_info", {})
        audit = metadata.get("data_audit", {})
        st.markdown(
            f"""
            - **Model:** `{metadata.get('best_model', 'Logistic Regression')}` pipeline (`ColumnTransformer` + `StandardScaler` + `OneHotEncoder`)
            - **Dataset:** `{metadata.get('source_csv', 'ipl_second_innings_features.csv')}` ({audit.get('cleaned_matches', 'N/A')} cleaned matches, {audit.get('cleaned_rows', 'N/A')} deliveries)
            - **Split:** {split.get('train_matches', 'N/A')} train matches ({split.get('train_date_min', '')} → {split.get('train_date_max', '')}) | {split.get('test_matches', 'N/A')} test matches ({split.get('test_date_min', '')} → {split.get('test_date_max', '')})
            - **Overs encoding:** `overs_completed = legal_balls_bowled / 6.0` (so `12.4` overs in cricket notation becomes `12.67` decimal overs for the model).
            - **Scikit-learn version:** `{metadata.get('sklearn_version', 'unknown')}`
            - **Scoring-era caveat:** Modern IPL seasons (2023–2026) feature higher scoring rates than 2008–2022 averages, so probabilities can be slightly conservative for chasing teams during high-scoring games.
            """
        )


def main():
    st.set_page_config(
        page_title="IPL Live Win Predictor",
        page_icon="🏏",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()

    try:
        pipeline, metadata = load_artifacts()
    except Exception as exc:
        st.error(f"Failed to load saved model artifacts: {exc}")
        st.stop()

    best_model = metadata.get("best_model", "Logistic Regression")
    best_auc = metadata.get("model_comparison", {}).get(best_model, {}).get("roc_auc")
    auc_text = f" · ROC-AUC {best_auc:.4f}" if isinstance(best_auc, (int, float)) else ""

    st.markdown(
        f"""
        <div class="hero-banner">
            <span class="hero-eyebrow">IPL Second-Innings Analytics</span>
            <h1 class="hero-title">🏏 IPL Live Match Win Predictor</h1>
            <p class="hero-sub">
                Real-time chasing win probability powered by the saved <strong>{html.escape(best_model)}</strong> pipeline{html.escape(auc_text)}.
                Enter the live second-innings match situation below.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    categories = metadata.get("categories", {})
    all_teams = categories.get("teams", [])
    active_teams = categories.get("active_recent_teams", all_teams)
    venues = categories.get("venues", [])

    left_col, right_col = st.columns([0.42, 0.58], gap="large")

    with left_col:
        st.markdown("### Match Situation")
        show_historical = st.checkbox(
            "Include historical / defunct IPL franchises",
            value=False,
            help="Includes Deccan Chargers, Pune Warriors, Gujarat Lions, Kochi Tuskers Kerala, and Rising Pune Supergiant.",
        )
        team_options = all_teams if show_historical else active_teams

        default_bat = (
            team_options.index("Mumbai Indians")
            if "Mumbai Indians" in team_options
            else 0
        )
        default_bowl = (
            team_options.index("Chennai Super Kings")
            if "Chennai Super Kings" in team_options
            else min(1, len(team_options) - 1)
        )
        default_venue = (
            venues.index("Wankhede Stadium, Mumbai")
            if "Wankhede Stadium, Mumbai" in venues
            else 0
        )

        with st.container(border=True):
            c1, c2 = st.columns(2)
            with c1:
                batting_team = st.selectbox(
                    "Batting Team (Chasing)",
                    options=team_options,
                    index=default_bat,
                )
            with c2:
                bowling_team = st.selectbox(
                    "Bowling Team (Defending)",
                    options=team_options,
                    index=default_bowl,
                )

            venue = st.selectbox(
                "Venue",
                options=venues,
                index=default_venue,
            )

            s1, s2, s3 = st.columns(3)
            with s1:
                target_score = st.number_input(
                    "Target Score",
                    min_value=1,
                    max_value=350,
                    value=180,
                    step=1,
                )
            with s2:
                current_score = st.number_input(
                    "Current Score",
                    min_value=0,
                    max_value=356,
                    value=112,
                    step=1,
                )
            with s3:
                wickets_lost = st.number_input(
                    "Wickets Lost",
                    min_value=0,
                    max_value=10,
                    value=3,
                    step=1,
                )

            o1, o2, o3 = st.columns(3)
            with o1:
                completed_overs = st.number_input(
                    "Overs",
                    min_value=0,
                    max_value=20,
                    value=13,
                    step=1,
                    help="Whole completed overs (e.g., 13 for 13.2 overs).",
                )
            with o2:
                balls_in_over = st.number_input(
                    "Balls (0–5)",
                    min_value=0,
                    max_value=5,
                    value=2,
                    step=1,
                    help="Legal balls bowled in the current over (0 to 5).",
                )
            with o3:
                total_overs = st.number_input(
                    "Match Overs",
                    min_value=5,
                    max_value=20,
                    value=20,
                    step=1,
                    help="Normally 20 overs; lower only for shortened matches.",
                )

            st.caption(
                f"Entered overs: **{int(completed_overs)}.{int(balls_in_over)}** "
                f"({int(completed_overs) * 6 + int(balls_in_over)} legal balls) · "
                "Wides and no-balls add runs but do not count as legal balls."
            )
            predict_clicked = st.button(
                "Predict Win Probability",
                type="primary",
                width="stretch",
            )

        _ = predict_clicked  # Predictions update live and also on explicit button click.

    result = predict_win_probability(
        pipeline=pipeline,
        metadata=metadata,
        batting_team=batting_team,
        bowling_team=bowling_team,
        venue=venue,
        target_score=int(target_score),
        current_score=int(current_score),
        wickets_lost=int(wickets_lost),
        completed_overs=int(completed_overs),
        balls_in_over=int(balls_in_over),
        total_overs=int(total_overs),
    )

    with right_col:
        if result["status"] == "invalid":
            st.markdown("### Match Situation Validation")
            for err in result["errors"]:
                st.error(err)
            st.info(
                "Fix the highlighted inputs on the left to calculate live win probabilities."
            )
        else:
            for warn in result["warnings"]:
                st.warning(warn)
            render_probability_dashboard(
                result=result,
                batting_team=batting_team,
                bowling_team=bowling_team,
                venue=venue,
                target_score=int(target_score),
                current_score=int(current_score),
                wickets_lost=int(wickets_lost),
            )

    st.markdown("---")
    render_model_details(metadata, result.get("feature_row"))


if __name__ == "__main__":
    main()
