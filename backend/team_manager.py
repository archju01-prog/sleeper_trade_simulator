"""Team management advisor: IR slot alerts, weekly spot-start streamers, drop rankings, and CRN-simulated add/drops."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .fantasycalc import get_player_fc_value
from .lineup import (
    INJURED_OUT_STATUSES,
    SKILL_POSITIONS,
    solve_full_strength_ppg,
    solve_weekly_lineup,
)
from .simulator import (
    SimulationContext,
    compute_team_weekly_profile,
    fast_reevaluate_single_team,
)
from .trade_finder import _format_player_brief

ALL_POSITIONS: Set[str] = {"QB", "RB", "WR", "TE", "K", "DEF"}


def _build_ir_alerts(
    my_team: Dict[str, Any],
    players_master: Dict[str, Dict[str, Any]],
    reserve_slots: int,
    effective_weekly_projections: Dict[str, Dict[int, float]],
    current_week: int,
) -> List[Dict[str, Any]]:
    alerts: List[Dict[str, Any]] = []
    res_set = set(my_team.get("reserve") or [])
    open_ir = max(0, reserve_slots - len(res_set))

    for pid in my_team.get("players") or []:
        p = players_master.get(pid) or {}
        inj = str(p.get("injury_status") or "").strip().upper()
        cur_pts = float((effective_weekly_projections.get(pid) or {}).get(current_week, 0.0))
        if pid not in res_set and inj in INJURED_OUT_STATUSES:
            alerts.append(
                {
                    "type": "move_to_ir",
                    "severity": "high" if open_ir > 0 else "info",
                    "player_id": pid,
                    "full_name": p.get("full_name", pid),
                    "position": p.get("position", "?"),
                    "injury_status": inj,
                    "message": (
                        f"Move {p.get('full_name', pid)} ({p.get('position', '?')}, {inj}) to open IR slot "
                        f"({open_ir} open) for a free FA pickup without dropping anyone."
                        if open_ir > 0
                        else f"{p.get('full_name', pid)} ({p.get('position', '?')}) is {inj} on active roster (IR slots full)."
                    ),
                }
            )
        elif pid in res_set and inj not in INJURED_OUT_STATUSES and cur_pts > 0.5:
            alerts.append(
                {
                    "type": "activate_from_ir",
                    "severity": "high",
                    "player_id": pid,
                    "full_name": p.get("full_name", pid),
                    "position": p.get("position", "?"),
                    "injury_status": inj or "ACTIVE",
                    "message": (
                        f"{p.get('full_name', pid)} ({p.get('position', '?')}) is projected for {cur_pts:.1f} pts in Wk {current_week} "
                        f"while sitting in IR — activate if healthy."
                    ),
                }
            )
    return alerts


def _collect_unrostered_candidates(session: Dict[str, Any]) -> Dict[str, Any]:
    """Gather healthy skill & K/DEF free agents plus full FA dropdown pool."""
    league_info = session["league_info"]
    players_master = session["players_master"]
    fc_values = session["fc_values"]
    ros_totals = session["ros_totals"]
    sim_ctx: SimulationContext = session["sim_ctx"]
    eff_proj = sim_ctx.effective_weekly_projections
    cur_wk = sim_ctx.current_week

    rostered_ids: Set[str] = set()
    for t in league_info["teams"]:
        rostered_ids.update(str(pid) for pid in (t.get("players") or []))

    pos_base = {"QB": 15.0, "RB": 7.0, "WR": 7.5, "TE": 6.0}
    healthy_skill: List[Tuple[float, str]] = []
    healthy_k: List[Tuple[float, str]] = []
    healthy_def: List[Tuple[float, str]] = []
    fa_options_scored: List[Tuple[float, Dict[str, Any]]] = []

    for pid, pinfo in players_master.items():
        if pid in rostered_ids:
            continue
        pos = str(pinfo.get("position") or "")
        if pos not in ALL_POSITIONS:
            continue
        ros = ros_totals.get(pid) or {}
        ros_pts = float(ros.get("total_pts") or 0.0)
        ppg = float(ros.get("ppg") or 0.0)
        fc = float((fc_values.get(pid) or {}).get("fc_value") or 0.0)
        cur_pts = float((eff_proj.get(pid) or {}).get(cur_wk, 0.0))

        if ros_pts <= 0.5 and fc <= 50.0 and cur_pts <= 0.5:
            continue

        inj_st = str(pinfo.get("injury_status") or "").strip().upper()
        is_inj = inj_st in INJURED_OUT_STATUSES

        if pos in SKILL_POSITIONS:
            vorp = max(-2.0, ppg - pos_base.get(pos, 7.0))
            comp = vorp * 120.0 + ros_pts * 8.0 + fc * 0.75 + cur_pts * 5.0
            if not is_inj:
                healthy_skill.append((comp, pid))
        elif pos == "K":
            comp = ros_pts * 10.0 + cur_pts * 20.0
            if not is_inj:
                healthy_k.append((comp, pid))
        elif pos == "DEF":
            comp = ros_pts * 10.0 + cur_pts * 20.0
            if not is_inj:
                healthy_def.append((comp, pid))

        dropdown_score = (0.2 if is_inj else 1.0) * (ros_pts * 12.0 + cur_pts * 18.0 + fc * 0.5)
        fa_options_scored.append(
            (
                dropdown_score,
                {
                    "player_id": pid,
                    "full_name": pinfo.get("full_name", pid),
                    "position": pos,
                    "team": pinfo.get("team", "FA"),
                    "injury_status": pinfo.get("injury_status") or "",
                    "ppg": round(ppg, 2),
                    "ros_pts": round(ros_pts, 1),
                    "cur_wk_pts": round(cur_pts, 1),
                    "fc_value": round(fc, 0),
                },
            )
        )

    healthy_skill.sort(key=lambda x: x[0], reverse=True)
    healthy_k.sort(key=lambda x: x[0], reverse=True)
    healthy_def.sort(key=lambda x: x[0], reverse=True)
    fa_options_scored.sort(key=lambda x: x[0], reverse=True)

    return {
        "healthy_skill": [pid for _, pid in healthy_skill[:50]],
        "healthy_k": [pid for _, pid in healthy_k[:20]],
        "healthy_def": [pid for _, pid in healthy_def[:20]],
        "healthy_kd": [pid for _, pid in (healthy_def[:20] + healthy_k[:20])],
        "all_fa_options": [entry for _, entry in fa_options_scored[:160]],
    }


def _solve_roster_totals(
    roster_ids: List[str],
    reserve_ids: Set[str],
    sim_ctx: SimulationContext,
) -> Tuple[float, float, Dict[int, Tuple[float, List[Dict[str, Any]]]]]:
    """Sum optimal weekly starter points across sim_weeks and playoff_weeks."""
    total_pts = 0.0
    po_pts = 0.0
    by_week: Dict[int, Tuple[float, List[Dict[str, Any]]]] = {}
    po_set = set(sim_ctx.playoff_weeks)
    for w in sim_ctx.sim_weeks:
        w_pts, starters, _ = solve_weekly_lineup(
            roster_ids,
            w,
            sim_ctx.effective_weekly_projections,
            sim_ctx.players_master,
            sim_ctx.streaming_baselines,
            sim_ctx.starter_slots,
            reserve_ids=reserve_ids,
        )
        total_pts += w_pts
        if w in po_set:
            po_pts += w_pts
        by_week[w] = (w_pts, starters)
    return round(total_pts, 2), round(po_pts, 2), by_week


def _rank_drop_candidates(
    my_team: Dict[str, Any],
    sim_ctx: SimulationContext,
    players_master: Dict[str, Dict[str, Any]],
    fc_values: Dict[str, Dict[str, Any]],
    ros_totals: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rank active roster players from safest drop to most untouchable core starter."""
    roster_ids = list(my_team.get("players") or [])
    reserve_set = set(my_team.get("reserve") or [])
    active_ids = [pid for pid in roster_ids if pid not in reserve_set]

    base_total, base_po, base_by_wk = _solve_roster_totals(roster_ids, reserve_set, sim_ctx)

    pos_counts: Dict[str, int] = {}
    for pid in active_ids:
        pos = str((players_master.get(pid) or {}).get("position") or "")
        pos_counts[pos] = pos_counts.get(pos, 0) + 1

    ranked: List[Tuple[Tuple[int, float], Dict[str, Any]]] = []
    for pid in active_ids:
        pinfo = players_master.get(pid) or {}
        pos = str(pinfo.get("position") or "?")
        if pos not in ALL_POSITIONS:
            continue

        reduced = [p for p in roster_ids if p != pid]
        red_total, red_po, _ = _solve_roster_totals(reduced, reserve_set, sim_ctx)
        loss_ros = round(max(0.0, base_total - red_total), 2)
        loss_po = round(max(0.0, base_po - red_po), 2)

        weeks_started = sum(
            1
            for w in sim_ctx.sim_weeks
            if any(st.get("player_id") == pid for st in base_by_wk[w][1])
        )
        cur_pts = round(float((sim_ctx.effective_weekly_projections.get(pid) or {}).get(sim_ctx.current_week, 0.0)), 1)
        ros = ros_totals.get(pid) or {}
        fc = round(get_player_fc_value(pid, fc_values, ros_totals), 0)

        is_only_k = pos == "K" and pos_counts.get("K", 0) <= 1
        is_only_def = pos == "DEF" and pos_counts.get("DEF", 0) <= 1

        if is_only_k:
            role_label = "Only K"
        elif is_only_def:
            role_label = "Only DEF"
        elif loss_ros < 1.0 and fc < 500.0:
            role_label = "Safe Drop"
        elif weeks_started <= 1 and loss_ros < 4.5:
            role_label = "Bench Depth"
        else:
            role_label = "Core Starter"

        sort_key = (
            1 if (is_only_k or is_only_def) else 0,
            loss_ros * 80.0 + loss_po * 110.0 + fc * 0.35 + weeks_started * 25.0,
        )
        ranked.append(
            (
                sort_key,
                {
                    "player_id": pid,
                    "full_name": pinfo.get("full_name", pid),
                    "position": pos,
                    "team": pinfo.get("team", "FA"),
                    "injury_status": pinfo.get("injury_status") or "",
                    "ppg": round(float(ros.get("ppg") or 0.0), 2),
                    "cur_wk_pts": cur_pts,
                    "ros_pts": round(float(ros.get("total_pts") or 0.0), 1),
                    "fc_value": fc,
                    "loss_ros_pts": loss_ros,
                    "loss_po_pts": loss_po,
                    "weeks_started": weeks_started,
                    "is_only_k": is_only_k,
                    "is_only_def": is_only_def,
                    "role_label": role_label,
                },
            )
        )

    ranked.sort(key=lambda item: item[0])
    return [entry for _, entry in ranked]


def _evaluate_weekly_streamers(
    my_roster: List[str],
    my_reserve: Set[str],
    week: int,
    sim_ctx: SimulationContext,
    healthy_skill: List[str],
    healthy_kd: List[str],
    players_master: Dict[str, Dict[str, Any]],
    fc_values: Dict[str, Dict[str, Any]],
    ros_totals: Dict[str, Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Identify healthy free agents who improve the optimal starting lineup in `week`."""
    eff_proj = sim_ctx.effective_weekly_projections
    base_pts, base_starters, _ = solve_weekly_lineup(
        my_roster,
        week,
        eff_proj,
        players_master,
        sim_ctx.streaming_baselines,
        sim_ctx.starter_slots,
        reserve_ids=my_reserve,
    )
    base_starter_ids = [st["player_id"] for st in base_starters]
    base_names_by_id = {
        st["player_id"]: (
            f"Streamer ({st['position']})"
            if st.get("is_streamer")
            else str((players_master.get(st["player_id"]) or {}).get("full_name") or st["player_id"])
        )
        for st in base_starters
    }

    skill_rows: List[Dict[str, Any]] = []
    kd_rows: List[Dict[str, Any]] = []
    roster_set = set(my_roster)

    for pid in healthy_skill + healthy_kd:
        if pid in roster_set:
            continue
        wk_pts = float((eff_proj.get(pid) or {}).get(week, 0.0))
        if wk_pts <= 0.5:
            continue

        pinfo = players_master.get(pid) or {}
        pos = str(pinfo.get("position") or "?")
        post_pts, post_starters, _ = solve_weekly_lineup(
            my_roster + [pid],
            week,
            eff_proj,
            players_master,
            sim_ctx.streaming_baselines,
            sim_ctx.starter_slots,
            reserve_ids=my_reserve,
        )
        d_wk_pts = round(post_pts - base_pts, 2)
        if d_wk_pts < 0.15:
            continue

        used_st = next((st for st in post_starters if st.get("player_id") == pid), None)
        if not used_st:
            continue

        post_starter_ids = {st["player_id"] for st in post_starters}
        displaced = [sid for sid in base_starter_ids if sid not in post_starter_ids]
        if displaced:
            replaces_name = ", ".join(base_names_by_id.get(sid, sid) for sid in displaced[:1])
        else:
            replaces_name = "Empty / Streamer"

        ros = ros_totals.get(pid) or {}
        row = {
            "player_id": pid,
            "full_name": pinfo.get("full_name", pid),
            "position": pos,
            "team": pinfo.get("team", "FA"),
            "slot": used_st["slot"],
            "wk_proj_pts": round(wk_pts, 1),
            "d_wk_pts": d_wk_pts,
            "replaces_name": replaces_name,
            "ros_pts": round(float(ros.get("total_pts") or 0.0), 1),
            "fc_value": round(get_player_fc_value(pid, fc_values, ros_totals), 0),
        }
        if pos in ("K", "DEF"):
            kd_rows.append(row)
        else:
            skill_rows.append(row)

    skill_rows.sort(key=lambda r: (r["d_wk_pts"], r["wk_proj_pts"]), reverse=True)
    kd_rows.sort(key=lambda r: (r["d_wk_pts"], r["wk_proj_pts"]), reverse=True)

    return {
        "skill": skill_rows[:15],
        "kd": kd_rows[:12],
    }


def _build_weekly_rows_single_team(
    team_idx: int,
    add_pid: str,
    base_prof: Dict[str, Any],
    post_prof: Dict[str, Any],
    base_t: Dict[str, Any],
    post_t: Dict[str, Any],
    base_sim: Dict[str, Any],
    post_sim: Dict[str, Any],
    sim_ctx: SimulationContext,
    teams_by_rid: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    num_po = len(sim_ctx.playoff_weeks)
    for w_idx, w in enumerate(sim_ctx.sim_weeks):
        is_playoff = w >= sim_ctx.playoff_week_start
        base_pts = round(float(base_prof["weekly_mu"][w_idx]), 2)
        post_pts = round(float(post_prof["weekly_mu"][w_idx]), 2)
        if is_playoff:
            po_round_idx = sim_ctx.playoff_weeks.index(w) if w in sim_ctx.playoff_weeks else 0
            # Map from end of playoff bracket so Week 16 (2 weeks left) cleanly reads Semis -> Finals
            rounds_from_end = (num_po - 1 - po_round_idx) if num_po >= 1 else 0
            if rounds_from_end >= 2:
                opp_name = "Quarterfinals (Rd 1)"
                prob_label = "Adv to Semis"
                base_h2h = base_t["semis_pct"]
                post_h2h = post_t["semis_pct"]
                prob2_label = "1st-Rd Bye"
                base_med = base_t["bye_pct"]
                post_med = post_t["bye_pct"]
            elif rounds_from_end == 1:
                opp_name = "Semifinals (Rd 2)"
                prob_label = "Adv to Finals"
                base_h2h = base_t["finals_pct"]
                post_h2h = post_t["finals_pct"]
                prob2_label = "In Semis"
                base_med = base_t["semis_pct"]
                post_med = post_t["semis_pct"]
            else:
                opp_name = "Championship Finals"
                prob_label = "Win Title"
                base_h2h = base_t["champ_pct"]
                post_h2h = post_t["champ_pct"]
                prob2_label = "In Finals"
                base_med = base_t["finals_pct"]
                post_med = post_t["finals_pct"]
        else:
            opp_rid = base_sim["h2h_opponents"].get(team_idx, {}).get(w)
            opp_name = teams_by_rid[opp_rid]["team_name"] if opp_rid in teams_by_rid else "BYE"
            prob_label = "H2H Win"
            prob2_label = "Median Win"
            base_h2h = base_sim["h2h_win_probs"].get(team_idx, {}).get(w)
            post_h2h = post_sim["h2h_win_probs"].get(team_idx, {}).get(w)
            base_med = base_sim["med_win_probs"].get(team_idx, {}).get(w)
            post_med = post_sim["med_win_probs"].get(team_idx, {}).get(w)

        post_starters_raw = post_prof["lineups_by_week"][w]["starters"]
        added_started = any(st.get("player_id") == add_pid for st in post_starters_raw)
        rows.append(
            {
                "week": w,
                "phase": "Playoff" if is_playoff else "Regular",
                "opponent_name": opp_name,
                "prob_label": prob_label,
                "prob2_label": prob2_label,
                "base_pts": base_pts,
                "post_pts": post_pts,
                "d_pts": round(post_pts - base_pts, 2),
                "base_h2h_pct": base_h2h,
                "post_h2h_pct": post_h2h,
                "d_h2h_pct": round(post_h2h - base_h2h, 2) if (base_h2h is not None and post_h2h is not None) else None,
                "base_med_pct": base_med,
                "post_med_pct": post_med,
                "d_med_pct": round(post_med - base_med, 2) if (base_med is not None and post_med is not None) else None,
                "added_player_started": added_started,
                "post_starters": [
                    {
                        "slot": s["slot"],
                        "full_name": (
                            f"Streamer ({s['position']})"
                            if s["is_streamer"]
                            else (sim_ctx.players_master.get(s["player_id"]) or {}).get("full_name", s["player_id"])
                        ),
                        "points": s["points"],
                        "is_added": s["player_id"] == add_pid,
                    }
                    for s in post_starters_raw
                ],
            }
        )
    return rows


def analyze_team_management(
    session: Dict[str, Any],
    my_roster_id: Optional[int] = None,
    max_ros_moves: int = 15,
) -> Dict[str, Any]:
    """Run full team management advisor: IR alerts, weekly streamers, drop list, and CRN add/drop upgrades."""
    t0 = time.perf_counter()
    league_info = session["league_info"]
    players_master = session["players_master"]
    fc_values = session["fc_values"]
    ros_totals = session["ros_totals"]
    sim_ctx: SimulationContext = session["sim_ctx"]
    baseline_matrix: np.ndarray = session["baseline_team_matrix"]
    baseline_sim: Dict[str, Any] = session["baseline_sim"]

    teams_by_rid = {int(t["roster_id"]): t for t in league_info["teams"]}
    target_rid = int(my_roster_id or league_info["my_roster_id"])
    if target_rid not in teams_by_rid:
        raise ValueError(f"Roster ID {target_rid} not found.")

    my_team = teams_by_rid[target_rid]
    my_idx = sim_ctx.roster_id_to_idx[target_rid]
    my_roster = list(my_team.get("players") or [])
    my_reserve = set(my_team.get("reserve") or [])
    reserve_slots = int(league_info.get("reserve_slots") or 2)

    ir_alerts = _build_ir_alerts(
        my_team,
        players_master,
        reserve_slots,
        sim_ctx.effective_weekly_projections,
        sim_ctx.current_week,
    )
    open_ir = max(0, reserve_slots - len(my_reserve))
    eligible_ir_move_pid = next(
        (a["player_id"] for a in ir_alerts if a["type"] == "move_to_ir" and open_ir > 0),
        None,
    )

    fa_data = _collect_unrostered_candidates(session)
    drop_candidates = _rank_drop_candidates(my_team, sim_ctx, players_master, fc_values, ros_totals)

    cur_wk = sim_ctx.current_week
    next_wk = cur_wk + 1 if cur_wk < 17 else None

    streamers_cur = _evaluate_weekly_streamers(
        my_roster,
        my_reserve,
        cur_wk,
        sim_ctx,
        fa_data["healthy_skill"],
        fa_data["healthy_kd"],
        players_master,
        fc_values,
        ros_totals,
    )
    streamers_next = (
        _evaluate_weekly_streamers(
            my_roster,
            my_reserve,
            next_wk,
            sim_ctx,
            fa_data["healthy_skill"],
            fa_data["healthy_kd"],
            players_master,
            fc_values,
            ros_totals,
        )
        if next_wk is not None
        else {"skill": [], "kd": []}
    )

    # Current week matchup snapshot
    base_by_idx = {t["team_idx"]: t for t in baseline_sim["teams"]}
    base_me = base_by_idx[my_idx]
    base_prof = session["baseline_profiles"][my_idx]
    cur_lineup = base_prof["lineups_by_week"].get(cur_wk) or {"projected_pts": 0.0, "starters": []}
    is_po_now = cur_wk >= sim_ctx.playoff_week_start
    if is_po_now:
        po_rem = len(sim_ctx.playoff_weeks)
        if po_rem >= 3:
            opp_label = "Quarterfinals (Week 15)"
        elif po_rem == 2:
            opp_label = "Semifinals (Week 16)"
        else:
            opp_label = "Championship (Week 17)"
    else:
        opp_rid = baseline_sim["h2h_opponents"].get(my_idx, {}).get(cur_wk)
        opp_label = teams_by_rid[opp_rid]["team_name"] if opp_rid in teams_by_rid else "BYE"

    current_matchup = {
        "week": cur_wk,
        "phase": "Playoff" if is_po_now else "Regular",
        "opponent_name": opp_label,
        "projected_pts": round(float(cur_lineup.get("projected_pts") or 0.0), 1),
        "h2h_pct": baseline_sim["h2h_win_probs"].get(my_idx, {}).get(cur_wk),
        "med_pct": baseline_sim["med_win_probs"].get(my_idx, {}).get(cur_wk) if sim_ctx.use_median_scoring else None,
        "playoff_pct": base_me["playoff_pct"],
        "bye_pct": base_me["bye_pct"],
        "semis_pct": base_me["semis_pct"],
        "finals_pct": base_me["finals_pct"],
        "champ_pct": base_me["champ_pct"],
        "exp_wins": base_me["exp_wins"],
        "exp_losses": base_me["exp_losses"],
        "starters": [
            {
                "slot": st["slot"],
                "full_name": (
                    f"Streamer ({st['position']})"
                    if st.get("is_streamer")
                    else (players_master.get(st["player_id"]) or {}).get("full_name", st["player_id"])
                ),
                "points": st["points"],
                "is_streamer": bool(st.get("is_streamer")),
            }
            for st in (cur_lineup.get("starters") or [])
        ],
    }

    # CRN-Verified Permanent ROS Add / Drop Upgrades
    base_total_pts, base_po_pts, _ = _solve_roster_totals(my_roster, my_reserve, sim_ctx)
    base_full_ppg = solve_full_strength_ppg(
        my_roster, ros_totals, players_master, sim_ctx.starter_slots, reserve_ids=my_reserve
    )

    candidate_adds = (
        fa_data["healthy_skill"][:35]
        + fa_data["healthy_def"][:12]
        + fa_data["healthy_k"][:12]
    )

    skill_drops = [
        d["player_id"]
        for d in drop_candidates
        if not d["is_only_k"] and not d["is_only_def"]
    ][:5]
    k_drops = [d["player_id"] for d in drop_candidates if d["position"] == "K"][:2]
    def_drops = [d["player_id"] for d in drop_candidates if d["position"] == "DEF"][:2]

    stage1_moves: List[Tuple[float, str, Optional[str], Dict[str, Any]]] = []
    seen_pairs: Set[Tuple[str, Optional[str]]] = set()

    for add_pid in candidate_adds:
        add_pos = str((players_master.get(add_pid) or {}).get("position") or "")
        if add_pos == "K":
            drops_for_add: List[Optional[str]] = list(dict.fromkeys(k_drops + skill_drops[:2]))
        elif add_pos == "DEF":
            drops_for_add = list(dict.fromkeys(def_drops + skill_drops[:2]))
        else:
            drops_for_add = list(skill_drops)

        if eligible_ir_move_pid is not None:
            drops_for_add = [None] + drops_for_add

        for d_pid in drops_for_add:
            if (add_pid, d_pid) in seen_pairs:
                continue
            seen_pairs.add((add_pid, d_pid))

            if d_pid is None:
                new_roster = my_roster + [add_pid]
                new_res = my_reserve | ({eligible_ir_move_pid} if eligible_ir_move_pid else set())
            else:
                new_roster = [p for p in my_roster if p != d_pid] + [add_pid]
                new_res = my_reserve - {d_pid}

            post_total, post_po, post_by_wk = _solve_roster_totals(new_roster, new_res, sim_ctx)
            d_total_pts = round(post_total - base_total_pts, 2)
            d_po_pts = round(post_po - base_po_pts, 2)
            if d_total_pts <= 0.25 and d_po_pts <= 0.25:
                continue

            weeks_started = sum(
                1
                for w in sim_ctx.sim_weeks
                if any(st.get("player_id") == add_pid for st in post_by_wk[w][1])
            )
            if weeks_started <= 0:
                continue

            s1_score = d_total_pts + 1.5 * d_po_pts + (3.0 if d_pid is None else 0.0)
            stage1_moves.append(
                (
                    s1_score,
                    add_pid,
                    d_pid,
                    {
                        "new_roster": new_roster,
                        "new_res": new_res,
                        "d_total_pts": d_total_pts,
                        "d_po_pts": d_po_pts,
                        "weeks_started": weeks_started,
                        "ir_moved_pid": eligible_ir_move_pid if d_pid is None else None,
                    },
                )
            )

    stage1_moves.sort(key=lambda item: item[0], reverse=True)

    selected_moves: List[Tuple[str, Optional[str], Dict[str, Any]]] = []
    add_counts: Dict[str, int] = {}
    for _, add_pid, d_pid, meta in stage1_moves:
        if add_counts.get(add_pid, 0) >= 2:
            continue
        selected_moves.append((add_pid, d_pid, meta))
        add_counts[add_pid] = add_counts.get(add_pid, 0) + 1
        if len(selected_moves) >= 24:
            break

    ros_upgrades: List[Dict[str, Any]] = []
    for add_pid, d_pid, meta in selected_moves:
        post_prof = compute_team_weekly_profile(
            meta["new_roster"], meta["new_res"], sim_ctx, include_lineups=False
        )
        sim_out = fast_reevaluate_single_team(
            baseline_matrix,
            my_idx,
            post_prof["scores"],
            sim_ctx,
            track_weekly=False,
        )
        post_me = {t["team_idx"]: t for t in sim_out["teams"]}[my_idx]

        d_champ = round(post_me["champ_pct"] - base_me["champ_pct"], 2)
        d_finals = round(post_me["finals_pct"] - base_me["finals_pct"], 2)
        d_semis = round(post_me["semis_pct"] - base_me["semis_pct"], 2)
        d_bye = round(post_me["bye_pct"] - base_me["bye_pct"], 2)
        d_po = round(post_me["playoff_pct"] - base_me["playoff_pct"], 2)
        d_wins = round(post_me["exp_wins"] - base_me["exp_wins"], 2)
        d_cur_wk = round(float(post_prof["weekly_mu"][0] - base_prof["weekly_mu"][0]), 2) if len(post_prof["weekly_mu"]) else 0.0

        post_full_ppg = solve_full_strength_ppg(
            meta["new_roster"], ros_totals, players_master, sim_ctx.starter_slots, reserve_ids=meta["new_res"]
        )
        d_full_ppg = round(post_full_ppg - base_full_ppg, 2)

        if d_champ <= 0.0 and d_po <= 0.15 and d_wins <= 0.05 and meta["d_total_pts"] < 2.0:
            continue

        if d_champ >= 0.75 or (d_po >= 2.0 and d_wins >= 0.25):
            verdict = "STRONG ADD"
            verdict_tier = "strong"
        elif d_champ >= 0.25 or d_po >= 0.75 or meta["d_po_pts"] >= 6.0:
            verdict = "SOLID UPGRADE"
            verdict_tier = "solid"
        elif meta["d_po_pts"] >= 2.0:
            verdict = "PLAYOFF BOOST"
            verdict_tier = "playoff"
        else:
            verdict = "STREAM / DEPTH"
            verdict_tier = "depth"

        rank_score = round(
            d_champ * 3.0 + d_po * 0.4 + d_wins * 2.0 + meta["d_total_pts"] * 0.08,
            3,
        )

        ir_note = ""
        if meta["ir_moved_pid"]:
            ir_name = (players_master.get(meta["ir_moved_pid"]) or {}).get("full_name", meta["ir_moved_pid"])
            ir_note = f"Free IR Pickup: places {ir_name} on open IR slot (no roster drop needed)."

        ros_upgrades.append(
            {
                "verdict": verdict,
                "verdict_tier": verdict_tier,
                "rank_score": rank_score,
                "add_player": _format_player_brief(add_pid, players_master, fc_values, ros_totals),
                "drop_player": _format_player_brief(d_pid, players_master, fc_values, ros_totals) if d_pid else None,
                "is_free_ir_add": d_pid is None,
                "ir_note": ir_note,
                "d_champ_pct": d_champ,
                "d_finals_pct": d_finals,
                "d_semis_pct": d_semis,
                "d_bye_pct": d_bye,
                "d_playoff_pct": d_po,
                "d_exp_wins": d_wins,
                "d_cur_wk_pts": d_cur_wk,
                "d_total_pts": meta["d_total_pts"],
                "d_po_pts": meta["d_po_pts"],
                "d_full_ppg": d_full_ppg,
                "weeks_started": meta["weeks_started"],
            }
        )

    ros_upgrades.sort(key=lambda item: item["rank_score"], reverse=True)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "team_id": target_rid,
        "team_name": my_team["team_name"],
        "manager_name": my_team["manager_name"],
        "current_week": cur_wk,
        "next_week": next_wk,
        "ir_alerts": ir_alerts,
        "open_ir_slots": open_ir,
        "current_matchup": current_matchup,
        "drop_candidates": drop_candidates,
        "recommended_drop": drop_candidates[0] if drop_candidates else None,
        "streamers_this_week": streamers_cur,
        "streamers_next_week": streamers_next,
        "ros_upgrades": ros_upgrades[:max_ros_moves],
        "fa_options": fa_data["all_fa_options"],
        "elapsed_ms": elapsed_ms,
    }


def evaluate_custom_add_drop(
    session: Dict[str, Any],
    my_roster_id: int,
    add_pid: str,
    drop_pid: Optional[str] = None,
) -> Dict[str, Any]:
    """Run exact 5,000-sim CRN evaluation for adding `add_pid` (and dropping `drop_pid` or Free IR Add)."""
    league_info = session["league_info"]
    players_master = session["players_master"]
    fc_values = session["fc_values"]
    ros_totals = session["ros_totals"]
    sim_ctx: SimulationContext = session["sim_ctx"]
    baseline_matrix: np.ndarray = session["baseline_team_matrix"]
    baseline_sim: Dict[str, Any] = session["baseline_sim"]

    teams_by_rid = {int(t["roster_id"]): t for t in league_info["teams"]}
    if my_roster_id not in teams_by_rid:
        raise ValueError(f"Roster ID {my_roster_id} not found.")
    add_pid = str(add_pid or "").strip()
    if not add_pid or add_pid not in players_master:
        raise ValueError("Please choose a valid player to add.")

    my_team = teams_by_rid[my_roster_id]
    my_idx = sim_ctx.roster_id_to_idx[my_roster_id]
    my_roster = list(my_team.get("players") or [])
    my_reserve = set(my_team.get("reserve") or [])

    if add_pid in my_roster:
        raise ValueError(f"{players_master[add_pid].get('full_name', add_pid)} is already on this roster.")

    drop_clean = str(drop_pid).strip() if drop_pid not in (None, "", "none", "null") else None
    ir_moved_pid: Optional[str] = None

    if drop_clean:
        if drop_clean not in my_roster:
            raise ValueError("Selected drop player is not on this team's roster.")
        new_roster = [p for p in my_roster if p != drop_clean] + [add_pid]
        new_res = my_reserve - {drop_clean}
    else:
        reserve_slots = int(league_info.get("reserve_slots") or 2)
        ir_alerts = _build_ir_alerts(
            my_team,
            players_master,
            reserve_slots,
            sim_ctx.effective_weekly_projections,
            sim_ctx.current_week,
        )
        open_ir = max(0, reserve_slots - len(my_reserve))
        if open_ir > 0:
            ir_moved_pid = next(
                (a["player_id"] for a in ir_alerts if a["type"] == "move_to_ir"),
                None,
            )
        new_roster = my_roster + [add_pid]
        new_res = my_reserve | ({ir_moved_pid} if ir_moved_pid else set())

    base_prof = session["baseline_profiles"][my_idx]
    post_prof = compute_team_weekly_profile(
        new_roster, new_res, sim_ctx, include_lineups=True
    )
    post_sim = fast_reevaluate_single_team(
        baseline_matrix,
        my_idx,
        post_prof["scores"],
        sim_ctx,
        track_weekly=True,
    )

    base_me = {t["team_idx"]: t for t in baseline_sim["teams"]}[my_idx]
    post_me = {t["team_idx"]: t for t in post_sim["teams"]}[my_idx]

    base_total, base_po, _ = _solve_roster_totals(my_roster, my_reserve, sim_ctx)
    post_total, post_po, _ = _solve_roster_totals(new_roster, new_res, sim_ctx)
    base_full_ppg = solve_full_strength_ppg(
        my_roster, ros_totals, players_master, sim_ctx.starter_slots, reserve_ids=my_reserve
    )
    post_full_ppg = solve_full_strength_ppg(
        new_roster, ros_totals, players_master, sim_ctx.starter_slots, reserve_ids=new_res
    )

    weekly = _build_weekly_rows_single_team(
        my_idx,
        add_pid,
        base_prof,
        post_prof,
        base_me,
        post_me,
        baseline_sim,
        post_sim,
        sim_ctx,
        teams_by_rid,
    )

    ir_note = ""
    if ir_moved_pid:
        ir_note = f"Places {(players_master.get(ir_moved_pid) or {}).get('full_name', ir_moved_pid)} into open IR slot."
    elif drop_clean is None:
        ir_note = "Evaluated as a Free IR / empty bench slot addition."

    return {
        "team_id": my_roster_id,
        "team_name": my_team["team_name"],
        "add_player": _format_player_brief(add_pid, players_master, fc_values, ros_totals),
        "drop_player": _format_player_brief(drop_clean, players_master, fc_values, ros_totals) if drop_clean else None,
        "is_free_ir_add": drop_clean is None,
        "ir_note": ir_note,
        "impact": {
            "base_playoff_pct": base_me["playoff_pct"],
            "post_playoff_pct": post_me["playoff_pct"],
            "d_playoff_pct": round(post_me["playoff_pct"] - base_me["playoff_pct"], 2),
            "base_bye_pct": base_me["bye_pct"],
            "post_bye_pct": post_me["bye_pct"],
            "d_bye_pct": round(post_me["bye_pct"] - base_me["bye_pct"], 2),
            "base_semis_pct": base_me["semis_pct"],
            "post_semis_pct": post_me["semis_pct"],
            "d_semis_pct": round(post_me["semis_pct"] - base_me["semis_pct"], 2),
            "base_finals_pct": base_me["finals_pct"],
            "post_finals_pct": post_me["finals_pct"],
            "d_finals_pct": round(post_me["finals_pct"] - base_me["finals_pct"], 2),
            "base_champ_pct": base_me["champ_pct"],
            "post_champ_pct": post_me["champ_pct"],
            "d_champ_pct": round(post_me["champ_pct"] - base_me["champ_pct"], 2),
            "base_exp_wins": base_me["exp_wins"],
            "post_exp_wins": post_me["exp_wins"],
            "d_exp_wins": round(post_me["exp_wins"] - base_me["exp_wins"], 2),
            "d_full_ppg": round(post_full_ppg - base_full_ppg, 2),
            "d_total_pts": round(post_total - base_total, 2),
            "d_po_pts": round(post_po - base_po, 2),
        },
        "weekly": weekly,
    }
