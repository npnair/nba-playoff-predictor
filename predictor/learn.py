"""Tune the model's settings against the games it has already predicted.

Every played game is replayed in date order: the model rates each team using only the games before
that day, predicts the game, and is scored on the real result. That's done for every combination of
the settings below, and the combination whose win probabilities were closest to the real results
(lowest log loss) becomes the model's settings for the next day's standings, weekly picks and
bracket. The search is redone every morning, so the model keeps adjusting as the season goes on.

What it can learn:
  home_court       points the home team gets
  logistic_scale   how spread out single-game results are (sets how confident the picks are)
  last_share       how the preseason rating splits between last season and the win total line
  evidence_games   how many games the preseason rating counts for (how fast it trusts this season)
  form_half_life   how fast older games fade, so recent form counts more (0 = all games equal)
  schedule_weight  how much of the opponent-strength adjustment to apply (0 = off, 1 = full)
  h2h_games        how much two teams' earlier meetings count in their next game: the head-to-head
                   edge is shrunk by this many games of rating (0 = off, bigger = lighter)

The head-to-head weight is tuned after the other settings, on top of the best of them. Both start off
(the defaults) and are switched on only when the replay says they make the picks more accurate.

Why not just bump a team up after a miss? The season's point differential already moves every
team's rating after each game, so a separate "fix the miss" bonus would count that game twice.
Tuning the settings is what actually changes how the model reacts to what it got wrong.

The check is honest: `walk_forward` picks settings using only earlier days and grades them on the
next day, the same way they're used for real, and compares that with the fixed defaults.

Limits: the replay doesn't know which players were injured on each past date, and it uses today's
roster stats throughout.

    python -m predictor.learn              # print what it would learn
    python -m predictor.learn --write      # save data/learned.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

from .data_io import DATA_DIR, Team, load_all, load_games, load_players
from .model import (DEFAULTS, components, form_adjustment, game_result, observed_margin, roster_ratings,
                    roster_share, schedule_adjustment)

GRID = {
    "last_share": (0.5, 0.6, 0.75, 0.9),
    "evidence_games": (5, 7, 10, 14, 20, 25, 30),
    "home_court": (1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    "form_half_life": (0, 6, 10, 15, 20, 30),
    "logistic_scale": (6.0, 6.5, 7.0, 7.5, 8.0),
    "schedule_weight": (0.0, 0.5, 1.0),
}
H2H_GRID = (0, 15, 30)   # head-to-head shrinkage in games, tuned on top of the best GRID settings
MIN_GAMES = 100          # below this, keep the defaults: too few games to tell settings apart
CHECK_FROM_GAMES = 60    # the honest check starts once this many games are available to learn from
NUDGE = 0.003            # pull toward the defaults: stops one-week flukes from swinging the settings


def _played(games: list[dict]) -> list[dict]:
    return sorted((g for g in games if g["home_pts"] is not None and g["away_pts"] is not None),
                  key=lambda g: (g["date"], g["home"]))


def as_of(teams: list[Team], games: list[dict]) -> list[Team]:
    """Each team's record and average margin from these games only."""
    rec = {t.id: [0, 0, 0.0] for t in teams}
    for g in games:
        m = g["home_pts"] - g["away_pts"]
        for team, mm in ((g["home"], m), (g["away"], -m)):
            r = rec[team]
            r[0 if mm > 0 else 1] += 1
            r[2] += mm
    return [replace(t, w=rec[t.id][0], l=rec[t.id][1],
                    point_diff=rec[t.id][2] / max(1, rec[t.id][0] + rec[t.id][1])) for t in teams]


class Replay:
    """Everything the grid search needs, computed once: per game day, each team's record and
    observed margin as of that morning, for every half-life."""

    def __init__(self, teams, moves, players, games):
        self.teams, self.games = teams, _played(games)
        self.days = sorted({g["date"] for g in self.games})
        ix = {t.id: i for i, t in enumerate(teams)}
        day_ix = {d: k for k, d in enumerate(self.days)}
        self.g_day = np.array([day_ix[g["date"]] for g in self.games])
        self.g_home = np.array([ix[g["home"]] for g in self.games])
        self.g_away = np.array([ix[g["away"]] for g in self.games])
        self.g_margin = np.array([g["home_pts"] - g["away_pts"] for g in self.games], dtype=float)
        self.comp = components(teams, moves)
        self.roster = roster_ratings(teams, players)
        self.rs = roster_share(players) if self.roster is not None else 0.0

        D, n = len(self.days), len(teams)
        self.gp = np.zeros((D, n))
        self.obs = {h: np.zeros((D, n)) for h in GRID["form_half_life"]}
        self.sos = np.zeros((D, n))
        for k, d in enumerate(self.days):
            before = [g for g in self.games if g["date"] < d]
            snap = as_of(teams, before)
            self.gp[k] = [t.games_played for t in snap]
            base = np.array([observed_margin(t) for t in snap])
            for h in self.obs:
                self.obs[h][k] = base + np.where(self.gp[k] > 0, form_adjustment(snap, before, h), 0.0)
            self.sos[k] = np.where(self.gp[k] > 0, schedule_adjustment(snap, before), 0.0)

        # For each game, the same two teams' meetings on earlier days, from the home team's side
        self.g_result = np.array([game_result(m) for m in self.g_margin])
        self.meetings: list[list[tuple[int, int]]] = []
        for i in range(len(self.games)):
            pair = {self.g_home[i], self.g_away[i]}
            self.meetings.append([(j, 1 if self.g_home[j] == self.g_home[i] else -1) for j in range(i)
                                  if self.g_day[j] < self.g_day[i] and {self.g_home[j], self.g_away[j]} == pair])

    def ratings(self, last_share, evidence_games, form_half_life, schedule_weight=0.0) -> np.ndarray:
        """Day x team healthy ratings, the same math as model.team_ratings with no injuries."""
        raw = last_share * self.comp["last"] + (1 - last_share) * self.comp["line"]
        prior = raw - raw.mean()
        k, gp = evidence_games, self.gp
        r = (prior * k + (self.obs[form_half_life] + schedule_weight * self.sos) * gp) / (k + gp)
        if self.roster is not None:
            r = (1 - self.rs) * r + self.rs * self.roster
        return r

    def score_all(self):
        """For every setting combination: (names, per-game log loss, per-game pick right, per-game margin error)."""
        combos, losses, rights, errs = [], [], [], []
        hc = np.array(GRID["home_court"])[:, None]
        for ls, k, h, sw in itertools.product(GRID["last_share"], GRID["evidence_games"], GRID["form_half_life"],
                                              GRID["schedule_weight"]):
            r = self.ratings(ls, k, h, sw)
            gap = r[self.g_day, self.g_home] - r[self.g_day, self.g_away]
            margin = gap[None, :] + hc                                   # home court x game
            won = self.g_margin > 0
            err = (self.g_margin[None, :] - margin) ** 2
            right = (margin > 0) == won[None, :]
            for j, hca in enumerate(GRID["home_court"]):
                for sc in GRID["logistic_scale"]:
                    p = 1 / (1 + np.exp(-margin[j] / sc))
                    combos.append({"last_share": ls, "evidence_games": k, "home_court": hca,
                                   "form_half_life": h, "logistic_scale": sc, "schedule_weight": sw})
                    losses.append(-np.log(np.where(won, p, 1 - p)))
                    rights.append(right[j])
                    errs.append(err[j])
        return combos, np.array(losses), np.array(rights), np.array(errs)

    def score_h2h(self, c: dict, h2h_games: float):
        """Per-game (log loss, pick right, squared margin error) for settings `c` with the head-to-head
        edge added, using only meetings from earlier days. Same math as model.h2h_edge."""
        r = self.ratings(c["last_share"], c["evidence_games"], c["form_half_life"], c["schedule_weight"])
        gap = r[self.g_day, self.g_home] - r[self.g_day, self.g_away]
        hc = c["home_court"]
        edge = np.zeros(len(self.games))
        if h2h_games > 0:
            for i, meet in enumerate(self.meetings):
                if meet:
                    miss = sum(side * self.g_result[j] - (gap[i] + side * hc) for j, side in meet)
                    edge[i] = miss / (len(meet) + h2h_games)
        margin = gap + edge + hc
        won = self.g_margin > 0
        p = 1 / (1 + np.exp(-margin / c["logistic_scale"]))
        return -np.log(np.where(won, p, 1 - p)), (margin > 0) == won, (self.g_margin - margin) ** 2


def nudge(c: dict) -> float:
    """Distance from the defaults, so a near-tie keeps the familiar setting."""
    d = DEFAULTS
    return NUDGE * ((c["last_share"] - d["last_share"]) ** 2 / 0.0625
                    + np.log(c["evidence_games"] / d["evidence_games"]) ** 2
                    + (c["home_court"] - d["home_court"]) ** 2
                    + (c["form_half_life"] != d["form_half_life"]) * 0.5
                    + (c["logistic_scale"] - d["logistic_scale"]) ** 2 / 4
                    + (c["schedule_weight"] - d["schedule_weight"]) ** 2)


def nudge_h2h(h2h_games: float) -> float:
    return NUDGE * 0.5 * (h2h_games != DEFAULTS["h2h_games"])


def learn(teams, moves, players, games) -> dict:
    rp = Replay(teams, moves, players, games)
    n = len(rp.games)
    combos, loss, right, err = rp.score_all()
    pen = np.array([nudge(c) for c in combos])
    default_i = next(i for i, c in enumerate(combos) if all(c[k] == DEFAULTS[k] for k in GRID))
    default_h = DEFAULTS["h2h_games"]
    cache: dict = {}

    def scored(ci: int, h: float):
        if (ci, h) not in cache:
            cache[(ci, h)] = rp.score_h2h(combos[ci], h)
        return cache[(ci, h)]

    def pick(mask) -> int:
        return int(np.argmin(loss[:, mask].mean(axis=1) + pen)) if mask.any() else default_i

    def pick_h2h(ci: int, mask) -> float:
        if not mask.any():
            return default_h
        return min(H2H_GRID, key=lambda h: float(scored(ci, h)[0][mask].mean()) + nudge_h2h(h))

    everything = np.ones(n, bool)
    best = pick(everything) if n >= MIN_GAMES else default_i
    best_h = pick_h2h(best, everything) if n >= MIN_GAMES else default_h

    # The honest check: each day, settings tuned on earlier days only, graded on that day.
    chosen = [(default_i, default_h)] * n
    for k in range(len(rp.days)):
        train = rp.g_day < k
        if train.sum() >= CHECK_FROM_GAMES:
            ci = pick(train)
            choice = (ci, pick_h2h(ci, train))
            for i in np.flatnonzero(rp.g_day == k):
                chosen[i] = choice
    first = next((i for i in range(n) if (rp.g_day < rp.g_day[i]).sum() >= CHECK_FROM_GAMES), n)

    def summary(choice) -> dict:
        g = list(range(first, n))
        if not g:
            return {"right": 0, "games": 0, "pct": None, "margin_off": None, "log_loss": None}
        L = np.array([scored(*choice[i])[0][i] for i in g])
        R = np.array([scored(*choice[i])[1][i] for i in g])
        E = np.array([scored(*choice[i])[2][i] for i in g])
        return {"right": int(R.sum()), "games": len(g), "pct": round(float(R.mean()), 4),
                "margin_off": round(float(np.sqrt(E.mean())), 2), "log_loss": round(float(L.mean()), 4)}

    return {
        "updated": date.today().isoformat(),
        "games": n,
        "settings": {**combos[best], "h2h_games": best_h},
        "defaults": dict(DEFAULTS),
        "check": {"since": rp.games[first]["date"] if first < n else None,
                  "learned": summary(chosen), "fixed": summary([(default_i, default_h)] * n)},
    }


def describe(result: dict) -> str:
    s, d, c = result["settings"], result["defaults"], result["check"]
    lines = [f"Learned from {result['games']} games:"]
    names = {"home_court": "Home court (pts)", "logistic_scale": "Game spread", "last_share": "Last season share",
             "evidence_games": "Preseason counts for (games)", "form_half_life": "Recent-form half-life (games)",
             "schedule_weight": "Opponent strength (0-1)", "h2h_games": "Head-to-head shrink (games)"}
    for k, label in names.items():
        lines.append(f"  {label:<31}{d[k]:>6} -> {s[k]}")
    if c["learned"]["games"]:
        L, F = c["learned"], c["fixed"]
        lines.append(f"Check on {L['games']} games since {c['since']} (tuned only on earlier games):")
        lines.append(f"  learning: {L['right']}-{L['games'] - L['right']} ({L['pct']:.1%}), margin off {L['margin_off']}")
        lines.append(f"  fixed:    {F['right']}-{F['games'] - F['right']} ({F['pct']:.1%}), margin off {F['margin_off']}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true", help="save the result to data/learned.json")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args()
    teams, _, moves = load_all(args.data_dir)
    result = learn(teams, moves, load_players(args.data_dir), load_games(args.data_dir))
    print(describe(result))
    if args.write:
        path = args.data_dir / "learned.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
