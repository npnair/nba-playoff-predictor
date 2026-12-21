"""The web page's bracket model (docs/js/playoffs.js) must match predictor/playoffs.py exactly."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from predictor.data_io import Injury
from predictor.playoffs import Context, full_bracket, out_for_playoffs

ROOT = Path(__file__).resolve().parent.parent
# The web page gets the learned settings from data.js; hand the same ones to node.
LEARNED = (ROOT / "data" / "learned.json").read_text() if (ROOT / "data" / "learned.json").exists() else "{}"
PRELUDE = f"globalThis.PL_DATA = {{ learned: {LEARNED} }};"
WEST = [f"W{i}" for i in range(10)]
EAST = [f"E{i}" for i in range(10)]


def fixture():
    teams = WEST + EAST
    ratings = {t: round(7 - (i % 10) * 1.3 + (0.4 if t[0] == "E" else 0), 2) for i, t in enumerate(teams)}
    positions = ["PG", "SG", "SF", "PF", "C", "SG-PG", "F", "C", "G"]
    players = [{"team": t, "bref_id": f"{t}p{k}", "player": f"Player {t} {k}", "pos": positions[k],
                "mpg": 36 - 3 * k, "bpm": round(((i * 7 + k * 3) % 11) - 4.5, 2), "minutes": 900,
                "po_adj": round(((i * 5 + k) % 7 - 3) * 0.6, 2) if k % 3 else 0.0}
               for i, t in enumerate(teams) for k in range(9)]
    games = [{"date": f"2026-11-{d:02d}", "home": teams[d % 20], "away": teams[(d * 3 + 1) % 20],
              "home_pts": 100 + d % 17, "away_pts": 98 + (d * 5) % 23} for d in range(1, 29)
             if teams[d % 20] != teams[(d * 3 + 1) % 20]]
    games.append({"date": "2027-03-01", "home": "W0", "away": "W1", "home_pts": None, "away_pts": None})
    injuries = [Injury("W0", "Player W0 0 (knee, season)", 1.0, 82), Injury("E3", "Player E3 1 (ankle)", 1.0, 5)]
    wins = {t: 50 - (i % 10) for i, t in enumerate(teams)}
    return ratings, players, games, injuries, wins


def summarize(b):
    def s(x):
        return [x["winner"], x["loser"], x.get("games"), round(x["prob"], 9), round(x["margin"], 9)]
    out = {"finals": s(b["finals"])}
    for conf in ("West", "East"):
        c = b[conf]
        out[conf] = {"play_in": [s(g) for g in (c["play_in"] if "play_in" in c else c["playIn"])],
                     "r1": [s(x) for x in c["r1"]], "r2": [s(x) for x in c["r2"]], "final": s(c["final"])}
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("h2h_games", [0, 15])
def test_js_and_python_brackets_match(h2h_games, monkeypatch):
    import predictor.playoffs as playoffs
    monkeypatch.setattr(playoffs, "H2H_GAMES", float(h2h_games))
    learned = json.loads(LEARNED)
    learned.setdefault("settings", {})["h2h_games"] = h2h_games
    prelude = f"globalThis.PL_DATA = {{ learned: {json.dumps(learned)} }};"
    ratings, players, games, injuries, wins = fixture()
    left = {t: 60 for t in ratings}
    py = summarize(full_bracket(Context(ratings, players, games, out_for_playoffs(players, injuries, left)), WEST, EAST, wins))

    payload = json.dumps({"ratings": ratings, "players": players, "games": games, "wins": wins, "left": left,
                          "injuries": [{"team": j.team, "player": j.player, "games_out": j.games_out} for j in injuries],
                          "west": WEST, "east": EAST})
    script = prelude + f"""
      require({json.dumps(str(ROOT / 'docs/js/playoffs.js'))});
      const P = globalThis.PL_PLAYOFFS, d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      const ctx = P.makeContext(d.ratings, d.players, d.games, P.outForPlayoffs(d.players, d.injuries, d.left));
      const b = P.fullBracket(ctx, d.west, d.east, d.wins);
      const r = (x) => Math.round(x * 1e9) / 1e9;
      const s = (x) => [x.winner, x.loser, x.kind === 'series' ? x.games : null, r(x.prob), r(x.margin)];
      const out = {{ finals: s(b.finals) }};
      for (const c of ['West', 'East']) out[c] = {{ play_in: b[c].playIn.map(s), r1: b[c].r1.map(s), r2: b[c].r2.map(s), final: s(b[c].final) }};
      console.log(JSON.stringify(out));
    """
    result = subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, check=True)
    js = json.loads(result.stdout)
    assert js == json.loads(json.dumps(py))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_and_python_ratings_match_with_injuries():
    """docs/js/model.js ratings and injury wins must match predictor/model.py."""
    from dataclasses import asdict

    from predictor.data_io import load_all, load_players
    from predictor.model import Settings, injury_wins_lost, roster_share, team_ratings

    from predictor.data_io import load_games

    teams, injuries, moves = load_all()
    players, games = load_players(), load_games()
    s = Settings(form_half_life=8, schedule_weight=1.0)   # exercise recent form and opponent strength too
    py_r = team_ratings(teams, moves, s, injuries, players, games)[0]
    py_inj = [injury_wins_lost(t, injuries, s.evidence_games, roster_share(players)) for t in teams]
    payload = json.dumps({"teams": [asdict(t) for t in teams], "injuries": [asdict(j) for j in injuries],
                          "moves": [asdict(m) for m in moves], "k": s.evidence_games, "players": players,
                          "games": games,
                          "s": {"weightLast": s.weight_last, "weightLine": s.weight_line, "formHalfLife": s.form_half_life,
                                "scheduleWeight": s.schedule_weight,
                                "weightPreseason": s.weight_preseason, "evidenceGames": s.evidence_games}})
    script = PRELUDE + f"""
      require({json.dumps(str(ROOT / 'docs/js/model.js'))});
      const M = globalThis.PL_MODEL, d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      console.log(JSON.stringify({{
        r: M.ratings(d.teams, d.moves, d.s, d.injuries, d.players, d.games).map((x) => x.rating),
        inj: d.teams.map((t) => M.injuryWinsLost(t, d.injuries, d.k, M.rosterShare(d.players))),
      }}));
    """
    js = json.loads(subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, check=True).stdout)
    assert js["r"] == pytest.approx(list(py_r), abs=1e-9)
    assert js["inj"] == pytest.approx(py_inj, abs=1e-9)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_and_python_week_predictions_match():
    """docs/js/model.js predictGames must match predictor/weekly.py on the real schedule."""
    from predictor.data_io import load_games
    from predictor.weekly import model_inputs, next_game_day, predict_games

    games = load_games()
    start = next_game_day(games)
    if not start:
        pytest.skip("no games left")
    ratings, pen = model_inputs()
    py = predict_games(ratings, pen, games, start)
    payload = json.dumps({"ratings": ratings, "pen": pen, "games": games, "start": start})
    script = PRELUDE + f"""
      require({json.dumps(str(ROOT / 'docs/js/model.js'))});
      const M = globalThis.PL_MODEL, d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      console.log(JSON.stringify({{ start: M.nextGameDay(d.games), preds: M.predictGames(d.ratings, d.pen, d.games, d.start) }}));
    """
    js = json.loads(subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, check=True).stdout)
    assert js["start"] == start
    keys = ["date", "home", "away", "pred_home", "pred_away", "home_win_prob"]
    assert [{k: g[k] for k in keys} for g in js["preds"]] == [{k: g[k] for k in keys} for g in py]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_js_and_python_schedule_and_head_to_head_match():
    """Opponent strength, head-to-head edges, the remaining schedule and week picks with head-to-head
    switched on must match between docs/js/model.js and the Python model."""
    from predictor.data_io import load_all, load_games
    from predictor.model import h2h_edges, remaining_schedule, schedule_adjustment
    from predictor.weekly import model_inputs, next_game_day, predict_games
    from dataclasses import asdict

    teams, _, _ = load_all()
    games = load_games()
    ratings, pen = model_inputs()
    start = next_game_day(games)
    py = {"sos": list(schedule_adjustment(teams, games)),
          "edges": {f"{a}|{b}": e for (a, b), e in h2h_edges(ratings, games, 15).items()},
          "sched": [list(x) for x in remaining_schedule(teams, games)],
          "preds": [[p["home"], p["away"], p["pred_home"], p["pred_away"], p["home_win_prob"]]
                    for p in (predict_games(ratings, pen, games, start, h2h_games=15) if start else [])]}
    payload = json.dumps({"teams": [asdict(t) for t in teams], "games": games, "ratings": ratings, "pen": pen,
                          "start": start})
    script = PRELUDE + f"""
      require({json.dumps(str(ROOT / 'docs/js/model.js'))});
      const M = globalThis.PL_MODEL, d = JSON.parse(require('fs').readFileSync(0, 'utf8'));
      const preds = d.start ? M.predictGames(d.ratings, d.pen, d.games, d.start, 7, 15) : [];
      console.log(JSON.stringify({{ sos: M.scheduleAdjustment(d.teams, d.games), edges: M.h2hEdges(d.ratings, d.games, 15),
        sched: M.remainingSchedule(d.teams, d.games),
        preds: preds.map((p) => [p.home, p.away, p.pred_home, p.pred_away, p.home_win_prob]) }}));
    """
    js = json.loads(subprocess.run(["node", "-e", script], input=payload, capture_output=True, text=True, check=True).stdout)
    assert js["sos"] == pytest.approx(py["sos"], abs=1e-9)
    assert js["edges"].keys() == py["edges"].keys() and any(abs(v) > 0.1 for v in py["edges"].values())
    assert [js["edges"][k] for k in py["edges"]] == pytest.approx(list(py["edges"].values()), abs=1e-9)
    assert js["sched"] == py["sched"]
    assert js["preds"] == py["preds"]
