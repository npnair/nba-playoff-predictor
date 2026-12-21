import copy

import numpy as np
import pytest

from predictor.data_io import Injury, Move, load_all, validate
from predictor.model import (Settings, clinch_status, h2h_edges, injury_wins_lost, remaining_schedule,
                             schedule_adjustment, simulate, team_ratings)


@pytest.fixture(scope="module")
def data():
    return load_all()


def by_id(results):
    return {r["id"]: r for r in results}


def test_data_loads(data):
    teams, injuries, moves = data
    assert len(teams) == 30
    assert sum(t.conference == "West" for t in teams) == 15
    assert injuries and moves


def test_ratings_are_centered(data):
    teams, _, moves = data
    rating, sd, prior = team_ratings(teams, moves, Settings())
    assert abs(prior.mean()) < 1e-9
    assert np.all(sd > 0)


def test_exactly_sixteen_playoff_teams(data):
    teams, injuries, moves = data
    results = simulate(teams, injuries, moves, Settings(sims=400, seed=1))
    assert sum(r["playoffs"] for r in results) == pytest.approx(16)
    for conf in ("West", "East"):
        conf_rows = [r for r in results if r["conference"] == conf]
        assert sum(r["top6"] for r in conf_rows) == pytest.approx(6)
        assert sum(r["play_in"] for r in conf_rows) == pytest.approx(4)


def test_total_wins_close_to_league_total(data):
    teams, injuries, moves = data
    results = simulate(teams, injuries, moves, Settings(sims=400, seed=2))
    assert sum(r["proj_wins"] for r in results) == pytest.approx(1230, abs=15)


def test_injury_lowers_projection(data):
    teams, injuries, moves = data
    base = by_id(simulate(teams, injuries, moves, Settings(sims=1000, seed=3)))
    hurt = injuries + [Injury("BOS", "Test star", 8.0, 82)]
    worse = by_id(simulate(teams, hurt, moves, Settings(sims=1000, seed=3)))
    assert worse["BOS"]["proj_wins"] < base["BOS"]["proj_wins"] - 10


def test_offseason_move_raises_rating(data):
    teams, _, moves = data
    before, _, _ = team_ratings(teams, moves, Settings())
    after, _, _ = team_ratings(teams, moves + [Move("SAC", "+ Test star", 6.0)], Settings())
    sac = [t.id for t in teams].index("SAC")
    assert after[sac] > before[sac]


def test_season_results_take_over(data):
    teams, _, moves = data
    played = copy.deepcopy(teams)
    sac = next(t for t in played if t.id == "SAC")
    sac.w, sac.l, sac.point_diff = 60, 0, 15.0
    rating, _, prior = team_ratings(played, moves, Settings())
    sac_i = [t.id for t in played].index("SAC")
    # 60 games vs the preseason rating's games of evidence: the real margin should dominate
    k = Settings().evidence_games
    observed = 0.8 * 15.0 + 0.2 * (1.0 - 0.5) * 82 / 2.7   # mostly margin, a little record
    expected = (prior[sac_i] * k + observed * 60) / (k + 60)
    assert rating[sac_i] == pytest.approx(expected)
    assert rating[sac_i] > 8


def test_clinch_and_elimination(data):
    teams = copy.deepcopy(data[0])
    west = [t for t in teams if t.conference == "West"]
    for k, t in enumerate(west):
        t.w, t.l = (70 - 4 * k, 10 + 4 * k) if k < 6 else (20, 60)
    assert clinch_status(west[0], teams) == "clinched"
    assert clinch_status(west[-1], teams) == ""   # still mathematically alive for the play-in
    for t in west[:10]:
        t.w, t.l = 75, 5
    assert clinch_status(west[-1], teams) == "eliminated"


def test_validate_rejects_bad_record(data):
    teams = copy.deepcopy(data[0])
    teams[0].w = 83
    with pytest.raises(ValueError):
        validate(teams, [], [])


def test_games_already_missed_are_not_counted_twice(data):
    """A player out since opening night: his absence is already in the point diff, so the
    rating adds it back and only the remaining games he misses lower the team."""
    teams, _, moves = data
    played = copy.deepcopy(teams)
    sac = next(t for t in played if t.id == "SAC")
    sac.w, sac.l, sac.point_diff = 5, 5, -3.0
    i = [t.id for t in played].index("SAC")
    s = Settings()
    k = s.evidence_games

    star = Injury("SAC", "Test star", 4.0, 20, games_missed=10)
    healthy, _, prior = team_ratings(played, moves, s, [star])
    # Shorthanded margin over 10 games, plus 4 points a game added back for him
    from predictor.model import observed_margin
    assert healthy[i] == pytest.approx((prior[i] * k + (observed_margin(sac) + 4.0) * 10) / (k + 10))

    # Nothing missed yet: no add-back, same as before this change
    fresh = Injury("SAC", "Test star", 4.0, 20)
    plain, _, _ = team_ratings(played, moves, s)
    assert team_ratings(played, moves, s, [fresh])[0][i] == pytest.approx(plain[i])

    # Net wins lost shrink once the games he already missed are credited back
    assert injury_wins_lost(sac, [star], k) < injury_wins_lost(sac, [fresh], k)
    # A player who missed a long stretch but is back next game is a net gain
    assert injury_wins_lost(sac, [Injury("SAC", "Back now", 4.0, 0, games_missed=10)], k) < 0


def test_games_missed_column_is_optional(tmp_path):
    (tmp_path / "injuries.csv").write_text("team,player,impact,games_out\nSAC,Someone,1.0,5\n")
    from predictor.data_io import load_injuries
    assert load_injuries(tmp_path)[0].games_missed == 0


def test_record_earns_some_credit(data):
    """Two teams with the same margin: the one with the better record rates a little higher."""
    from predictor.model import RECORD_SHARE
    teams, _, moves = data
    played = copy.deepcopy(teams)
    a = next(t for t in played if t.id == "LAL")
    b = next(t for t in played if t.id == "SAC")
    a.w, a.l, a.point_diff = 11, 2, 4.0
    b.w, b.l, b.point_diff = 7, 6, 4.0
    ia, ib = [t.id for t in played].index("LAL"), [t.id for t in played].index("SAC")
    rating, _, prior = team_ratings(played, moves, Settings())
    gain_a = rating[ia] - prior[ia] * Settings().evidence_games / (Settings().evidence_games + 13)
    gain_b = rating[ib] - prior[ib] * Settings().evidence_games / (Settings().evidence_games + 13)
    assert gain_a > gain_b
    assert 0 < RECORD_SHARE < 0.5   # margin stays the main signal


def test_roster_rating_uses_player_stats(data):
    """Swapping a team's best player for a replacement-level one lowers its rating."""
    from predictor.data_io import load_players
    from predictor.model import ROSTER_SHARE, roster_ratings
    teams, injuries, moves = data
    players = load_players()
    base, _, _ = team_ratings(teams, moves, Settings(), injuries, players)
    i = [t.id for t in teams].index("OKC")
    star = max((p for p in players if p["team"] == "OKC"), key=lambda p: p["bpm"] * p["mpg"])
    worse = [dict(p, bpm=-2.0) if p is star else p for p in players]
    after, _, _ = team_ratings(teams, moves, Settings(), injuries, worse)
    assert after[i] < base[i]
    r = roster_ratings(teams, players)
    assert abs(r.mean()) < 1e-9 and 0 < ROSTER_SHARE < 0.5
    # No player data: same as before roster ratings existed
    assert roster_ratings(teams, []) is None


# ---------------------------------------------------------------- opponent strength and head-to-head
def two_team_games(teams, a, b, margins, start=1):
    return [{"date": f"2026-11-{start + k:02d}", "home": a, "away": b, "home_pts": 100 + m, "away_pts": 100}
            for k, m in enumerate(margins)]


def test_schedule_adjustment_credits_tougher_opponents(data):
    teams = data[0]
    ix = {t.id: i for i, t in enumerate(teams)}
    best = max(teams, key=lambda t: t.w / t.games_played)
    worst = min(teams, key=lambda t: t.w / t.games_played)
    pick = next(t for t in teams if t.id not in (best.id, worst.id))
    other = next(t for t in teams if t.id not in (best.id, worst.id, pick.id))
    games = two_team_games(teams, pick.id, best.id, [0, 0]) + two_team_games(teams, other.id, worst.id, [0, 0], 5)
    sos = schedule_adjustment(teams, games)
    assert sos[ix[pick.id]] > sos[ix[other.id]]        # faced the best record, the other faced the worst
    assert abs(sos[[ix[t] for t in (pick.id, other.id, best.id, worst.id)]].sum()) < 1e-9


def test_opponent_strength_moves_ratings_only_when_switched_on(data):
    teams, injuries, moves = data
    from predictor.data_io import load_games
    games = load_games()
    off = team_ratings(teams, moves, Settings(schedule_weight=0), injuries, None, games)[0]
    on = team_ratings(teams, moves, Settings(schedule_weight=1), injuries, None, games)[0]
    sos = schedule_adjustment(teams, games)
    assert np.corrcoef(on - off, sos)[0, 1] > 0.99      # harder schedule, higher rating


def test_head_to_head_edges_are_mirror_images_and_grow_with_meetings(data):
    ratings = {"A": 0.0, "B": 0.0}
    once = h2h_edges(ratings, two_team_games(None, "A", "B", [10]), 15, home_court=2.0)
    thrice = h2h_edges(ratings, two_team_games(None, "A", "B", [10, 10, 10]), 15, home_court=2.0)
    assert once[("A", "B")] == pytest.approx(-once[("B", "A")])
    assert 0 < once[("A", "B")] < thrice[("A", "B")]
    assert h2h_edges(ratings, two_team_games(None, "A", "B", [10]), 0) == {("A", "B"): 0.0, ("B", "A"): 0.0}


def test_simulation_plays_the_real_schedule(data):
    teams, injuries, moves = data
    from predictor.data_io import load_games
    games = load_games()
    sched = remaining_schedule(teams, games)
    assert sched is not None and len(sched) == sum(t.games_left for t in teams) // 2
    res = simulate(teams, injuries, moves, Settings(sims=300, seed=4), None, games)
    # Every scheduled game has exactly one winner, so total wins are exact, not just close
    assert sum(r["proj_wins"] for r in res) == pytest.approx(sum(t.w for t in teams) + len(sched), abs=0.5)


def test_simulation_falls_back_when_schedule_does_not_match(data):
    teams, injuries, moves = data
    from predictor.data_io import load_games
    games = [g for g in load_games() if g["home_pts"] is not None]   # no unplayed games
    assert remaining_schedule(teams, games) is None
    assert len(simulate(teams, injuries, moves, Settings(sims=100, seed=5), None, games)) == 30


def test_head_to_head_shifts_the_season_projection(data, monkeypatch):
    """The simulation applies a head-to-head edge to the remaining games between those two teams."""
    import predictor.model as model
    teams, injuries, moves = data
    from predictor.data_io import load_games
    games = load_games()
    nxt = next(g for g in sorted(games, key=lambda g: g["date"]) if g["home_pts"] is None)
    h, a = nxt["home"], nxt["away"]
    s = Settings(sims=3000, seed=6)
    monkeypatch.setattr(model, "h2h_edges", lambda *args, **kw: {})
    base = by_id(simulate(teams, injuries, moves, s, None, games))
    monkeypatch.setattr(model, "h2h_edges", lambda *args, **kw: {(h, a): 10.0, (a, h): -10.0})
    edged = by_id(simulate(teams, injuries, moves, s, None, games))
    assert edged[h]["proj_wins"] > base[h]["proj_wins"]
    assert edged[a]["proj_wins"] < base[a]["proj_wins"]
