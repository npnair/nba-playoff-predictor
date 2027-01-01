# Playoff Line 2027

A Monte Carlo model that predicts the 2026–27 NBA playoff picture: which six teams in each conference finish 1 through 6 and go straight to the playoffs, and which four land in seeds 7 through 10 for the play-in tournament.

It runs two ways from the same data:

- **Python command line** (`python -m predictor`) for repeatable runs and CSV output
- **Interactive web page** in `docs/` that you can host free on GitHub Pages, with sliders, editable injuries and roster moves, and live re-simulation in the browser
- **Playoff bracket** tab that predicts every series, its winner and its length, from the same simulation

```
WESTERN CONFERENCE
 #  Team                        Rec    Rtg  Moves   Inj  ProjW   Top6  PlayIn  Playoffs
 1  San Antonio Spurs           0-0   +5.9   +1.0     -   56.5    95%      5%       98%
 2  Oklahoma City Thunder       0-0   +6.1   -0.8  -0.8   56.4    94%      5%       98%
 3  Denver Nuggets              0-0   +2.6   +0.0  -0.2   48.1    74%     21%       86%
 ...
```

## How the model works

1. **Preseason rating.** Every team gets a rating in points of margin per game versus league average, blended from three inputs (default weights in brackets):
   - **Last season (75%)**: 2025–26 net rating, regressed 30% toward average, plus an adjustment for each offseason move (`data/moves.csv`). The moves table is what makes last season's number describe this season's roster.
   - **Preseason win total (25%)**: the betting line, converted at 2.7 wins per point of margin. Lines are scaled so the league totals exactly 1,230 wins.
   - **Preseason games (0%, off by default)**: exhibition record, smoothed with a 3–3 ghost record because four or five preseason games say very little.
2. **In-season blend.** Once games are played, each team's actual results are mixed in: 80% point differential and 20% win-loss record (turned into points), so a team that keeps closing out tight games gets a little credit without letting early-season luck take over. The preseason rating counts as a number of games of evidence that the model tunes itself (7 to start; see "Learning from its own picks"). On the web page this is the "How much this season counts" slider: sliding right lowers that number, so this season's games count for more. With 16 games played (Nov 21) and the learned setting of 20 games, that works out to about 36% games so far, 20% roster, 33% last season and 11% win total, and the games-so-far share keeps growing through the season. Results can also be adjusted for opponent strength: each opponent counts at its record turned into points, and a team whose opponents so far had better records than average gets credit for the tougher schedule (an easy schedule costs it). How much of that adjustment applies is a learned setting, from off to full.
3. **Current roster.** 20% of each team's rating comes from its roster today: the top 10 players by minutes, weighted by minutes and rated on Box Plus/Minus (this season blended with last). Trades, signings and players' form show up right away. Rosters and player stats refresh every morning.
4. **Injuries, game by game.** Each injury has an impact (net rating points) and a number of games out. In every simulated season the team plays weaker for exactly those games. Opponents' injuries count too. Each injury also records the games the player has already missed. His absence is already in the team's point differential, so the model adds those games back before blending, which keeps the rating on a healthy-roster footing and stops an injury from being counted twice.
5. **Simulate.** Each remaining game is played on the real schedule, with home court for the host worth the learned number of points (2.5 to start), and a logistic curve turns the rating gap into a win probability. When two teams have already met, they carry a head-to-head edge: in each earlier game, how much better one did than the ratings expected (mostly the margin, plus about 3 points for the win), summed and divided by the number of games plus a learned shrink. So beating a team three times counts for more than beating it once. If the schedule file doesn't match the standings, opponents are drawn at random instead. Each simulated season also draws a random shock to every team's rating, sized by how uncertain that rating still is.
6. **Seed and play in.** Teams are ranked by wins in each conference. Seeds 7 vs 8 and 9 vs 10 play, then the 7/8 loser hosts the 9/10 winner for the final playoff spot.

### Learning from its own picks

Every morning, before the day's predictions are saved, `predictor/learn.py` retunes the model on the games played so far. It replays the season in date order: on each game day it rates every team using only the games before that day, predicts that day's games, and scores the predictions against the real results. It does this for every combination of six settings, then tunes the head-to-head shrink on top of the best of them, and keeps the one whose win probabilities matched the results best (lowest log loss). The result is saved to `data/learned.json` and used by the standings, the weekly picks and the bracket, in Python and on the web page.

| Setting | What it controls | Allowed values |
|---|---|---|
| Home court | points the home team gets | 1.0 to 3.5 |
| Preseason worth | how many games the preseason rating counts for, so how fast this season takes over | 5 to 30 games |
| Last season / win total | how the preseason rating is split | 50/50 to 90/10 |
| Recent form | how fast old games fade (a game N games back counts half) | off, or 6 to 30 games |
| Upset room | how spread out game results are, which sets how confident the picks are | 6.0 to 8.0 |
| Opponent strength | how much of the strength-of-schedule adjustment applies | off, half or full |
| Head-to-head | how much earlier meetings shift a matchup: the edge is shrunk by this many games of rating | off, 15 or 30 games |

Why tune settings rather than bump a team up after a miss? The season's point differential already moves every team's rating after each game, so a separate "fix the miss" bonus would count the same game twice. Tuning is what changes *how* the model reacts to its mistakes. Three guardrails keep it from chasing noise: the allowed ranges above (widening them made the out-of-sample results worse), a small pull toward the starting values, and no learning at all until 100 games have been played.

The page reports a fair test: each day, settings tuned only on earlier games, graded on that day's games, next to what the original fixed settings would have done. Through Nov 21 (173 games tested), learning went 121–52 (69.9%) against 120–53 (69.4%) for the fixed settings, and missed the margin by 14.3 points against 14.4. That's a small edge, as expected this early; single NBA games are noisy. Run `python -m predictor.learn` to see the current numbers.

The replay doesn't know who was injured on each past date and uses today's player stats throughout, so it judges settings on slightly less information than the live model has.

The output for each team is projected wins, the chance of a top 6 seed, the chance of landing in the play-in, and the overall chance of making the playoffs (top 6 or winning the play-in). Teams that have mathematically locked up a top 6 seed are marked clinched, and teams that can no longer reach the top 10 are marked eliminated (tiebreakers ignored).

## Playoff bracket

The second tab on the site fills out the full playoff bracket, play-in through the Finals. A series pick isn't simply the higher seed. Each matchup's expected margin (points per game on a neutral court) blends two estimates and adds the head-to-head edge:

| Factor | Weight | What it measures |
|---|---|---|
| Team strength | 70% | Each team's rating from the standings model, after injuries that last into the playoffs |
| Starting five | 30% | Each side's best lineup by Box Plus/Minus (adjusted for past playoff form) from its top 8 healthy players by minutes, filling PG to C with each player within one position of his slot, then compared slot by slot and counted at 36 playoff minutes. Players out for the playoffs are left out |
| Head-to-head | added on top | The same head-to-head edge the regular season uses: how much better than expected each team did in their games this season, wins included, with more meetings counting for more. Off when the daily tuning finds it doesn't help |

The combined edge sets every game's win probability, with 2.5 points of home court in the 2-2-1-1-1 format. Playing out every possible best-of-seven gives the chance of each result (4-0 through 0-4); the bracket shows the favorite and their most likely number of games. Clicking any series shows the factor breakdown, all eight outcomes, the position-by-position matchups and the season's games between the two teams.

Player numbers blend this season with last season (this season counts half once a player has 10 games) and are shrunk toward replacement level by minutes played, so a hot first week doesn't swing a lineup.

### Playoff form

Some players raise their level in the playoffs and some fade, so each starter's BPM is adjusted by how he has played in his last five postseasons compared with the regular season (`data/playoff_history.csv`, built by `predictor/playoff_history.py`):

1. For each postseason, take his playoff BPM minus his regular season BPM that year.
2. Playoff defenses are tougher, so almost everyone dips. Subtract that season's average dip (weighted by minutes), which leaves how much better or worse than a typical player he did.
3. Combine the seasons, weighted by playoff minutes, with each older postseason counting 80% as much as the one after it.
4. Shrink toward zero, because playoff samples are small and noisy. A player keeps half his raw number at 1,500 weighted playoff minutes (about three deep runs), and the adjustment is capped at ±2.5.

Players with no playoff history, like rookies, get no adjustment. On the site, the position-by-position table shows each player's playoff-adjusted BPM with a ▲ or ▼ for his playoff form. Past postseasons never change, so the daily pipeline fetches them once (about 10 extra requests). Delete the file to refetch it. Seeds come from the standings simulation, and the browser recomputes the bracket whenever the inputs change. `predictor/playoffs.py` and `docs/js/playoffs.js` implement the same model, and a test checks that they produce identical brackets.

```bash
python -m predictor --bracket   # print the predicted bracket in the terminal
```

## Quick start

```bash
git clone https://github.com/<your-username>/nba-playoff-predictor.git
cd nba-playoff-predictor
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m predictor                         # 5,000 simulated seasons
python -m predictor --sims 10000 --seed 42  # repeatable run
python -m predictor --weights 40 50 10      # lean more on last season
python -m predictor --out output/projections.csv
pytest                                      # run the tests
```

Open the web version locally by double-clicking `docs/index.html`, or serve it with `python -m http.server -d docs`.

### Publish the web page with GitHub Pages

1. Push the repo to GitHub.
2. Go to **Settings → Pages**.
3. Under **Build and deployment**, pick **Deploy from a branch**, branch `main`, folder `/docs`, and save.
4. The page appears at `https://<your-username>.github.io/nba-playoff-predictor/` after a minute or two.

## Automatic daily updates

A scheduled GitHub Actions workflow (`.github/workflows/update-standings.yml`) keeps the standings current with no manual work:

```
ESPN standings feed ──► validate ──► data/standings.csv ──► run model (10,000 seasons) ──► docs/js/data.js
                                                                    │                       results/projections.csv
                                                                    └──────────────────────► results/history.csv
```

1. **Extract.** Every morning at about 4 AM Pacific, `scripts/update_standings.py` pulls the league standings from ESPN's public JSON feed (no API key needed).
2. **Validate.** The feed is unofficial, so the run stops without writing anything if any team is missing or unrecognized, a record is impossible, league wins and losses don't balance, a point differential is implausible, or a team's record went backwards since the last run.
3. **Transform and load.** ESPN team codes are mapped to the project's (for example `GS` to `GSW`), point differential per game is computed from points for and against, and `data/standings.csv` is rewritten.
   The same run refreshes the bracket's inputs from Basketball-Reference (about 38 requests, paced to its limit of 20 a minute): every game's result (`data/games.csv`), each team's current roster, and player minutes and Box Plus/Minus (`data/players.csv`). If any of these fail, the last good file is kept and the standings update still goes through.
4. **Learn.** `python -m predictor.learn --write` retunes the model's settings on every game played so far (see "Learning from its own picks" above).
5. **Model and publish.** The model reruns with a date-based seed so results are reproducible. The web page's data, the latest projections and a running history of every team's odds are refreshed, the tests run on the new data, and the changes are committed.

If there were no games since the last run, nothing is committed. If the feed fails validation, the run shows a red X in the Actions tab and the last good data stays in place. You can also start a run by hand from **Actions → update standings → Run workflow**.

`results/game_predictions.csv` holds a predicted score for every game, saved each morning before tipoff for the next seven days (`python -m predictor.weekly --save ...`). A game's row stops changing once its day arrives, so the "This week" tab can grade it fairly against the final score and keep a season-long record of the model's picks.

`results/history.csv` has one row per team per day (projected wins, average seed, and the chance of a top 6 seed, play-in and playoffs), which makes it easy to chart how each team's odds moved over the season.

## Updating by hand

Injuries and roster moves need judgment, so they are not automated. All inputs are plain CSV files in `data/`:

| File | What it holds | How often to update |
|---|---|---|
| `standings.csv` | 2026–27 W, L and average point differential per game | Automatic, daily |
| `injuries.csv` | Player, impact in points, games still out, games missed so far (team games played minus his games played) | Weekly, as players return or get hurt |
| `moves.csv` | Offseason and in-season roster changes with impact in points | After trades |
| `teams.csv` | Names, conferences, win totals, 2025–26 record and net rating, preseason record | Once per season |
| `games.csv`, `players.csv` | Game results and rostered players' stats for the bracket | Automatic, daily |
| `playoff_history.csv` | Each player's playoff form from the last five postseasons | Automatic, fetched once |

After editing a CSV, rebuild the web page's data so both versions agree:

```bash
python scripts/build_web_data.py --as-of "Nov 2, 2026"
```

You can also update standings in the browser (paste them into the Team stats panel) and use **Export standings CSV** to download a file that drops straight into `data/standings.csv`.

## Project structure

```
nba-playoff-predictor/
├── data/                    CSV inputs, the single source of truth, plus learned.json (tuned settings)
├── predictor/
│   ├── data_io.py           load and validate the CSVs
│   ├── model.py             ratings, injuries, season simulation, play-in, clinch logic
│   ├── learn.py             retunes the model's settings each day by replaying the season's games
│   ├── standings_source.py  fetch and validate the ESPN standings feed
│   ├── playoffs.py          bracket model: starting fives, head-to-head, best-of-seven odds
│   ├── playoff_history.py   each player's playoff form compared with the regular season
│   ├── bref.py              Basketball-Reference schedule, player stats and roster pages
│   └── __main__.py          command line interface
├── scripts/
│   ├── update_standings.py  the daily pipeline: fetch, validate, write, rerun model
│   └── build_web_data.py    writes docs/js/data.js from the CSVs
├── results/                 projections.csv (latest run), history.csv (every run) and game_predictions.csv
│                            (each game's pre-tipoff prediction), written by the pipeline
├── docs/                    the web app (GitHub Pages serves this folder)
│   ├── index.html
│   ├── css/styles.css
│   └── js/                  data.js (generated), model.js and playoffs.js (same models as Python), app.js and bracket.js (UI)
├── tests/                   model tests and feed parsing/validation tests
└── .github/workflows/
    ├── tests.yml            runs on every push
    └── update-standings.yml runs every morning
```

`predictor/model.py` and `docs/js/model.js` implement the same model. If you change one, change the other.

## Data sources

- 2025–26 records and net ratings: [Basketball Reference](https://www.basketball-reference.com/leagues/NBA_2026_ratings.html)
- 2026–27 win totals: DraftKings lines as published by [Sports Illustrated](https://www.si.com/betting/nba-win-total-predictions-for-every-team-in-2026-27-season-thunder-spurs-only-teams-projected-to-win-60-games) on Oct 15, 2026
- 2026 preseason records: [RealGM](https://basketball.realgm.com/nba/preseason/standings)
- Injury statuses: [ESPN](https://www.espn.com/nba/injuries), Dec 28, 2026
- 2026–27 standings (updated daily): ESPN's public standings feed, which is unofficial and may change without notice

The impact values for injuries and roster moves are judgment-based estimates, not measured stats. They are meant to be edited.

## Limitations

- Back-to-backs and travel are not modeled.
- Ties in the standings are broken randomly instead of with the NBA's tiebreaker rules.
- The win total lines already price in injuries known before mid-October, so long absences are counted partly twice. Impacts are kept moderate to offset this.
- Player impact values are estimates. A player-level metric such as EPM or RAPTOR would make them more precise.

## Ideas for next steps

- Chart `results/history.csv` on the web page to show how each team's odds moved over the season
- Use the real 2026–27 schedule, including home and away and rest days
- Replace hand-set injury impacts with a player value metric
- Track projections over time to show how each team's odds moved

## License

MIT. Not affiliated with the NBA. For analysis and fun, not betting advice.
