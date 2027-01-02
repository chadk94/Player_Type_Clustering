# NBA player archetypes — 2026–27 preseason

This update uses the user's 2026-10-18 minutes workbook and the repository's saved
2025–26 feature profiles to produce **provisional 2026–27 assignments**. No observed
2026–27 statistics are claimed. The source season remains explicit in every profile.

## Live player-stat projections

The deployed app now opens **Player vs Opponent**, with the original roster
available in a separate **Archetypes** tab. Live regular-season records and player
summaries refresh every five minutes while the page is open; a manual refresh button
clears the caches. Public ESPN endpoints provide the data because the official NBA
Stats/CDN requests tested from this environment were blocked or timed out.

The user selected this minutes policy: **workbook minutes for games 1–3 of each
team, then current-season average minutes from game 4 onward**. A team’s completed
regular-season wins plus losses drives the boundary, independently for each team.
The player’s season MPG divides minutes by appearances, excluding DNPs; the team
count is not the denominator. A reserve explicitly assigned **zero workbook
minutes** keeps that known zero when no season appearances are matched, including
after the opening window. A matched season average, approved game minutes or
manual player adjustment supersedes that zero. Positive or unknown saved minutes
without matched appearances still remain unavailable; the app does not assume an
injured or unmatched rotation player is out. Team warnings name those unresolved
players and request approved game minutes. Known zero-minute reserves cannot
blank otherwise complete team totals.

Per-game stat estimates use full 2025–26 regular-season per-minute rates multiplied by
the selected minutes. These stay on the prior through team game 4. From game 5, current-season
per-minute rates receive weight `current minutes / (current minutes + effective prior minutes)`.
For STL/BLK, the starting prior is 1,000 minutes when the player logged at least 500 actual
minutes last season, otherwise 200; other stat rates start at 200. Priors stay intact
through eight player appearances, then taper linearly to zero at 20 appearances.
Usable player rates are therefore 100% current-season after 20 appearances; missed
team games do not advance the cutoff. Career 3P% retains its separate 200-attempt
prior and minimum 50% career weight. This is separate from
the user’s three-game minutes rule. Players without a prior profile use verified
current-season rates from their first appearance; a manual archetype alone cannot
create individual observed rates. Counts, minutes sources, statistical baselines and missing-data
statuses are shown per player. Retained reserve zeroes are labeled “Saved zero minutes.”

Selecting a player team defaults the opponent to its next verified regular-season fixture from the ESPN team schedule, retaining a current matchup until one hour after scheduled tip-off (the same window as Team Projections). Completed, postponed, canceled and wrong-season games are excluded. The opponent dropdown remains editable; changing players, minutes or sportsbook preserves a manual opponent choice, while choosing another team loads that team’s current/next opponent. If no fixture can be verified, the opponent starts blank for manual selection.

Automatic selections follow the schedule whenever the page reruns or you refresh live data; they are tracked separately from manual choices. **Use next opponent** (or clearing the dropdown) restores automatic selection. Only the schedule response is cached for five minutes, so an expired game cannot remain the automatic default just because it was cached. A recovered schedule fills an empty automatic selection. This does not add automatic page reloads or enable in-game sportsbook prices; retained matchups remain pregame model previews.

Sportsbook events must match the scheduled teams, home/away orientation and tip within 30 minutes. This shared window covers feed discrepancies such as BOS–DEN on November 18, 2026 (ESPN 02:30 UTC; The Odds API 02:10 UTC). It applies to all projection pages and completed-box prediction tracking. The sportsbook event time remains the pregame cutoff; wrong opponents, later rematches and non-scheduled games remain excluded. Live quote freshness requires prices no more than 15 minutes old. Timestamped saved-price comparisons are available during outages as described below.

The **Player vs Opponent** tab selects a player and any other team, with an opponent-adjustment toggle and baseline/adjusted stat comparison. A 0–48 minute slider (half-minute steps) recalculates the selected player’s baseline and opponent-adjusted stat line from the underlying per-minute rates, including players whose automatic minutes are zero. Each player’s custom value persists within the browser session; **Use automatic minutes** restores the exact workbook/season-average value. Custom minutes affect only this player preview and its CSV, not the saved workbook or daily matchup rankings. The **Today’s Best Matchups** tab uses the day’s verified upcoming regular-season schedule (date selectable), ranks by any supported percentage, includes a negative-matchup toggle and minimum-sample filter, and displays a green/red heatmap, home/away, archetypes, sample counts, projected lines and CSV download. Empty slates stay empty; choose another date for previews. Rosters remain the user's workbook scenario, not confirmed lineups.

`matchup_projections.py` restores the legacy app's per-36 archetype-versus-opponent model. Only player-games with at least five minutes qualify. Each archetype's mean per-36 rate against an opponent is compared with its overall mean; deviations decay with half-lives of 15 samples for AST, 10 for OREB/DREB/STL/BLK and 999 for other stats, then shrink toward zero with three neutral samples. Offensive clusters drive PTS/AST/OREB/shooting/TOV; defensive clusters drive DREB/STL/BLK. Three-point makes use the attempts percentage to preserve individual conversion rates. REB = OREB + DREB and PRA = PTS + REB + AST. Sample counts are **player-games**, not unique team games. Missing/zero cluster baselines or missing matchup history remain blank, never an assumed neutral adjustment.

**Player-rate policy:** player stat-rate blending begins after the player's team completes four games. The minutes boundary remains game 4. Archetype matchup effects use the progressive season blend below rather than switching to current-only history at game 5.

**Archetype matchup season blend (November 10, 2026).** For every opponent, the current-season weight is `g / (g + prior_games)`. Points, three-point attempts, assists, offensive rebounds and defensive rebounds use five prior games. Steals and blocks use twenty. The remaining directly modeled stat components use ten. Made threes inherit the attempts effect. Total rebounds sum the two rebound components, and PRA combines final points, rebounds and assists.

Here `g` counts distinct completed games with a usable observation for the specific archetype, opponent and stat, capped by the verified number of completed opponent games. With eight qualifying games for a stat, this season supplies 61.5% of a five-game-prior adjustment, 28.6% for steals or blocks, and 44.4% for a ten-game-prior adjustment. The prior game counts are modeling assumptions.

Existing within-season decay and neutral shrinkage remain unchanged: 20 neutral
player-appearances for STL/BLK, three for other categories. Missing current
evidence retains the historical effect; without historical evidence, a supported
current effect is shrunk toward neutral by the same weight. Missing both retains
the player baseline with an unavailable matchup rating. 3PM uses the 3PA effect
and the same blend weight, preserving the player's own shooting percentage.

All projection pages share this calculation. Market points targets, progressive
team-rate targets and normalized archetype allocation formulas remain unchanged;
PRA is recomputed from final PTS + REB + AST. Player baselines, approved minutes
and manual archetype assignments are untouched. The player view includes
**Archetype matchup blend details** with both season effects and actual weights.
Exports separate prior/current player-game samples and current distinct games;
prior game-equivalents are excluded from the observed sample counts. Multi-stat exports list the default prior and the PTS/3PA, AST/REB and STL/BLK priors. Sportsbook rows show the prior for their stat. Composite PRA has separate component adjustments and therefore has an empty per-stat prior field.

`data/game_logs_2026.csv.gz` contains 26,547 player appearances across all **1,230 2025–26 regular-season games**, retrieved 2026-10-19 from ESPN team schedules and summary box scores. Each of 30 teams has 82 games. The NBA Cup Championship is explicitly excluded even though ESPN tags it season type 2. Source details are in `data/game_logs_2026.csv.source.json`. Current approved archetypes/manual overrides label these historical appearances; archived labels cover players outside the current roster. Exact unambiguous canonical/workbook name matching links providers; unmatched players do not contribute cluster samples. Full-season averages derived from these box scores supersede partial archived stat baselines where matched; archived feature data remains unchanged for clustering. RotoWire still covers players without actual prior-season profiles.

Rebuild the historical snapshot with `python matchup_data.py --year 2026 --cache /path/to/local/boxscore-cache`. The cache holds raw source JSON outside the repository. Current-season schedules/box scores refresh every five minutes once a team reaches the matchup boundary; completed box scores are cached locally to avoid downloading them again. Every box score must match the requested season, type and completed status. Partial feed failures produce a visible warning.

### Last saved sportsbook lines

Player vs Opponent, Team Projections and Top Sportsbook Edges keep the last
successful response for each exact request, sportsbook, event and account. The first
request retrieves missing prices. Paid responses then stay cached for one hour
across tabs, sessions, browser reloads and **Refresh live data**. The projection
views check automatically every hour while the browser session is open; opening
or interacting with a view also retrieves any due prices. There is no background
price polling after the app is closed. Minute sliders and display-only controls
reuse their loaded snapshot.

**Refresh sportsbook edges** in the Edges header overrides the hourly wait for
the displayed game and book. In **More robust plays**, use the adjacent game
selector to choose the refresh target. The Player page calls this **Refresh
sportsbook lines**. Both actions request props and game lines and may use paid
credits. Team Projections can refresh just its spread and total.
When a single game is open, idle time on Edges can prepare other games one at
a time from saved responses. Every visit still validates the current inputs,
prices and review checks. The background calculation cannot request new odds.
Concurrent sessions share the request lock and disk cache. The free event lookup
retains its five-minute cache. A manually refreshed game total takes precedence
over an older whole-slate response for its first hour; after expiry normal refresh
resumes. Successful empty responses also stay cached for an hour. A failed
refresh keeps the original saved prices and timestamp and waits an hour before
another automatic attempt; an explicit refresh can retry sooner.

If The Odds API fails (including exhausted allowance), the app retains that same
verified saved response for the upcoming game. A **Saved lines — not live** warning
shows the original save time in Mountain time. In Sportsbook Edges, the game view
combines props and spread/total into one notice. **Game projection details** shows
the full timestamps, age and oldest price update. Retries never refresh the original
timestamps. Reused prices and prices aging past 15 minutes are labeled saved. Refresh sportsbook lines
retries the provider; a successful response takes precedence, including an empty
response when a book has withdrawn its markets. Games without a backup remain
unavailable, and started games, other books and later rematches never substitute.

Saved paired props can be compared with the current projection, including
experimental probabilities. Saved spreads/totals can supply the existing team
adjustments, with a separate source warning. Calculations and exports retain the
original quote times and saved-price status. These are comparisons against saved
prices, not confirmed live offers. Neither saved props nor projections using saved
game targets create new live probability-tracking observations. Sending a pick to
Jae's card still requires its existing fresh-price verification.

Backups contain only source payloads, original timestamps, hashed request identity
and checksums, written atomically to private files outside the repository. API keys
and request URLs are not saved. Default storage is the server's temporary
`nba-prop-sportsbook-lines-v1` directory; set `SPORTSBOOK_LINES_CACHE_DIR` to a
private persistent volume to retain backups across hosting/container replacements.
Normal reruns, manual cache refreshes and app process restarts retain the files;
Streamlit Cloud redeploys or reboots may replace temporary storage. This feature
cannot recover responses that were never saved before deployment. No source
quotes or account credentials are committed to the repository.

### FanDuel alternate / X+ fallback

FanDuel points, rebounds, assists, threes, steals, blocks and PRA may be posted
only in **alternate / X+** markets. When a player has no main quote for a stat,
projections and Edges use the unique alternate Over offer
closest to even money. Selection never depends on the player's projection.
The table labels the equivalent threshold (3+ = Over 2.5), leaves Under odds
blank, and only permits Over edges. Its Poisson implied mean uses the quoted
Over probability **with margin retained**, since one price cannot establish a
no-vig probability. Existing paired quotes keep their original calculation and
take priority. These offers use the same timestamp, saved-price and ambiguity
checks; they can be saved to Today's Plays and freshly verified for Jae's card
at the exact saved line, even if a different alternate later becomes closest
to even money. No Under price is invented or inferred from the alternate ladder.
The paired-price probability tracker skips one-sided quotes. Fetching FanDuel
props includes the seven corresponding `_alternate` markets in the same hourly
request (up to seven extra market credits); other sportsbooks retain their
original request. Projections, the 5% threshold and ranking formula are unchanged.

### Experimental prop probabilities

**Player vs Opponent** and **Top Sportsbook Edges** show the probabilities of going over, under, or pushing the current paired sportsbook line, conditional on the player appearing. The input mean is the final projection shown on the page, including any minutes override in the player preview. Integer lines can push. Turnovers appear on the player page. For personal fouls, enter a whole or half line in **Personal fouls probability** on the player page. Manual lines are labeled and excluded from sportsbook grading.

#### Count distributions (November 10, 2026)

Rebounds, assists, made threes, steals and blocks use negative binomial distributions with stat-specific dispersion. The mean for each player comes from the existing projection. Turnovers use a Poisson distribution. PRA variability is fitted to observed points + rebounds + assists in the same game, accounting for their joint variation. Player estimates shrink toward the PRA pool using 40 appearances of prior weight. Players without an estimate use the pool. Personal fouls use a beta-binomial distribution over zero through six, modeling ordinary games with the six-foul limit.

The validation archive contains three regular seasons of NBA player box scores. Historical means use prior player totals, earlier appearances and reconstructed pregame minutes. Where available, the study substitutes frozen team-adjusted forecasts and the passing-opportunity assist forecasts. Participants are known retrospectively. Historical market totals, saved rotations and a complete archive of posted prop lines were unavailable.

The fitting script compares Poisson, pooled or player-specific dispersion, and two-state volume mixtures. Fouls compare bounded binomial and beta-binomial candidates. The first part of 2024–25 (through January 15) fits dispersion, later games in that season select each recipe, and all of 2025–26 evaluates the locked recipes. Selection minimizes average Brier score across synthetic half-lines near the pregame mean and roughly one Poisson standard deviation to either side, conditional on at least 12 projected minutes. A difference within 0.0001 favors the simpler candidate. Integer push frequencies and lower-minute games are evaluated separately. The deployed dispersion parameters are refit on the completed 2025–26 season.

| Stat | Held-out Brier | Simple Poisson |
| --- | ---: | ---: |
| REB | 0.18879 | 0.19010 |
| AST | 0.18782 | 0.18826 |
| 3PM | 0.17512 | 0.17550 |
| STL | 0.19358 | 0.19382 |
| BLK | 0.16751 | 0.16781 |
| TOV | 0.18524 | 0.18524 |
| PRA | 0.22360 | 0.23461 |
| PF | 0.17413 | 0.17341 |

Lower Brier scores indicate smaller probability errors. The primary sample spans 1,230 games and 22,223 player appearances (22,222 for fouls). Results at extreme lines and in small samples warrant caution. To reproduce the fit, run `build_prop_distributions.py --help` for input paths and output arguments. It produces the fitted profile, candidate scores, held-out results and calibration by probability band.

#### Points distribution (November 3, 2026)

`points_probability.py` implements the offline calibration candidate
`mixture_0.5_0.05_0.25`: made free throws, twos and threes share a gamma volume
factor, with player dispersion halved, a 5% low-volume state at 0.25, and the
remaining state scaled to preserve mean volume exactly. The profile freezes
2025–26 player variability, shrunk toward shooting-style pools using 40 game
equivalents. Players without a fitted dispersion use their style pool. The
individual scoring mix uses historical/current per-minute scoring components
and a 30-minute style prior. The app's final PTS and 3PM means are held fixed;
the remaining expected points are split into twos/free throws using that mix.
Inconsistent PTS/3PM means, missing individual scoring history, nonpositive
minutes and unavailable/unverified lines produce blank probabilities, never a changed
projection. Temporary archetype-average profiles are excluded.

`data/points_probability_profile.json` contains the frozen fit, scoring totals,
peer rates, ESPN IDs and source hashes. Its source is the verified 2025–26
regular-season archive and the October 31 calibration study's saved forward
fit. The selected model modestly improved near-average calibration in the
retrospective test. That test reused a historical evaluation season and synthetic
lines; extremes and low-minute cases remain unreliable. The later experimental
tail modifications failed validation and are **not** included.

**Prospective tracking:** a small separate Streamlit fragment saves immutable
pregame snapshots into IndexedDB in the user's browser on this app's origin.
Snapshots include model/profile version, book/event, quoted line and both odds,
quote/capture/tip times, player NBA and ESPN IDs, projected stat/minutes, distribution
parameters and all three probabilities. Changes to inputs or quotes create a
new record. Identical views (including on both pages) deduplicate; the first
capture timestamp is never overwritten. Saves are acknowledged after a database
transaction; failures are shown in the tracking panel. Nothing is uploaded to a
shared repository or server database. Browser/site-data removal loses this
history; the downloadable CSV is the backup. Different browsers have separate
histories. This is **not** a background, league-wide collection service.

The edges page records available sportsbook comparisons for the loaded game before
the stat, direction, search and positive-EV filters. The player page records its
loaded comparison. Manual-minute and opponent-adjustment-off previews have
separate labels and are excluded from standard evaluation. On a new visit or
**Refresh live data**, validated completed ESPN box scores match by player ESPN
ID, teams and unique start time within 30 minutes. Missing appearances, ambiguous
games and mismatched dates stay ungraded, never zero points. Results include
the actual stat and minutes, Over/Under/Push and the ESPN game ID. Feed gaps leave
previously saved results available; corrections from verified boxes replace
grades without overwriting forecasts.

The tracking panel and downloads retain every snapshot. Its evaluation sample
selects the latest captured standard pregame snapshot per player/stat/game/book/model
without looking at outcomes, then grades it. Repeated quotes are not independent
trials. Brier error and observed over rates use non-push results and conditional
P(over | no push); pushes remain in the downloadable record. Different books
for one player are correlated, and early summary statistics are descriptive.
Storage acknowledgements restore history in the component callback before its
normal fragment rerun. They never request an extra nested fragment rerun, which
Streamlit rejects during a parent or full-app render. Restored records are then
graded and persisted without refetching odds, rebuilding projections or
reordering edges. Regression tests exercise parent/full reruns, isolated storage
callbacks, restored-result persistence and stale/invalid replies. The test suite covers unchanged
means/rankings, scoring support, push accounting, stale/post-tip rejection,
duplicate snapshots, manual variants and exact result matching.

### Sportsbook comparison and juice-adjusted totals

Sportsbook player matching preserves exact normalized names and adds only reviewed
aliases: Herb Jones → Herbert Jones, Paul Reed Jr → Paul Reed, and Derrick Jones →
Derrick Jones Jr. These aliases apply to main comparisons and FanDuel alternate-price
lookups without renaming roster profiles or saved picks. Ambiguous roster matches
remain excluded; suffixes are not stripped globally and fuzzy matching is not used.
The November 20 audit checked 198 quoted names against 545 profiles across all 30
teams: all supported main markets for today's nine games, plus points/rebounds/assists
from eight November 18–19 games covering the other teams. Every quoted identity now
matches; players without quotes in these snapshots remain unverified against FanDuel.
The public-name regression fixture is `tests/fixtures/fanduel_player_names_2026-11-20.json`.

Player vs Opponent also includes **PF (personal fouls committed)** with a baseline,
matchup rating and projection. Foul rates use the same projected minutes (including
the manual slider) and game-5 season blend as the other stats. The defensive
archetype's per-36 foul tendency against the opponent supplies the matchup effect,
with a 10-sample half-life and the existing three-sample neutral shrinkage.
Fewer projected fouls produce a better matchup rating. Turning matchup adjustments
off shows the minutes-scaled baseline. PF does not change PRA or receive team-market
calibration, and is not added to Top Sportsbook Edges or its stat filters.

The 2025–26 box-score archive now includes PF for all 26,547 player appearances,
backfilled from the same cached ESPN source responses without changing any other
column. Current summaries read ESPN's `avgFouls`; current box scores read `PF`.
Optional RotoWire `PF`/`FOULS`/`PERSONAL FOULS` columns are supported. The stored
RotoWire fallback does not contain PF, so players relying solely on it have blank
foul projections until a valid foul rate is supplied or current-season rates become
eligible. PF is optional and cannot block other projections; when only one eligible
prior/current foul rate exists, that rate is used. Missing matchup foul samples also
stay blank. No sportsbook foul market is connected, so PF book/edge cells stay blank.

The player projection table now includes **Book line**, **Book implied total**, and **Edge %** and **Play** for PTS/REB/AST/3PM/STL/BLK/TOV/PRA. FanDuel is the enabled sportsbook. DraftKings and BetMGM remain recognized for historical saved plays but are no longer offered in the projection-page menus. Percentage edge equals the absolute value of `(Projected / Book implied total - 1) × 100`, rounded to two decimals: both Over and Under edges display as positive. A gap strictly greater than 5% receives an Over label and green shading when the projection is higher, or an Under label and red shading when lower. Exactly 5%, smaller edges, zero/missing implied totals and missing projections remain unmarked. Color intensity increases continuously from pale at 5% to saturated at 25% (clipped thereafter). Only the Edge % and Play cells are highlighted; projected totals are plain. The 5% rule is an extra projection buffer on top of the already no-vig model estimate, not a calculated wagering ROI. This is a numerical projection comparison, not an EV calculation or bet recommendation. Both projection and top-edge comparison downloads retain **Signed edge %** alongside the positive **Edge %** for direction, including rows below the play threshold.

The existing The Odds API access is reused. Prefer `ODDS_API_KEY` in environment variables or Streamlit secrets; the existing legacy feed configuration remains compatible. Credentials are not displayed or included in request-error messages. Upcoming NBA events are cached for five minutes; only the next future event matching the selected team/opponent is queried for the chosen bookmaker's eight standard prop markets. A real scheduled opponent is required; arbitrary matchup previews may have no book lines. Paid props and game lines now use the persistent hourly-refresh policy above. “Refresh live data” refreshes statistics, injuries and the free event list; it does not clear or bypass saved sportsbook prices.

Only exact normalized player matches and paired over/under prices on the **same book, game and posted line** are used. Different alternate lines, ambiguous/duplicated prices and unmatched player names are not combined. Verified saved quotes can drive an explicitly labeled saved-price comparison; unverified or untimestamped quotes cannot. Missing categories show blank comparisons rather than estimated or copied betting lines. The detail expander shows posted line, over/under odds, fair over probability, update time and availability status, with a CSV download.

American prices give raw implied probabilities: negative `a` gives `abs(a)/(abs(a)+100)`; positive `a` gives `100/(a+100)`. Remove margin proportionally: `p_over_fair = p_over_raw / (p_over_raw + p_under_raw)`. Solve for a **Poisson-model mean** such that `P(X > floor(line)) = p_over_fair`. Integer lines instead use `P(X > line | X != line)` so pushes are handled correctly. This model-implied mean is not a sportsbook-published total; a single line and two prices do not uniquely determine the true statistical distribution. Poisson's variance assumption is a simplifying approximation, particularly for points and combined stats.

Illustrative example, not a current Brunson quote: **over 2.5 threes -150 / under +120 → fair over probability 56.90% → implied mean approximately 2.965**, above 2.5. The under price is required to remove margin; -150 alone cannot determine a no-vig mean. Manual minutes and the opponent-adjustment toggle change the app projection, while the sportsbook implied total stays tied to its actual event and prices. Existing archetypes, override precedence, game-3 minutes and game-5 stat rules are unchanged.

Feed documentation: [The Odds API v4 event odds](https://the-odds-api.com/liveapi/guides/v4/), [supported NBA prop markets](https://the-odds-api.com/sports-odds-data/betting-markets.html#nba-ncaab-wnba-player-props-api).

Data guards require all 30 current-season regular-season team records. ESPN may
silently return last year’s player summaries before games exist; the app explicitly
rejects mismatched `requestedSeason` years and preseason/playoff summaries. Team
counts of zero do not trigger a request for preseason player stats. Cross-provider
player matches are exact after punctuation/diacritic normalization, including both
canonical and workbook spellings; ambiguous names remain unavailable. If traded
players have overlapping summaries, the largest available sample is selected rather
than adding records that might double-count games. If team records cannot be loaded,
projections pause rather than assuming zero games or continuing workbook minutes.

Current endpoints: ESPN `/apis/v2/sports/basketball/nba/standings`,
`/apis/site/v2/sports/basketball/nba/teams/{id}/athletes/statistics`, and
`/apis/site/v2/sports/basketball/nba/scoreboard`. ESPN uses the season-ending year
(2027 for 2026–27); NBA IDs and archetype assignments remain unchanged.

## Approved manual assignments

The user approved assignments for all 26 rotation players missing profiles, with four
changes to the proposed offensive roles: Kingston Flemings → Secondary Playmaker (6),
Yaxel Lendeborg → High Usage Wing (5), Darryn Peterson → Secondary Playmaker (6), and
Cameron Carr → Spot-Up Role Player (4). All other proposed offensive and defensive
assignments were accepted. The exact 26 pairs are in
`data/preseason/approved_archetypes.csv` and stored as final manual overrides.

There are now **28 offensive and 92 defensive override rules** (the original 64
defensive rules, the approved 26 player pairs, and two subsequent player corrections). All 285 players above 10 projected minutes have both archetypes;
**zero rotation players remain unassigned**. The 26 approved players still lack
historical feature profiles: manual labels do not create statistical observations.
The original 64 defensive overrides and all archetype names are unchanged.

### Knicks corrections (2026-10-19)

OG Anunoby and Josh Hart were both automatically reassigned to offensive cluster 3
(`Uncategorized`) and defensive cluster 3 (`Bad/Slow Big Defender`) by the preseason
KMeans rerun and historical-centroid alignment. Neither had an override. Their
archived labels were different (OG offense 4, Hart offense 6, both defense 8), so this
was a poor automatic assignment, not a stale UI label or a missing-stat fallback.

At the user's request, analyst corrections now override the model: **OG Anunoby →
Catch & Shoot Wing (0) / Big Wing Defender (5)**; **Josh Hart → Secondary Playmaker
(6) / Big Wing Defender (5)**. These are role-based judgments within the existing
archetype vocabulary: OG's off-ball scoring and versatile wing defense, and Hart's
connector/secondary-creation role and wing defense. Supporting role descriptions:
[NBA on Anunoby's cutting and wing role](https://www.nba.com/news/the-the-athletic-how-will-knicks-new-coach-mike-brown-deploy-consummate-cutter-og-anunoby),
[NBA on Hart's impact beyond scoring](https://www.nba.com/news/josh-hart-finals-impact).
The correction audit is `data/preseason/archetype_corrections.csv`; these are analyst
choices authorized by the correction request, distinct from the original 26 approved
pairs. Both overrides apply to roster exports, future clustering refreshes, historical
matchup sample labels and live projections. Regression tests deliberately feed the
wrong cluster-3 model assignments and verify override precedence and sample grouping.
Other players' assignments and all minutes are unchanged.

## Completed run

* Imported **541 unique player IDs / 30 teams** from `Minutes!A1:G542` in
  `Custom_Team_Minutes_2026-10-18.xlsx`, preserving stored precision, all zeros,
  names, positions, starter selections and source row numbers. Every team totals
  240 projected minutes; nothing was rescaled. Workbook IDs are used directly;
  team abbreviations map to stable NBA franchise IDs. Workbook team membership is
  the user's roster scenario and was not independently verified against NBA rosters.
* Matched **381 players** to archived 2025–26 profiles. Of **285 players above
  10 projected minutes**, **259 had usable feature profiles for named-role assignment** and **26 lack a saved profile and now have approved manual assignments**.
  `preseason_archetypes.csv` includes all 541 players, including missing profiles
  and players outside the model's strict >10-minute cutoff. 318 players have positive
  minutes; 223 have zero. No missing profile is filled with invented numbers.
* Preserved **all 64 defensive override rules** and all original archetype names.
  **56 original defensive overrides** apply to this workbook, including 11 players outside
  the model's minutes cutoff. With the new approvals, 82 defensive and 26 offensive
  overrides apply. The other eight original rules remain stored for future rosters.
* Initialized **all team games played to zero**, based on the user's statement that
  no games have been played. The workbook itself does not supply game counts.
* The configurable opening window remains **3 completed team games**, an explicit
  implementation default, not an inferred user preference. Before game count 3,
  user minutes control eligibility and projection defaults; at 3 the normal runner
  uses current observed minutes. Preseason prior mode rejects nonzero team counts
  and does not automatically become a live-season model.

## Read the results

* `preseason_archetypes.csv`: full roster, projected minutes, offensive/defensive
  cluster IDs, names and assignment source. A blank cluster means no assignment.
* `player_clusters_detailed.csv`, `def_player_clusters_detailed.csv`: full roster
  with historical feature columns and provisional target-season assignments.
* `rotation_players_needing_profiles.csv`: the 26 >10-minute players without a
  saved historical profile; their approved manual archetypes are included.
* `rotation_players_needing_archetypes.csv`: unresolved rotation assignments; currently
  headers only because all 26 have been assigned.
* `missing_historical_profiles.csv`: all 160 players without saved profiles,
  including zero-minute players. No player is silently dropped.
* `team_minutes_check.csv`: independent aggregation of workbook team totals.
* `override_verification.csv`: every stored offensive/defensive override and its applied result
  or absence from the workbook.
* `season_refresh.json`, `minutes_import.json`: season, mode, input and reference
  hashes, workbook provenance, default assumptions and named-reference model policy.

`SEASON_ID=22026` is the assignment season. `SourceSeasonID=22025` identifies observed
feature provenance. `FeatureDataStatus=preseason_historical_prior` marks reused
profiles. Missing profiles have no source season. `AssignmentSource` distinguishes
`historical_named_role`, `named_reference_centroid`, `analyst_review`,
`manual_override`, `outside_minutes_cutoff` and `missing_historical_profile`. Eligibility and profile availability are separate flags.
A manual override can assign a player without model eligibility or a profile.

## Limitations of “last year's stats”

The upstream files are **partial-season 2025–26 snapshots, not verified full-season
2025–26 totals**. Their shot-profile `games_played` field ranges from 0 to 56. The
upstream repository supplies no raw `player_data.csv` or complete season export.
An NBA Stats connectivity check timed out; no fresh features were downloaded.
This run uses the available snapshots as the authorized temporary prior. Players
without them remain pending unless a manual rule supplies the assignment.

No older-year fallback, college-to-NBA conversion, teammate substitution, or position
based statistical profile is silently introduced. All 26 previously pending rotation players now have user-approved manual assignments.
Their underlying historical features remain missing. Full-season 2025–26 features
can replace the snapshot when available.

The former KMeans/Hungarian alignment has been removed from the validated season runner. It forced dissimilar newly fitted groups onto historical IDs and allowed an old one-player outlier category to absorb 44 players. The original defensive name dictionary also omitted four historical IDs. Numeric cluster IDs were therefore being mistaken for stable basketball roles.

`archetype_model.py` now uses the original 34 offensive and 13 defensive features with **fixed, named reference roles**. In preseason prior mode, the same archived player features keep their named historical/reviewed role; changing roster composition or the projected-minutes cutoff does not refit or permute roles. For genuinely new/current feature profiles, standardized distances to fixed named reference centroids provide a role estimate. Centroids use observed profiles with at least 10 MPG and five archived appearances; invalid/unnamed labels cannot be anchors. Automatic guard-sized profiles cannot be assigned center-only categories; explicit human rules can authorize exceptions. No one-to-one matching, requirement to populate every class, or arbitrary raw cluster number is used. These are role estimates, not a guarantee of perfect basketball classification.

Precedence (highest first): **existing user manual override → analyst role review → named historical role (preseason) or fixed named centroid (new features)**. `archetype_overrides.json` is unchanged by the repair. `Uncategorized` remains only a legacy dictionary entry and is ineligible for automatic assignment. Undefined defensive IDs 2/9/10/13 cannot be published. Validation blocks exports and live loading containing unnamed assigned roles. Genuinely missing profiles and players outside the existing >10-minute model cutoff may remain unassigned when neither a named historical role nor an explicit human review is available; they are not silently given invented profiles or catch-all roles.

Observed counts remain divided by observed `MIN` for per-36 features. Projected minutes do not replace that denominator or create fake observations. Full-season statistical-rate projections, RotoWire fallbacks and the game-3/game-5 timing rules are unchanged by this role repair.

### Complete role audit (2026-10-19)

`data/audit/affected_players_before.csv` freezes the original **100 distinct players**: 44 with offensive `Uncategorized`, 62 with unnamed defense, and six in both lists. `archetype_reviews.csv` records an offensive and defensive decision, role rationale, source and confidence for every one of the 100. All have named roles in the rebuilt roster. The audit includes scoring/creation roles, off-ball shooters/cutters, guard versus wing defense, interior defenders and existing manually assigned exceptions; this is a player-by-player semantic review, not a cosmetic renaming of whole mixed clusters.

The same defective fit had changed already-named assignments for 90 other players. These were also checked in `archetype_reference_reviews.csv` while rebuilding the semantic anchors. Examples include restoring a perimeter role for Derrick White, an interior finishing role for Aaron Gordon and rim protection for Victor Wembanyama. All preexisting user overrides remain authoritative. These additional judgments are separately recorded from the requested 100-player audit.

Sources are the immutable archived 2025–26 tracking/shot-profile snapshots and player-role interpretation within the existing archetype vocabulary. These snapshots are partial-season evidence, not newly observed 2026–27 games. Developing or small-sample roles are flagged provisional. The legacy `Spot-Up Role Player` bucket is used for low-usage complementary roles, including cutters; no new archetype vocabulary was invented. All per-player reasons and archived GP/MPG/per-36 evidence are downloadable in `data/audit/reviewed_100_players.csv` and the live **Archetypes → Review the 100 corrected players** expander. `data/audit/additional_90_players.csv` records the additional semantic review. `data/audit/all_assignment_changes.csv` lists actual before/after role changes across the roster, and `review_manifest.json` records source hashes and protected-rule counts.

Reviewed roles also relabel historical opponent samples. Historical players outside the current roster and profiled players below the minutes cutoff are mapped to named reference roles for matchup sample construction; old unnamed IDs cannot survive as hidden statistical groups. Current roster assignments win, and all user rules are reapplied at the live-app boundary. Cached matchup effects include the review/rules/model hash so role changes invalidate stale results.

### Additional 33 rotation players (2026-10-19)

The user's 33-player list was missing one or both roles because all were at or below the old strict >10-minute training cutoff. `archetype_rotation_reviews.csv` now records per-player offensive/defensive assignments and reasons. Kyle Anderson's existing Non-POA Wing defensive override remains authoritative. All **318 players with positive workbook minutes** now have both roles, including all 33 listed players; the other players' roles and every workbook minute are unchanged by this addition.

Training eligibility remains separate from role availability: the >10-minute cutoff controls model inputs, but positive-minute players with real archived profiles can retain named reference roles below it. Reviewed assignments cover missing-profile cases without inventing tracking data or statistical observations. The six listed players without archived feature profiles retain that missing-profile status; their role labels are provisional judgments, not observed 2026–27 statistics. Sources include archived 2025–26 profiles plus [Dailyn Swain](https://www.nba.com/draft/2026/prospects/dailyn-swain), [Meleek Thomas](https://www.nba.com/draft/2026/prospects/meleek-thomas), [Allen Graves](https://www.nba.com/draft/2026/prospects/allen-graves), [Kobe Sanders](https://www.nba.com/draft/2025/prospects/kobe-sanders) and [Yanic Konan Niederhauser](https://www.nba.com/draft/2025/prospects/yanic-konan-niederhauser) official prospect profiles. Role interpretations are recorded in the CSV rather than treated as official NBA archetype labels.

`data/audit/low_minute_33_players.csv` and the **Archetypes → Review the 33 additional rotation players** expander provide the complete assignments and download. Run `python audit_archetypes.py` after rebuilding to regenerate this file from the review and roster IDs. User manual overrides remain above all analyst reviews. Existing projection rates, custom minutes, sportsbook implied totals and edge filters are unchanged.

## Run or refresh

```sh
python -m pip install -r requirements.txt
python import_minutes.py /path/to/Custom_Team_Minutes_2026-10-18.xlsx --output data/preseason
python preseason_bootstrap.py --minutes data/preseason/projected_minutes.csv --output . --opening-games 3
python audit_archetypes.py
python -m unittest discover -s tests -v
streamlit run main.py
```

The live projection dashboard reads the approved roster and fetches validated current
regular-season counts/averages. The zero-game `team_games.csv` remains a reproducible
preseason bootstrap input; it is **not** used for the live projection minutes policy.
The historical matchup/EV code is retained as a fallback entry for other seasons,
but the current requested screen does not use odds or betting APIs.

For an ordinary current-season refresh:

```sh
python season_pipeline.py --input player_data.csv --minutes projected_minutes.csv \
  --team-games team_games.csv --opening-games 3 --output .
```

`player_data.csv` must contain one enriched per-game current-season row per player
with `PLAYER_ID,PLAYER_NAME,SEASON_ID,MIN,HEIGHT,WEIGHT`, observed box scores and shot
location/tracking/hustle/play-type fields from `clustering_features.json`. Height
uses `6-8` syntax. Current input must have only target-season rows; historical input
is accepted only in explicit `--prior-season-id 22025` mode, which preserves source
season metadata and requires zero current-season games.

`projected_minutes.csv` requires `PLAYER_ID,TEAM_ID,SEASON_ID,PROJECTED_MIN`; additional
source/name metadata is retained by the importer. Minutes are numeric, 0–48, with
one row per player. `team_games.csv` requires `TEAM_ID,SEASON_ID,GAMES_PLAYED`, one row
per team with a nonnegative integer count of completed current regular-season games,
including games a player missed. Game counts must reflect the run date, independent
of dashboard date filters. Input duplicates, missing projections, invalid minutes,
wrong seasons and nonfinite model features are rejected.

`NBA_SEASON` defaults to `2026-27`; `NBA_OPENING_GAMES` defaults to `3`.
The dashboard accepts `NBA_MINUTES_FILE` and `NBA_TEAM_GAMES_FILE` overrides for its
normal projection view. Set the same opening window for refresh and dashboard.

## Sources and validation

* User workbook: `Custom_Team_Minutes_2026-10-18.xlsx`, `Minutes!A1:G542`. A SHA-256
  hash and exact row provenance are recorded. The workbook was read without edits.
* Historical snapshots and original rules: https://github.com/chadk94/Player_Type_Clustering
  at upstream commit `f683b29`, cloned 2026-10-19. Immutable snapshots are retained
  in `references/`; the root detailed exports now contain preseason results.
* Season API helper fixes: roster/game-log defaults, result filtering and dashboard
  labels now use season settings. Shot charts honor each row's requested season;
  enrichment seasons derive from input season IDs. Live feature ingestion has not
  been validated and is not required for this provisional run.

Automated checks cover exact override precedence, zero/decimal minutes, workbook ID
mapping and duplicate rejection, opening-window boundaries, label permutations,
rejection of unlabelled historical inputs, explicit source-year preservation,
missing-profile handling and full-roster preseason generation. The original aliases
for FanDuel spellings remain in `main.py`. Deployments should track the repository main branch and use main.py as the Streamlit entry point.

The projection tests cover the three-game boundary, per-team counts versus player
appearances, unavailable post-window minutes, zeroes, missing statistical profiles,
rate blending, ambiguous names and rejection of preseason/stale-season data.
All 24 automated tests pass, including RotoWire fallback scaling, export parsing,
source precedence and explicit preservation of the remaining Hezonja gap. A clean Python 3.12 installation of requirements.txt
also passed Streamlit AppTest checks for full app startup, the four adjusted offensive
roles, workbook minutes, the 318-player positive-minutes view, the full 541-player
view, and team filtering. First-time graphics initialization required cache warmup.
Live NBA APIs and hosted deployment status were not tested.

## RotoWire fallback for missing historical profiles

The user requested RotoWire projections for players lacking a usable historical
statistical profile. `rotowire_fallback.py` normalizes an authorized CSV export,
matching NBA IDs or unambiguous player names and accepting explicit per-game,
season-total (requires GP), or per-36 units. Required core fields are Player,
MIN/MPG, PTS, REB, AST, STL, BLK, 3PM and TO. A RotoWire player ID is not an NBA ID.
Unknown players are reported; duplicates, missing core columns, invalid values and
zero rate denominators are rejected. Missing secondary stats are kept unavailable.

The app's RotoWire expander accepts a CSV for the current session; no account cookie,
password or uploaded subscriber file is stored in GitHub. An optional normalized
`data/rotowire_fallback.csv` can provide an explicitly supplied persistent baseline.
Only players without usable historical profiles use the RotoWire baseline. The
per-minute statistical rates still scale to the user's selected minutes. RotoWire
minutes never override workbook minutes in games 1–3 or season MPG from game 4.
As of October 27, verified current-season rates replace these estimates from the
first regular-season appearance; only missing actual categories retain a labeled
estimate. Historical-baseline blending uses the stat-specific priors described above.
Rows identify any remaining RotoWire contribution as a forecast source.

An existing authorized RotoWire export was found in the user's Downloads directory:
`rotowire-nba-projections.csv`, modified 2026-10-16. It contains 457 projected player
rows with a two-line header and per-game fields. Normalized rates for **77 players
missing archived profiles** are stored in `data/rotowire_fallback.csv`; 30 of the 32
positive-minute players with missing baselines are covered. The original full
subscriber export and account credentials are not published. Source hash, date,
units and matching policy are recorded in `data/rotowire_source.json`. Name suffixes
can be omitted only when the remaining full name uniquely identifies one roster ID.

Pacôme Dadiet is absent from that RotoWire export but has actual 2025–26 regular-season
stats. A validated ESPN season summary (29 appearances) supplies his baseline through
`data/prior_stat_supplements.csv`, with separate source metadata. This does not invent
missing tracking features or change his approved archetypes.

With these sources, **317 of the 318 players with positive workbook minutes have
numerical core-stat previews** at zero current-season games. Mario Hezonja lacks
a 2025–26 NBA profile and is absent from the RotoWire export. The October 24
archetype-average fallback below now supplies an explicitly provisional estimate.
No older NBA season or unadjusted European profile has been silently substituted.
The live RotoWire full-season table stayed on “Loading Stats”, although the signed-in
Premium account could view individual forecast summaries. A complete usable updated
projection for Hezonja (including its minutes denominator) is still required.


### User corrections and read-only fit audit (2026-10-19)

Ausar Thompson and Jrue Holiday are now **Secondary Playmakers** on offense,
recorded as user manual overrides. Their defensive roles are unchanged. All 120
previous manual rules retain their exact values; there are now 30 offensive and
92 defensive rules. Only those two players' published role assignments changed.

`python audit_role_fit.py` screens all 318 players with positive workbook minutes
on both sides (636 checks). It does not change any assignment, review or override.
The screen uses the existing 34 offensive/13 defensive standardized archived
2025–26 tracking features and fixed named centroids, respecting the automatic
height guardrail. Flags identify top-two distance margins below 10%, an assigned
role at least 35% farther than the nearest centroid, nearest distance above the
reference 95th percentile, fewer than 10 archived games/MPG, or absent features.
These are review thresholds, **not calibrated confidence probabilities or proof
that a label is wrong**. Partial-season tracking data can miss changed roles;
steals, blocks, size and centroid proximity do not establish defensive assignments.

`data/audit/role_fit/` contains every check, every flagged side and source hashes.
The broad screen flags 209 players (274 sides), including 83 protected manual
sides. A flag on a manual rule is informational; the rule remains authoritative.
`data/audit/role_fit_proposals.csv` records analyst review of the 28 strongest
nonmanual centroid conflicts plus three role/position concerns. Six changes are
proposed for user approval; the other 25 reviewed sides should retain their
current labels. Other weak, missing-data or borderline flags retain current roles
pending stronger evidence. **No proposal in this file is loaded by the app or
clustering pipeline.** Neither the audit nor its proposals modify live labels.
The proposed changes may only be incorporated after explicit user approval.


### Accepted audit decisions (2026-10-19)

The user approved eight role changes: Jock Landale → Stretch Big (offense),
Caleb Martin → Spot-Up Role Player (offense), Noah Clowney → Catch & Shoot Wing
(offense), Daniel Gafford and Walker Kessler → Rim Protector (defense),
Ryan Rollins → POA Defender (defense), Tristan da Silva → Long Wing/Secondary POA
(defense), and Collin Gillespie → Pesky Guard (defense). Nae’Qwan Tomlin retains
Athletic Roll Man, now explicitly protected as a manual offensive override.
All 122 previously stored rules are preserved; totals are now 34 offensive and
97 defensive manual rules. No other assignments or source minutes changed.
`data/audit/user_accepted_role_changes.csv` records the eight actual changes.
The proposal ledger retains the original assignments/rationales for history and
marks these decisions applied; approved user decisions supersede earlier analyst
recommendations. The audit validates approved roles against manual rules and
never reapplies a stale candidate. The refreshed screen has 204 flagged players /
268 sides, including 86 protected manual sides, with zero pending role changes.
The earlier 209-player counts above describe the initial pre-approval screen.


### Sportsbook edges by team

**Key questionable players** lists officially Questionable or Doubtful players from the two
teams in the selected sportsbook game.
The injury-warning key-player cutoff is 15 minutes or more in either the
saved workbook rotation or the game projection. The list shows game minutes,
including a projected zero for a regular who is being held out. The panel
checks [NBA injury reports](https://official.nba.com/nba-injury-report-2026-27-season/)
in the background while open and links the timestamped report it used.
Missing reports and unverified players are flagged. Injury updates are
informational. Your approved minutes still control the projections.

**Injury alerts** shows a top-right notification in the open dashboard when
a newer official report changes a key player's status. By default alerts cover
every upcoming game on the displayed slate. Choose Selected game to narrow them,
or Off to mute them. The first report for a
newly watched game starts monitoring quietly. Each alert names the player,
the game and the reported change. The panel links to the timestamped NBA report.
An unlisted player is labeled “Off report” only after a complete team report.
Alerts stop at tip-off. Spoken alerts start on automatically. Each new alert
announces the team, player and status. Open **Injury alerts & voice** in Sportsbook
Edges to test or mute speech for the tab. If playback is blocked on a fresh page,
an ordinary click or keypress retries the announcement. The app generates short
backup clips locally with eSpeak NG (or the built-in macOS voice) if the browser
skips speech. Visual alerts work independently of audio.

The dashboard opens on **💰 Top Sportsbook Edges** by default. Direct links to
Today’s Plays, Role Changes and Opinions still open those tabs. During startup
the banner shows progress while the browser restores minutes and the dashboard
loads the slate. Missing browser replies are retried automatically. Projections
wait for the minutes check to finish.
Sportsbook Edges provides one-click game buttons plus date,
sportsbook (FanDuel), and Over/Under filters. It defaults to the
next date offered by the sportsbook feed and shows all qualifying distinct
player/stat comparisons in separate away-team and home-team tables, with no row
cap. Positive **EV %** qualifies a play, using the existing modeled win/loss
probabilities and quoted American odds: `100 × (P(win) × profit per unit − P(loss))`.
Pushes return the stake. Both quoted sides are evaluated and the higher-EV allowed
side is selected. Missing probabilities or odds cannot qualify. Projections and
probability distributions are unchanged. Multiple props for one player can be correlated.

The table shows **EV %** and keeps **Projection gap** under **Show extra columns**.
It groups each player's qualifying props together within their team. **Player #**
ranks players by their highest displayed EV; their props then run highest EV first. Names and player ranks appear once beside
the group, with Lo / Med / Hi controls on every prop. Filters recalculate groups
from the remaining props, and the game CSV uses the same grouping and player ranks.
Small NBA headshots load once per player group, directly in the browser, after
table rendering and only near the viewport. Images use low fetch priority,
asynchronous decoding and stable URLs for normal browser caching. Fixed-size
initials placeholders preserve the layout when an image is slow or unavailable.
Single-play photos stay 44×32 pixels beside the name. Two-play groups use 72×52
photos below the name; groups with three or more props use 104×76, fitting within
the existing grouped rows without widening the player column. All sizes reuse
the same small image source and deferred loading.
No photo downloads or lookups run on the projection server or block the table.
Hover, focus or tap a player's name/photo to see their full game projection:
minutes, PTS, REB, AST, 3PM, STL, BLK, TOV, PF and PRA. The card reads the same
already-adjusted game frame used for the edges, before prop filters; it includes
stats without qualifying lines and leaves unavailable values as dashes. Opening
or dismissing it is browser-only and makes no network request or model rerun.
Old sort preferences and column clicks cannot override EV order. EV uses unrounded
win/loss probabilities and the selected side's quoted payout. Saving and direction-aware
review flags follow the EV-selected side, even when the mean projection points the other way.

**Game projection details** starts collapsed and contains the minutes sources,
season weights and all team-adjustment explanations. The default table uses shorter
headings, keeps player names visible during horizontal scrolling, and scrolls with
the page instead of trapping vertical scrolling inside each team's table. Grid lines
and alternating player-group shading keep every prop aligned with its player;
the name, rank and all neutral cells share one background per group. EV/Play
colors and selected confidence controls retain their meaning. Saved props keep
their left-edge marker without changing the group's background. **Show extra columns**
reveals projection gap, reference minutes, minutes cushion, implied totals, the separate Over price
and push probability without refetching odds or recalculating projections. The Over
price remains beside the line and Under odds remain visible in the compact view.

**Filter by player** accepts a full or partial name (case and accents are ignored).
Press Enter to apply it; clear it to restore all players in the selected game.
Stat, direction and positive-EV filters apply, and the CSV contains every filtered
result in the selected ranking, including EV, side and odds used. Team adjustments
always use the full roster before search;
filtering does not change anyone's projections.

**Only show positive-EV plays** is on by default; break-even and negative EV do not
qualify. Disable it to inspect the remaining comparisons, including negative-EV flags.
Projection gap is secondary and does not qualify or rank these plays. The existing
minutes, role, injury and Tabs checks are retained: More robust plays requires a
positive-EV main pick plus the existing 5% projection-gap stress tests and Tabs agreement.
Minutes risk is checked at the selected price under each full rotation.
The separate projection-gap tests still apply to the More robust filter.
CSV downloads include quote timestamps and matchup sample coverage.

Steals and blocks Unders require American odds of **−160 or better** at the
selected sportsbook. A price of −160, −150 or +110 qualifies under this rule.
An Under at −161 or −200 is never selected, even when the positive-EV filter is off.
An available Over for the same prop can still be evaluated. Player vs Opponent retains the underlying stat projection
and quote and leaves the edge and play blank for these excluded Unders.

**Good-to minutes** shows the lowest minutes an Over can fall to, or the highest
minutes an Under can rise to, while expected value stays strictly positive at the original line and odds.
**Minutes cushion** is the distance from the player's projected minutes. Both
columns are sortable and included in the game CSV. A dash means the row has no
qualifying play or its cutoff could not be verified. Each scenario changes only
this player's minutes, holding prices, matchup rates and teammate minutes fixed.
It recalculates team shares, including separate offensive and defensive rebound
allocations, and adds the recalculated components for PRA. The cutoff uses the
same probability model as the ranking, including the scoring mix for points and
pushes on whole lines. It stops before the first break-even, negative or unverified
result on the half-minute grid from 0.5 through 48. Exact saved
minutes also qualify as a starting point. DNP and overtime are outside the range.

Game buttons include future sportsbook events that match the selected date's
ESPN regular-season schedule on home/away teams and tip time (within 15
minutes). The tolerance handles the difference between an advertised start and
the book's updated expected tip, such as PHI–NYK's 5:00 PM versus 5:09 PM MDT on
October 20. Team Projections uses the same tolerance when attaching market lines.
Only ESPN games still marked Scheduled qualify; in-progress, final, postponed,
canceled, suspended or delayed events and past sportsbook tips are excluded.
There is no fallback to a different game, book, one-sided line, stale quote, or
invented projection. Both paired prices must be current within 15 minutes.

Rankings use automatic rounded minutes (workbook for the first three team games,
season MPG thereafter), the existing game-five stat/matchup policy, and approved
manual archetype overrides. The individual player's minutes slider still affects
that preview only. Zero/unavailable minutes, missing statistical baselines or
incomplete matchup history exclude a player from this table; the coverage
expander explains the underlying inputs. Props are loaded only for the selected
edge game, cached for five minutes, and refreshed by the existing refresh button.


### Stable browsing and explicit refresh

The dashboard no longer runs a timed five-minute fragment rerender, which rebuilt
all tabs and tables while a user was reading or scrolling. The fragment now reruns
on user controls only. **Refresh live data** clears the five-minute caches and
reloads records, schedules, matchup history and sportsbook quotes. Changing game,
book or filters still updates that selection; cached data expires after five
minutes when a subsequent interaction requests it. The visible checked-at time
identifies the snapshot. It stays fixed during passive browsing, and quote-age
validation still excludes prices older than 15 minutes at comparison load time.


The Top Sportsbook Edges page includes persistent checkboxes for PTS, REB, AST,
3PM, STL, BLK and PRA (all enabled initially). Stat selection applies before
ranking, so the tables and CSV contain all eligible edges
within the checked categories. Unchecking every category shows a selection prompt.


### Over-price labels and matchup ratings

Player vs Opponent shows **Book line (Over)** as the original posted line plus
its signed American Over price, e.g. `1.5 -150` or `2.5 +120`. The top-edges table
uses the same label. Numeric line and both prices remain available in exports;
no-vig implied totals and percentage edges use the original numeric inputs.

Between Baseline and Projected, **Matchup rating** measures opponent-adjusted
production relative to that same minutes-adjusted baseline: 1 ⬇️⬇️ for ≤−10%,
2 ⬇️ for (−10%,−3%), 3 ↔️ for [−3%,+3%], 4 ⬆️ for (+3%,+10%), and 5 ⬆️⬆️
for ≥+10%. Turnovers invert the sign so fewer turnovers rate higher. Rebounds
and PRA use their combined baseline/projected totals. These explicit display
thresholds are an interpretive scale, not calibrated outcome probabilities or
sportsbook edges. Ratings remain blank when matchup adjustments are disabled,
baseline is zero/nonfinite or projected data is unavailable.

Both pages grade the 3PM matchup using the change in three-point attempts before
team adjustments. The hover detail shows recent 3PA per 36 for that offensive
archetype. The prop projection still converts allocated attempts to expected
makes using the player's shooting percentage.


Top Sportsbook Edges excludes turnovers (TOV) from both its category checkboxes
and rankings. Select all selects the seven remaining categories. Player vs
Opponent retains its existing turnover projection.


### Full market team-total matching: points only

Player vs Opponent and Top Sportsbook Edges apply the selected book's posted
spread and game total to **PTS only**, after opponent adjustments. Home implied
points = (total − home spread)/2; away = (total + home spread)/2. Each player's
PTS is multiplied by market team points / the full positive-minute team's model
PTS. There is no partial blend. No intermediate rounding is used, so each team
matches the market total before display rounding. Original point shares remain
intact. This points step does not scale other stats. The team assist adjustment
below then updates AST, and the rebound step updates REB. Final PRA =
market-adjusted PTS + updated REB + updated AST. Points, assists, threes, rebounds
and PRA edges/ranks use their final projections.
Matchup ratings retain the original opponent-only effects before team adjustments.

Fresh same-event, same-book paired spreads/totals are required; posted game
lines are used directly, not a juice-derived game mean. Quotes older than 15
minutes, mismatched/ambiguous lines and started games cannot calibrate points.
Missing markets or incomplete team point/minutes coverage leave that team's
original estimate intact and show an explanatory caption. The other team's valid
calibration can still apply. Game markets share the five-minute cache and explicit
refresh policy. The player slider updates that player's contribution in the full
team denominator before scaling; other session slider values do not affect this
preview or the automatic-minute edge rankings. Disabling opponent adjustments
uses the unadjusted team baseline as the denominator; market matching still applies.

### Player assists from passing opportunities

Player vs Opponent, Today’s Best Matchups, Top Sportsbook Edges and Team Projections share one assist baseline. Half of the estimate comes from potential assists and half from passes made. For each measure, this season’s opportunity count is multiplied by the player’s estimated credited assists per opportunity. The conversion prior represents 200 minutes at the player's previous opportunity pace, capped by the available historical sample plus its league regularizer. Prior yields include 25 potential assists or 150 passes at league conversion. Players with no prior tracking use league conversion and pace.

Verified tracking replaces the corresponding credited assists once. Other games contribute their recorded assists. The adjusted current rate enters the existing early-season player-rate blend before minutes, opponent archetypes and normalized team allocation. PRA uses final points, rebounds and assists. The player page reports how many tracked appearances contributed.

The bundled inputs contain full-season 2025–26 NBA Passing totals and a verified 2026–27 opening sample through November 9. Later regular-season game days are fetched across the league, cached, and checked against completed ESPN box scores by player, game date, minutes and assists. Late or unavailable tracking can be picked up on a subsequent dashboard refresh. [NBA passing data](https://www.nba.com/stats/players/passing)

### Team assists with normalized archetype shares

Both Player vs Opponent and Top Sportsbook Edges use the same assist calculation
after points calibration. Historical rates use all player appearances across the
validated 1,230-game **2025–26 regular season**, with 82 games per team, from
`data/game_logs_2026.csv.gz`. Team totals include appearances shorter than five
minutes and players without archetype assignments. Rates are ratios of season
totals, not averages of individual percentages. Historical team/opponent records
are used, independently of current workbook team membership and manual overrides.

* Expected assisted-basket rate = 50% × team AST/FGM + 50% × opponent AST
  allowed/FGM allowed.
* Expected team FGM = selected sportsbook's implied team points / [50% × team
  PTS/FGM + 50% × opponent PTS allowed/FGM allowed]. The total-points-to-FGM ratio
  includes free throws and the mix of two- and three-point baskets. This is an
  internal estimate used by the assist target. Threes instead use PTS/FGA below.
* Team AST target = expected assisted-basket rate × expected team FGM.
* Player AST = team AST target × existing opponent-adjusted player AST / sum of
  existing opponent-adjusted AST for the full positive-minute roster.

Thus player assists sum exactly to the team target before display rounding.
Shared defensive multipliers cancel in the normalized shares; relative archetype
differences remain. Equivalently, each archetype modifier is divided by the team's
baseline-assist-weighted average modifier. No second archetype multiplier is
applied after allocation. Custom minutes update the selected player's production
and share in the full roster; the edges page retains automatic minutes. With the
opponent-adjustment toggle off, the allocation uses unadjusted player shares.

### Player three-point accuracy: career prior with a permanent 50% floor

All projection pages use the same career accuracy rule in `build_projections`,
including Player vs Opponent (automatic or manual minutes), Today's Best Matchups,
Top Sportsbook Edges, Team Projections and the all-game player rankings:

`career_weight = max(0.50, 200 / (200 + current_season_3PA))`

`expected_3P% = career_weight × prior_career_3P% + (1 − career_weight) × season_3P%`

`projected_3PM = projected_3PA × expected_3P%`

The 200-attempt prior and 50% floor were approved October 30, 2026. They are
explicit model settings, not backtest-fitted values. Career weight is 100% with
no current attempts, 84.75% at 36 attempts, and 50% from 200 attempts onward.
Career percentage uses pooled NBA regular-season makes/attempts from completed
seasons through 2025–26, excluding this season to avoid counting it twice.
Preseason, playoffs and college/international totals are excluded. Traded-player
combined season totals are counted once and reconciled with their team stints.

`data/career_three_point_totals.json` is a public, season-scoped snapshot from
ESPN career totals, with individual source URLs, season totals and a retrieval
timestamp. `build_career_shooting.py` rebuilds it offline from verified NBA/ESPN
identities; the live app performs no extra career-history network requests.
The snapshot includes 455 players with prior NBA attempts and 58 with verified
zero prior attempts. Unavailable career histories retain the existing baseline
and are labeled accordingly; no percentage is invented. All roster players with
positive attempts in the historical player baseline have career coverage.
Rebuild the snapshot when advancing the configured season or adding veterans.

Current-season totals refresh with the existing live-stat snapshot. Exact
reported makes/attempts are preferred; older snapshots can use full-precision
per-game values times appearances. Missing/invalid current shooting data retains
career accuracy at 100%, with its source labeled. Players with no prior NBA
attempts retain the approved actual-rookie/RotoWire/archetype fallback policy.

Only makes-to-attempts conversion changes. Minutes, 3PA volume, normalized
archetype attempt shares, market team-attempt targets, PTS and PRA are unchanged.
The conversion is applied before archetype adjustments, which multiply makes
and attempts equally; team normalization preserves that percentage. Team 3PM
totals sum the newly converted player makes. Player details and projection CSVs
expose career/season percentages, career weight and the current attempt sample.
Pregame snapshot keys include the shooting-policy version to prevent old-policy
results being reused after deployment.

### Progressive team rates and faster defensive tendencies

All four projection views—Player vs Opponent, Today's Best Matchups stat lines,
Top Sportsbook Edges and Team Projections—share one team-rate snapshot. Every
team's own rates and supporting conversion/opportunity ratios use
**game-equivalent Bayesian-style shrinkage** with a 10-game prior:

`blended rate = (10 × 2025–26 rate + g × 2026–27 rate) / (10 + g)`

Here `g` is that team's completed regular-season games, not player appearances.
Current-season weights are 0% at zero games, 16.7% at two, 23.1% at three, 28.6%
at four, 50% at ten, and 66.7% at twenty. Each season's ratio is calculated from
pooled box-score counts first. This implements the requested ten-game prior;
it is not a binomial attempt-count posterior or an estimated uncertainty interval.
The fixed 80/20 preview is superseded by this progressive rule. After blending
seasons independently for both teams, the matchup still uses a 50/50 own/allowed
mix. Supporting PTS/FGM, PTS/FGA, missed-shot and credited-rebound ratios use the
same seasonal weights. The `PRIOR_GAMES = 10` policy lives in `team_rate_blend.py`.

As approved November 3, **only these three defensive tendencies use a faster rule**:
opponent AST/FGM (`Allowed assist rate`), opponent 3PA/FGA
(`Allowed three attempt rate`), and opponent OREB / (opponent OREB + own DREB)
(`rebounds_allowed.Offensive rebound share`, based on credited player rebounds).
They use a **5-game prior through eight completed games**, preserving the approved
preview for all teams at five to eight games. After eight, the effective prior
tapers linearly to zero at 20 completed games:

`effective prior = 5 × clamp((20 − g) / 12, 0, 1)`

`defensive current weight = g / (g + effective prior)` (zero at zero games).

| Completed team games | Selected allowed rates: this season | Other team rates: this season |
| --- | ---: | ---: |
| 5 | 50.0% | 33.3% |
| 6 | 54.5% | 37.5% |
| 7 | 58.3% | 41.2% |
| 8 | 61.5% | 44.4% |
| 10 | 70.6% | 50.0% |
| 15 | 87.8% | 60.0% |
| 19 | 97.9% | 65.5% |
| 20+ | 100.0% | g / (g + 10) |

The 100% endpoint applies after 20 **completed regular-season team games**, not
20 player appearances or the upcoming game's ordinal number. At and after that
point the three rates are read directly from current-season ratios. Own offense,
own rebounding, PTS/FGM, PTS/FGA, missed-shot ratios and credited-rebound fractions
retain the 10-game prior. Player baselines, career shooting percentages, approved
minutes, overrides and archetype matchup history keep their separate policies.
The five-game prior and subsequent taper are explicit policy choices, not a
backtest-optimized weighting schedule.

The current feed is fetched from the first completed game and cached in the
shared dashboard snapshot. Every game reconciles player shooting, assists,
rebounds and points to ESPN's published team box. Rounded-zero-minute appearances
with real attempts are included in team rates. Completed-game counts must match
standings for each team; a missing game or invalid rates retain that team's
prior-season rates with a visible coverage status, even after 20 completed games.
The app never labels incomplete current data as 100% current. An unaffected team can still
blend. Manual overrides and the existing player-rate/archetype-history policies
are unchanged. This changes team targets, not the player's individual baseline
shooting percentage. Refresh live data updates weights; widget reruns reuse the
snapshot without another league fetch. The coverage table separates allowed-rate
weights from other team-rate weights. Player projection exports record the
opponent's allowed-rate weight, effective prior and coverage status. Team snapshots
include the new policy version, preventing reuse of pre-change pregame values.

The 50/50 matchup mix and ten-game prior are explicit modeling assumptions,
not sportsbook-published totals or backtest-optimized weights. Normalized
archetype shares retain relative player effects without a second defensive
multiplier. PRA always uses final PTS + REB + AST.

Fresh verified game lines are required, using the existing book/event/freshness
checks. Missing rates, invalid minutes, or incomplete positive-minute AST/PTS/REB
coverage retain that team's existing assist estimate, with an explanatory caption;
another team's valid adjustment can still apply. Zero-minute players receive no
allocation. The assist step leaves shooting and other stats unchanged; threes are
calibrated separately below. PRA always combines final PTS + REB + AST. Projection and edge CSVs retain the original
AST, team target, allocation factor, expected FGM and player share for auditing.

### Team threes with normalized archetype effects

All projection pages apply the attempt-based team model after points and
assists. Complete 2025–26 regular-season ratios provide the historical prior;
verified current-season ratios update own/conversion rates with ten prior games
and the allowed attempt share with the faster defensive schedule above.

* Expected team FGA = market team points / [50% × blended team PTS/FGA +
  50% × blended opponent PTS allowed/FGA allowed].
* Team 3PA target = expected FGA × [50% × blended team 3PA/FGA + 50% ×
  blended opponent 3PA allowed/FGA allowed].
* Player 3PA = team 3PA target × existing archetype-adjusted player 3PA /
  sum of those attempts across the full positive-minute roster.
* Player 3PM = existing archetype-adjusted player 3PM × the same attempt
  scaling factor. This retains each player's expected 3P%, including players
  with nonzero attempts but zero makes. Team 3PM is the sum of player makes.

The common multiplier cancels in normalized attempt shares; relative archetype
effects remain. Attempt totals hit the team target exactly. Individual minutes
and expected shooting percentages determine the resulting made-threes total.
The assist estimate of FGM remains separate from the three-attempt estimate of
FGA. CSVs expose both, along with the attempt target, made total and player shares.

This changes the shooting mix within the existing points estimate:
**PTS, AST, REB and PRA do not receive another threes adjustment**. PRA reflects
the final points, assists and rebounds from their own steps. Matchup ratings and
Today's Best Matchups heatmap retain the original archetype effects; projected
stat lines and sportsbook edges use the final calibrated values.

Fresh matching game lines and complete positive-minute FG3M/FG3A/PTS coverage are
required. Invalid or missing minutes, impossible shooting rates, or a result where
three-point scoring would exceed any player's total points preserve that team's
existing threes with a visible explanation. Another team's valid calculation may
still apply. Zero-minute players receive no allocation; all manual overrides are
preserved.

**Minutes changes:** no player share or normalization factor is cached. When
updated team minutes are imported, published to the app's roster snapshot, and
the app reloads, both pages recalculate their player projections and shares. The
team attempt target remains tied to market points and progressively blended matchup rates; the made-threes total also follows roster shooting percentages. A local
spreadsheet edit alone does not synchronize with Streamlit. The individual slider
recalculates that player's preview against the rest of the team's automatic
minutes; it does not overwrite the saved team allocation used by the edges page.

### Team Projections tab

In **One game** and **All games — player projections**, hover over, focus or tap
a player's underlined **Min** value. The comparison shows your allocation, the
TabsNBA projection, your minutes minus theirs, and the minutes used for the
displayed stats. A positive difference means you assigned more minutes.
Season averages used in place of your own minutes, saved estimates and
inferred zeroes are labeled. Missing values show as
unavailable and have no difference. Tap again or press Escape to dismiss.
The comparison uses the same game snapshot as the row, without refreshing
prices or changing either rotation. Open **Full player data and export** for
the detailed grid and its original controls.

Choose **All games — player projections** to compare every player on the selected
date's available slate. **Rank players by** sorts highest-first by PTS, REB, AST,
3PM, STL, BLK, TOV, PRA, OREB, DREB, PF or minutes; table headers also support sorting.
**Filter by player** searches partial names across all games (ignoring case,
accents and punctuation). Press Enter to apply; clear the field to restore all
players. Searches preserve the stat sort, zero-minute setting and slate ranks;
the CSV download contains the displayed players.
The same game calculations, approved minutes, sportsbook and pregame snapshot
fallbacks drive both views. Missing values remain blank and sort last. Zero-minute
players can be included. Player names open the correct game's preview, including
after sorting or searching. Download the displayed rankings as CSV. Both controls run independently
and do not refetch odds or recalculate the slate.

Select a date, scheduled game and sportsbook to compare both teams' final PTS,
REB, AST, 3PM, STL, BLK, TOV and PRA, alongside total projected minutes. A second
table traces PTS/AST/3PM/REB from baseline to archetype-adjusted player sums, then the
team target and final total. The adjustment percentage is final divided by the
archetype-adjusted sum minus one. Targets are displayed once per team, never
summed across player rows.

This tab uses the same full-roster projections, saved automatic minutes and
points → assists → threes → rebounds calculations as Top Sportsbook Edges. It introduces
no new projection model and does not use individual player-slider overrides.
Player contributions and target-method explanations are expandable; team totals
and the adjustment breakdown can be downloaded as CSVs. Totals use unrounded
player values and may differ slightly from adding rounded display values.

Click a player name (or select a row) in **Player contributions and minutes** to
open **Player vs Opponent** for that player, opponent, game date and sportsbook.
The selected game's approved minutes remain in use; existing manual player-minute
sliders are preserved. Changing the team/opponent resumes ordinary preview selection.
Player navigation updates only the player preview fragment. It reuses the loaded
league snapshot and does not rebuild hidden tabs or refresh league-wide feeds.
Current archetype effects are cached by their public data and rule inputs, so
multiple sessions do not repeat the same calculation; changed inputs invalidate it.

Games come from the ESPN regular-season schedule, even if no sportsbook
event is available. Team Projections retains games, including in-progress games,
until one hour after the ESPN scheduled tip (exclusive cutoff); canceled,
postponed, delayed, suspended or final games remain excluded. The list updates
on user interaction/refresh without adding an automatic rerun. Top Sportsbook
Edges retains its existing pregame-only eligibility.

When a pregame market-adjusted team projection is loaded, this session retains
the baseline, matchup and final player tables separately for that game and book.
After tip, if pregame lines are unavailable, Team Projections shows that saved
projection with its timestamp rather than using in-game odds. Snapshots expire
at the same one-hour cutoff and do not persist across sessions; without one,
the existing model-only fallback is clearly labeled.

Team calibration requires the same verified event, selected
book and fresh spread/total as the other pages. If unavailable, existing model
estimates remain visible with blank targets and an explanation. Missing minutes
blank the whole team's totals; a missing positive-minute player's stat blanks
that stat's total rather than displaying a misleading partial sum. Zero-minute
players are excluded. The existing explicit Refresh live data button updates
sources; no timed refresh or scroll-triggered rerun is added.

### Team rebounds with normalized offensive/defensive shares

The approved BOS–DET / PHI–NYK preview model now runs in Player vs Opponent,
Top Sportsbook Edges and Team Projections. Team Projections includes REB in its
adjustment breakdown, OREB/DREB in player contributions, and a separate expandable
table of rebound targets and opportunity pools. The historical input is the same
full 2025–26 regular-season player box-score archive used above; all appearances
count, with paired opponents and 82 games per team required.

The same calculation applies to each offense across all 30 teams.

1. Expected FGM = market team points / mean(team PTS/FGM, opponent allowed
   PTS/FGM), matching the existing assist/three-point calculation.
2. Expected FG misses = expected FGM × mean(team (FGA−FGM)/FGM, opponent
   allowed equivalent). Expected FT misses use (FTA−FTM)/FGM in the same way.
3. Credited player rebound pool = expected total misses × mean(team credited
   fraction, opponent allowed credited fraction). The historical fraction is
   (shooting team's player OREB + opposing player DREB) / (FG misses + FT misses).
4. Split the pool using 50% matchup history and 50% lineup strength. The
   historical share averages the shooting team's OREB share and the opponent's
   OREB share allowed. Sum each player's baseline rate × projected minutes
   before archetype adjustments. The lineup share is the offense's baseline
   OREB divided by that OREB plus the opponent's baseline DREB. Use the
   historical share alone if either 240-minute rotation lacks complete
   rebound estimates. The offense receives pool × share and the defense
   receives pool × (1−share). Repeat with the teams reversed for the other pool.
5. Allocate each team's OREB and DREB **separately**, using target × player's
   existing minute/archetype-adjusted component / team sum of that component.
   This equals applying individual archetype modifiers divided by the team's
   baseline-component-weighted modifier. Common effects cancel; relative
   offensive and defensive archetype differences remain.

Final REB = adjusted OREB + adjusted DREB; final PRA = existing calibrated PTS +
adjusted REB + existing calibrated AST. Points, assists, shooting, steals,
blocks, turnovers, minutes and manual archetypes are unchanged by this step.
Ratings keep the original opponent-only REB/PRA effects; sportsbook projections,
edges and ranks use the updated totals. Downloads retain original components,
targets, factors, player shares and the opportunity inputs.

The credited fraction approximates non-reboundable free throws and dead-ball
or team rebounds from box scores. Expected misses only determine pool size.
This calculation uses the existing season weights and requires no sportsbook
rebound-total inputs.

Both fresh, verified market team point totals are required, including in a
single-team player preview, because defensive rebounds come from the opponent's
misses. Missing rates, invalid minutes or incomplete positive-minute
OREB/DREB/REB/PTS/AST coverage retain that team's existing rebounds and PRA
atomically with an explanation. Another team's valid allocation can still run.
Zero-minute players receive no allocation. Rotation changes update both teams'
targets. The single-player minutes slider keeps the game rotation fixed and
reallocates the individual shares within those targets. The existing
explicit refresh policy and workbook import/publish requirements still apply.


### Game-specific approved minutes (October 20, 2026)

Open **Data & connections** below the tabs and choose **Import Approved Minutes**. Upload the
JSON produced by the NBA model’s **Download Approved Minutes** button after
explicitly approving both teams in every game on that day. The validated file is
saved in this browser's local storage and restored after refresh, reopening the
app, or an app reboot. Another browser/profile needs its own import. Already-open
tabs synchronize on browser storage changes and recheck when focused or made
visible. Only a changed file triggers a rerun; there is no refresh timer. A tab
cannot replay its old acknowledged upload over a newer saved rotation. External
updates and clears are validated and invalidate the same player-slider and team
snapshot caches as a new upload. Team Projections displays saved-rotation coverage
for the entire selected slate and lists every uncovered game. The file is never committed,
publicly shared, or written over the baseline workbook. No new credentials or
shared data store are required. A visible banner names the active date and source;
the team and sportsbook pages also show each game's minute sources and totals.

The importer checks the bundle checksum, season/date, pairings, two approvals
per game, unique player IDs, 240 minutes and five starters per team, and roster
coverage for all players receiving minutes. Extra zero-minute NBA roster rows
are allowed; prop-only players on an approved team receive zero. Unknown active
players block the import with a specific name/ID. A checksum detects accidental
edits; it is not a cryptographic identity/signature or a live approval check.
After import, active players missing stat baselines or archetypes are listed
under **Players needing projection data**. Unclassified players prefer available
RotoWire rates scaled to approved minutes; if no RotoWire row exists, a valid
historical baseline is retained. An unassigned archetype side retains baseline
production without an opponent multiplier. Known archetype sides still receive
their usual effects. These contributions remain in team calibration and normalized
shares; no player is silently dropped. Missing *statistical* baselines without
a supported, flagged archetype estimate still block complete team totals. Unclassified players have no matchup rating and do not enter
the top-edge rankings. Importing minutes never creates or overwrites archetypes.

The October 20 fallback update adds seven rows from the already authorized
October 16 RotoWire export. Source hashes and covered player IDs are recorded in
`data/rotowire_source.json`. A zero-minute or missing RotoWire projection cannot
supply per-minute rates; it is never treated as a prediction of zero production
at positive approved minutes. Private user-amended rotations retain the source
bundle and explicit adjustment provenance and remain outside the repository.

Approved minutes apply only to the exact Eastern-calendar-date matchup and
supersede workbook/season-average minutes, preserving exact decimals. Stat rates,
injury policy, archetypes and market formulas are unchanged. All four projection
views use the imported allocation; manual player-preview sliders still work. A
new import clears previous slider edits and cached team snapshots. Removing an
uploaded file or clicking **Clear saved minutes** clears the browser copy and
restores the automatic baseline. Restored data goes through the same complete
validation as uploads. Projections wait for restoration before rendering; invalid
saved/replacement data pauses projections rather than silently ranking props with
old minutes. If browser storage is blocked, a visible warning explains that an
upload will only last for that session. A file cannot detect subsequent changes
in the NBA model: download and import a fresh file after reapproving.

Validation: `../app-check-env/bin/python -m unittest discover -s tests -q`.
Browser-storage behavior: `node --test tests/test_approved_minutes_storage.mjs`.


## Temporary archetype-average statistical profiles (October 24, 2026)

When a player has no usable historical or RotoWire profile and current-season
stats are not yet eligible, `archetype_fallback.py` supplies an explicitly labelled
estimate from players with the same assigned archetypes. Offensive roles supply
PTS, AST, OREB, shooting and TOV; defensive roles supply DREB, STL, BLK and PF.
Each donor contributes equally to the mean of historical per-minute rates. A side
requires at least three distinct historical players with a complete, finite,
nonnegative stat vector. Forecasts and synthetic profiles are excluded as donors.
Both sides must qualify; no roles or observations are invented. REB = OREB + DREB
and PRA = PTS + REB + AST. The approved minutes stay unchanged.

Priors are built once from the league roster and reused in all game and individual
previews, so filtering the displayed team or player cannot change the estimate.
Individual historical/RotoWire profiles take precedence. Once current-season
stats become eligible under the existing team-game-five rule, a player without
an individual prior uses those observations directly; the synthetic estimate is
never blended into or saved as historical evidence. Other players' profiles and
the existing team adjustment formulas are unchanged.

The player row and detailed preview identify the temporary baseline and donor
counts. Team totals and their CSV carry `Stat coverage` and `Estimated players`;
a visible warning names every active estimated player and their combined minutes.
Approved-import coverage also flags the missing individual profile. Remaining
unresolved gaps name the affected players and fields and still leave totals blank.
Zero-minute players do not make a team provisional. Estimated players remain
excluded from top sportsbook-edge rankings until individual stats are available.

Cleveland's Mario Hezonja lacks an individual statistical profile, which previously
left all eight team totals blank when he received minutes. His assigned Catch &
Shoot Wing and Non-POA Wing roles now provide a temporary estimate; other players
retain their original individual baseline profiles. Regression coverage uses a
synthetic 240-minute rotation with Hezonja at 20 minutes against Brooklyn.
The existing points, assist, three-point and rebound team adjustments can then
calibrate the complete rotation. No saved minutes, archetypes or source stats are
changed. This release publishes the previously local fallback to the hosted app.

## Opinions

Open **Opinions** or use `?view=opinions` to review research by slate, game and player.
The public **NBA Prop Opinions** List uses X's embedded timeline in an isolated
frame. **View List on X** opens a regular tab when clicked. Chrome also offers
**Open link in split view** on right-click. If X fails to render
within ten seconds, the frame collapses and **Retry** reloads only the widget.
Manage the public membership on X. Only public List information is included
in the widget. It cannot access the dashboard's private browser storage.

Save your own handles under **X accounts** for imports and optional Latest
and slate-date searches. These searches send the handles to X when opened.
Changing the saved handles leaves the public List unchanged. Copy posts with their
handles and review the suggested fields before saving. Use
manual entry for image-only picks. For ETR and YouTube, add a reference link
and a note, or paste a matchup excerpt or transcript to extract up to two
relevant sentences for review. The app does not fetch articles, videos or posts.

The browser stores handles and approved entries for this site and profile.
Clearing site data removes them. No opinions enter projection calculations,
rankings, exports or card sends. Counts compare only visible entries on the
same game, player, stat and line, with the latest position per source.
Only plays count. A newer lean supersedes an older play. General context
stays separate. Linked X posts use the time encoded in the post ID when
available. Other entries show when they were added.

## Responsive projection tabs (October 26, 2026)

The November 26 speed audit moved automatic NBA-model minutes sync and official
injury-report downloads off the UI thread. A slow or failed refresh retains the
last verified result and its original source timestamp. Repeated interactions
share one pending request per source instead of starting duplicate downloads.
Minutes requests remain roughly once a minute; the small connection fragment
checks for completed work every five seconds. Injury requests remain four minutes
apart and the alert fragment checks for completed work every 15 seconds. Existing
report-age and robust-play checks still reject expired/unverified evidence.
On a new connection, projections wait for the first verified minutes result.
Network workers never read or mutate Streamlit session state. Only a changed
rotation rebuilds the projection snapshot; routine polling leaves the other tabs
and manual minute controls alone.

Each tab now runs in its own Streamlit fragment. Changing a player, opponent,
sportsbook or minutes slider recalculates only Player vs Opponent. It reuses the
loaded league records, statistical baselines and matchup history rather than
starting another league-wide download when the five-minute data cache expires.
Filters in the other tabs likewise rerun only their own view. The tab layout,
projection formulas, manual archetypes and approved-minutes precedence are unchanged.

**Refresh live data** still clears the live feed caches and rebuilds all views.
Importing or clearing minutes, or changing a RotoWire upload, rebuilds the shared
snapshot and game projections. Selected-game schedule and sportsbook calls retain
their five-minute cache and normal event/quote-age checks; a new game or expired
feed cache can still require a short network wait. Initial loading and an explicit
refresh still load the full dashboard.

Game switches also reuse private, bounded snapshots of rotation plans, robustness
checks and table/hover content when their inputs are identical. A changed price,
projection, source rotation, injury report or verified passing sample invalidates
its result. Source age boundaries are checked on every interaction, including the
exact moment a minutes source or injury report expires; caching does not extend
freshness or turn saved Tabs minutes into a live verification. Multiple props for
one player share their role scenario calculation. **Refresh review checks** clears
the review and rotation caches. The first visit to a game still calculates its
projections and may fetch odds. No projection formulas or selection rules change.

`tests/test_dashboard_fragments.py` exercises actual fragment-scoped reruns with
external feeds stubbed: player changes do not refetch league data or execute hidden
tabs, manual minutes still recalculate and reset, Refresh rebuilds all tabs, and a
replacement approved import changes the game projections instead of reusing old
minutes. The test runner supplies fragment IDs because Streamlit 1.53 AppTest
normally sends full-script reruns.

## Schedule recovery (October 27, 2026)

Daily ESPN scoreboard requests retry once after a network or invalid-response
failure. Responses must contain a valid event list, the requested season and
Eastern schedule date, and complete regular-season matchups. Late games after
midnight UTC retain their correct US schedule date. Verified empty slates remain
empty; failed requests no longer display the misleading "No upcoming games"
message.

Today's Best Matchups, Team Projections and Top Sportsbook Edges each provide a
**Retry schedule** button on failure and **Reload schedule** after success. These
clear only the selected date's schedule cache and rerun the current tab, preserving
the loaded player data and approved minutes. The existing five-minute schedule
cache, regular-season filtering and game-retention rules still apply.

If both attempts fail, all three pages now share a **last verified schedule**
backup, retained for at most **30 minutes from its original verification**.
The page labels the backup and its timestamp and still offers Retry schedule.
The backup is held in application memory across tab changes, browser sessions and
normal feed-cache clears; it does not survive a server restart. It contains only
public schedule data, keyed by season and date. Re-reading a cached schedule does
not extend its lifetime. A newer verified empty slate or updated game status
replaces the previous version. Without a recent backup, the unavailable message
still appears. Team Projections retains its one-hour post-tip cutoff; sportsbook
event matching and quote freshness checks continue to apply. Recent postponements
may be absent during the brief backup window, as indicated on the page.
Backup schedules cannot admit sportsbook games after the schedule's tip time,
even if a book lists a slightly later start; a fresh schedule is required then.

`tests/test_schedule_feed.py` checks bounded retries, malformed and mismatched
responses, late games, and legitimate empty/completed slates. The dashboard
fragment test verifies recovery without a league-wide reload or a false empty-slate
message, including Team Projections rendering a verified backup during an outage.

## Stronger steals and blocks shrinkage (October 27, 2026)

STL and BLK opponent effects now use **20 neutral prior appearances instead of 3**.
The 10-appearance recency half-life and per-36 archetype baseline are unchanged:
the weighted sum of percentage deviations is divided by `20 + sum(weights)`.
All other categories retain their existing three-appearance prior and decay.
The extra prior weight is not included in displayed matchup sample counts.

The shared calculation feeds Player vs Opponent and Top Sportsbook Edges, including
their matchup ratings, percentages and downloads. Best Matchups and Team Projections
use the same effects for consistency. Both historical and current-season opponent
samples use the new prior; the October 28 season blend above replaces the earlier game-5 switch. Turning off
opponent adjustments still returns the individual baseline. Manual archetypes,
approved minutes, player baseline rates, and team-level PTS/AST/3PM/REB adjustments
are unchanged. The historical-effect cache includes the calculation source hash,
so this release cannot reuse the old three-sample STL/BLK effects.

The user approved the previously tested `shrink20` candidate. In the offline
2025–26 study (5,716 eligible appearances / 335 March–April held-out games), it
reduced Poisson deviance versus the former method by 1.76% for STL and 2.06% for
BLK. These are conditional one-season results using observed minutes and fixed
approved archetypes, not betting returns or a test of the current-season reset.
Tests cover the exact weighting, positive/negative effects across both seasons,
missing observations, and matching values/ratings in the two requested app pages.

## Actual stats replace rookie estimates (October 27, 2026)

Players using RotoWire or temporary archetype profiles, and players without a
statistical profile, now use **actual current-season per-minute rates from their
first verified regular-season appearance**. This includes rookies and returning
players who needed an estimated baseline. The game-five gate and 200-minute
synthetic blend no longer apply to these players. Actual rates scale to the
existing approved, manual, workbook or season-average minutes; observed zero
production remains zero. A player's missing or invalid actual stat category can
still use its existing labeled estimate, while an unavailable category without
an estimate stays blank. Players without a matched appearance retain their
existing fallback. No new statistical values or archetypes are invented.

ESPN player summaries must match the 2026–27 regular season (end year 2027,
season type 2), with positive observed minutes and appearances, a positive
verified team game count and an unambiguous player match. The same validated
feed supplies all tabs; use **Refresh live data** to pick up subsequent games.
Player vs Opponent shows the actual sample's appearances and minutes, plus any
categories still filled by estimates. Pure actual profiles stop carrying the
temporary-archetype flag; any remaining archetype-estimated categories retain
that flag and the existing edge-ranking exclusion.

Players using actual historical baselines keep the original game-five switch
and historical prior blend (with the November 3 STL/BLK exception below). Manual archetypes, approved-minute priority, opponent
archetype adjustments (including STL/BLK shrinkage), and team PTS/AST/3PM/REB
calibration are unchanged. The new rates flow through Player vs Opponent,
Today's Best Matchups, Top Sportsbook Edges and Team Projections; PRA continues
to use final PTS + REB + AST. Team calibration can redistribute projections
across teammates when one player's baseline changes.

The October 27 audit fetched all 30 teams and 406 player summaries without feed
errors. It transitioned 54 estimated baselines and 9 previously blank profiles
to complete actual rates; none of those 63 required category-level estimates in
that snapshot. This is a data-coverage check, not an accuracy or betting test.
Tests verify first-appearance priority, genuine zero stats, category fallback,
ambiguous/invalid samples, preserved minutes and manual roles, unchanged veteran
blending, and consistent rookie values across individual, edge and team views.

## Approved early-season archetypes (October 27, 2026)

The user accepted all 19 provisional players from the current-stat review, with
these corrections: Nate Ament and Carter Bryant → Spot-Up Role Player on offense;
Bryant and Alpha Diallo → POA Defender; Jonathan Mogbo → Big Wing Defender;
Jamison Battle → Non-POA Wing; Christian Anderson → Non POA Guard;
Trevon Brazile → High Stock + D. Other proposed assignments for those 19 stay as
reviewed. All 42 players in that review now have both roles.

The remaining 23 players had fewer than 20 observed minutes. Their user-approved
offensive default is Spot-Up Role Player, except Baba Miller, Koa Peat and Zuby
Ejiofor → Athletic Roll Man; Hannes Steinbach, Tarris Reed Jr. and Nick Martinelli
→ Traditional Center; Chris Cenac Jr. → Stretch Big; Ebuka Okorie → Primary Ball
Handler. "Role player" and "Traditional Big" use the existing model labels
Spot-Up Role Player and Traditional Center.

For those 23, defensive defaults follow the verified ESPN roster positions shown
in the review: G → Non POA Guard; F → Non-POA Wing; C → Turtles. These are coarse
roster positions, independent of offensive archetype. Thus Steinbach, Cenac and
Martinelli (listed F) receive Non-POA Wing; Reed (C) receives Turtles. Jett Howard
and Kobe Brown are listed G and receive Non POA Guard. These position-based
defaults are user-directed placeholders, not confident inferences from tiny
samples. The 19 provisional proposals used the October 27 actual regular-season
snapshot (18:21 UTC) and reduced box-score/size features; no tracking, matchup or
mobility data was fabricated.

`data/audit/rookie_roles_approved_2026-10-27.csv` records all 42 approvals, observed
minutes, roster positions, old roles, reasons and prior override status. They are
saved as manual overrides, taking precedence over later clustering or reviews.
All 131 previous player-side manual overrides remain intact, including Pickett's
existing defensive role; 83 new player-side overrides were added. Non-target
roles, saved minutes and historical reference data are unchanged.

`data/current_season_baselines.json` preserves the previously approved 63-player
actual-stat cohort for 2026–27. Assigning a formerly missing role cannot silently
restore a historical or estimated baseline. Verified positive current-season
appearances are still required, and missing categories retain labeled fallback.
Other historical players retain their existing transition rules. Tests check
the explicit assignments, existing-override preservation, stale-export repair,
future bootstrap regeneration and actual-rate priority after role assignment.

### Five additional Denver reserves

Cam Whitmore, DaRon Holmes II, KJ Simpson, Ryan Nembhard and Zeke Nnaji were outside
the 63-player actual-baseline review. They had historical profiles but zero saved
workbook minutes, so the original bootstrap's positive-minute role fallback left
them unassigned. At the user's request they now have explicit overrides:

| Player | Offense | Defense |
| --- | --- | --- |
| Cam Whitmore | High Usage Wing | Non-POA Wing |
| DaRon Holmes II | Stretch Big | Turtles |
| KJ Simpson | Secondary Playmaker | POA Defender |
| Ryan Nembhard | Primary Ball Handler | Non POA Guard |
| Zeke Nnaji | Athletic Roll Man | Turtles |

These assignments use the archived historical feature profiles, not confident
inferences from a handful of current-season minutes. Holmes's perimeter-heavy
big profile supports Stretch Big; his defense uses the user's conservative
center default, Turtles. Nembhard's Non POA Guard agrees with the named centroid.
The other roles retain the named historical assignments. Exact supporting rates
and reasons are in `data/audit/reserve_roles_approved_2026-10-27.csv`.
The previous 214 player-side overrides remain unchanged. These ten new overrides
survive zero minutes, stale exports and future bootstrap runs; no saved minutes
or statistical baselines were changed.

### Complete roster coverage, including zero-minute reserves

The October 27 league audit filled 343 missing player-side roles across 176
players, all with zero saved workbook minutes. All 541 players in the model now
have named offensive and defensive archetypes. All existing assigned sides and
all 224 player-side manual overrides remain unchanged; the manual override file
is byte-for-byte preserved. Saved team affiliations and minutes are unchanged.

`archetype_league_reviews.csv` records the assignments, reasons, evidence sources,
confidence, prior labels and positions. Reviews use 85 archived feature profiles,
28 prior-season box-score profiles, 12 official NBA draft profiles and two official
college profiles. The remaining 49 use conservative position defaults. Overall,
114 players remain provisional because their NBA role evidence is limited; these
are explicit judgments, not tracking observations or a fresh league-wide fit.
Spot-Up Role Player remains the model's complementary offensive bucket, including
cutters; default defense is Non POA Guard, Non-POA Wing, or Turtles. Documented
playing-style evidence can supersede a coarse roster G/F/C designation.

The bootstrap no longer requires positive projected minutes to recover a real
historical named role. Explicit league reviews also repair stale exports at the
live-app boundary and survive future regeneration. They sit below manual
overrides; no previous review or override was replaced. The >10-minute training
cutoff remains separate. The matchup cache includes the new review file's hash.

`data/audit/league_roster_before_2026-10-27.csv` and
`data/audit/league_coverage_manifest.json` make the preservation checks reproducible.
Tests cover all 541 roles, every previously assigned side, manual precedence,
zero-minute regeneration, the historical fallback without a review, and unchanged
reference observations. Historical profile fields remain blank where data is
absent; assignments do not fabricate box scores or tracking statistics.

The frozen October 27 projection check found no changes to minutes or numerical
baseline projections. Assigning roles does enable existing fallback behavior:
27 zero-minute players gain a labeled archetype-average profile; 16 zero-minute
players with real prior-season stats return from RotoWire to that historical
baseline. No current-season actual baseline reverted. Once these players receive
minutes, their assigned archetypes affect matchup adjustments, and newly labeled
historical appearances can contribute to opponents' archetype samples.

### October 27 progressive-rate rollout validation

Tests cover team-specific prior weights, 0/1/3/4/10/20/82-game boundaries,
partial-feed fallback, player appearances versus team games, attempt-based
allocation, normalized archetype effects, preserved shooting percentages,
zero-make shooters, missed-shot pool conservation and PRA reconciliation.
Streamlit fragment tests verify identical player values on all four projection
pages with fresh mocked spreads/totals and a nontrivial current-season blend.
The Today's Best Matchups sportsbook selector defaults to FanDuel; pages agree
when game, book, minutes and snapshot agree. Games without verified market
lines retain labeled matchup projections. No manual archetype files or saved
minutes are modified by this rollout.

### October 28 missing team-total fixes

After the opening minutes window, a reserve's explicitly saved zero minutes
remains zero when there are no matched season appearances. Current-season
minutes, approved game minutes and manual adjustments still take precedence.
Positive or unknown saved minutes without current appearances remain unresolved,
and team warnings name the players requiring an approved game allocation. Unknown
team records still pause automatic projections.

The MIA–ATL check exposed a separate gap: Atlanta had no current-season defensive
sample for Bobby Portis's assigned archetype. Missing matchup evidence now retains
the player's existing baseline for the affected categories before normal team
calibration, rather than deleting valid player production. Known matchup effects
still apply, including normalized team allocations and recalculated PRA. Missing
player stat rates themselves remain unavailable. This does not substitute last
season's opponent effect or change the game-five switch, smoothing, or archetypes.

`Matchup fallback stats` identifies affected categories; effect percentages remain
unavailable and sample counts remain actual observations. Player and team pages
explain the fallback. A player with incomplete matchup coverage has no matchup
rating and remains excluded from top sportsbook edges. Verified October 28
standings/player summaries and complete four-game MIA/ATL logs reproduce both
failures and confirm finite totals after the fixes. Regression tests cover zero
reserve minutes, override precedence, partial matchup coverage, preserved missing
stat rates, full team totals and Streamlit page rendering.

Saved-file banners now distinguish storage from active game coverage. When a
file's date or pairing does not cover the selected game, all projection views
explicitly warn that workbook/season-average minutes are being used. A saved
October 27 injury rotation cannot silently apply to October 28. Reusing a rotation
for another fixture requires an explicit approval/import for that fixture; the
original workbook and manual archetypes are unchanged. These notices do not
alter minutes selection or automatically carry injury decisions forward.

## Hybrid player-baseline prior for steals and blocks (November 3, 2026)

The approved October 30 study rule supplies the starting priors in the shared
projection builder (the appearance-based phaseout below supersedes constant priors):

- Players with **at least 500 actual NBA regular-season minutes in 2025–26** use
  a **1,000-minute prior** for STL and BLK.
- Players below 500, or without verified prior-season exposure, keep **200**.
- Before the appearance-based phaseout, current-season weight is
  `actual current minutes / (actual current minutes + prior)`.
  At 200 current minutes, an eligible veteran receives 16.7% current-season weight,
  versus 50% under the previous rule. The cutoff is inclusive and never rounded.

`data/player_rate_prior_minutes.json` contains exact prior-season minutes for 582
players, keyed by stable NBA player ID. It is generated from the same verified NBA
regular-season box-score archive as the approved study: 1,230 games, all 30 teams
with 82 games, unique player/game rows, all team stints combined. Whole seconds are
summed before converting to minutes. The file records source season, target season,
source URL and archive/manifest hashes; a mismatched season is rejected. Rounded
ESPN game minutes would incorrectly qualify Asa Newell (499:55 actual minutes) and
Ariel Hukporti (498:00); both correctly retain 200. Of the current 541 roster players,
356 meet the exposure cutoff; eligibility alone does not override baseline policy.

Rookies, estimated profiles and explicitly approved current-only players retain
first-appearance actual-rate priority. Historical baselines retain the game-five
transition. Before that transition, or without current observations, the prior rate
remains unchanged. Approved/manual minutes and all manual archetype overrides are
preserved. Projections carry prior-season exposure, selected STL/BLK prior minutes
and current-season weight for inspection. A zero prior in these diagnostic fields
means the actual-only policy is in effect or no historical profile is available.

Player vs Opponent, Today's Best Matchups, Top Sportsbook Edges, Team Projections
and the all-games player view share this calculation. The team snapshot key includes
this policy version so older saved pregame projections cannot silently undo it.
STL/BLK opponent effects use 20 neutral samples and a 10-appearance recency
half-life within each season. Their cross-season matchup prior is 20 games. PTS, AST, REB, 3PM,
PRA, experimental points probabilities and the 5% edge/ranking rules are unchanged;
STL/BLK edges can move because their projected averages change.

The historical hybrid study reduced Poisson deviance by 0.42% for steals and 0.38%
for blocks, with improvement in both evaluated seasons. Blocks' mean absolute error
increased slightly. The cutoff was selected using the same historical sample; these
results are not independent validation or a profitability claim. Regression checks
cover exact cutoff boundaries, missing exposure, rookie/current-only precedence,
minute overrides, unchanged non-STL/BLK outputs and agreement across app pages.

## Player baselines reach current-season-only after 20 appearances (November 3, 2026)

The user selected **20 completed player appearances**, not completed team games,
and explicitly retained the career 3P% policy. For a player with `g` appearances:

`effective prior minutes = starting prior × clip((20 − g) / 12, 0, 1)`

`current weight = actual season minutes / (actual season minutes + effective prior minutes)`

Starting priors remain 200 minutes for ordinary stat rates and 1,000 for STL/BLK
when prior-season exposure is at least 500 minutes (otherwise 200). The taper
keeps the existing early-season weights through eight appearances, then removes
historical influence continuously by 20. At 30 minutes per appearance:

| Appearances | Ordinary stats: this season | Eligible STL/BLK: this season |
|---|---:|---:|
| 8 | 54.5% | 19.4% |
| 10 | 64.3% | 26.5% |
| 15 | 84.4% | 51.9% |
| 19 | 97.2% | 87.2% |
| 20+ | 100% | 100% |

Weights use actual season minutes, independently of projected/approved minutes.
Veteran blending still starts after four completed team games; rookie and approved
actual-first policies remain intact. At the cutoff, valid actual rates are assigned
directly, so missing historical categories cannot contaminate them. Missing actual
categories retain a labeled existing fallback; missing appearances do not trigger
the phaseout. No rates or appearances are invented.

Three-point attempt volume follows this transition, while conversion accuracy
continues using the 200-attempt prior and at least 50% career weight all season.
Opponent smoothing, normalized archetype allocation, team-rate weights, minutes,
manual archetype overrides, probability methodology and 5% edge ranking rules are
unchanged. Changed player rates can change projected averages, probabilities and
edges; PRA is recomputed from final PTS + REB + AST.

All projection views share this builder. The policy version invalidates saved
pregame projection snapshots. Player diagnostics show appearances, ordinary and
STL/BLK current weights, and remaining prior minutes. Regression checks cover
every appearance count from 1–82, injury absences, the career shooting exception,
missing-category fallbacks, zero observations, approved minutes and shared page outputs.

## Optional recent-role comparison (November 5, 2026)

Player vs Opponent and Sportsbook Edges offer **Show recent-role comparison**,
off by default. It appends a recent projection, percentage change versus the
current model, and data/eligibility status for PTS, AST, 3PM and PRA. The existing
Projected column still drives sportsbook edges, 5% filters, rankings, experimental
points probabilities and prediction tracking. No comparison value replaces it.

The comparison uses the ten-appearance shot-volume/assist method from the offline
recency studies, after 20 positive-minute regular-season player appearances.
Exponential rates are weighted stat totals divided by weighted minutes; shooting
opportunity uses 2PA/3PA/FTA with unchanged conversion rates, including the
200-attempt career 3P% prior and at least 50% career weight. Only shot volume and
assist rates vary. REB/STL/BLK and other categories retain the current values;
PRA combines recent points/assists with current rebounds. The trial did not show
a clear overall accuracy gain and remains a comparison, not a recommended bet.

The whole active roster is reallocated before any player/stat filter. Current
team PTS, AST and 3PA totals stay fixed and existing normalized archetype effects
remain in the shares. Team expected makes can change with the shooter mix.
Teammates below the appearance cutoff retain their current rates but can have a
different final share when eligible teammates change. If no teammate qualifies,
the comparison is blank and labeled not active yet. Incomplete eligible-player
logs disable that team's comparison without changing its normal projections.
Threes stay blank when the comparison would exceed the player's points total.

Uses the already-loaded current-season box scores and player summaries. It makes
no new feed requests, stores no changes, and has no recurring refresh. Summary
appearance counts and stat totals must agree with the logs (allowing source
rounding); wrong-season, future and duplicate observations cannot enter the rate.
Manual/approved minutes and all manual archetypes remain unchanged. Tests cover
normalized allocation, fixed team targets, career accuracy, partial/early samples,
future data, zero-minute players, original edge/ranking values and fragment reruns.

### Today's Plays

The **⇄** control switches which side the Lo / Med / Hi controls save. It shows
that side's actual quoted odds before selection; switching alone does not save,
confirm, send, or remove a pick. Opposite-side picks are labeled **Your override**
in the shortlist with their negative model edge. Model projections, rankings,
and review flags remain based on the model's side. Missing opposite prices and
steals/blocks Unders worse than −160 cannot be selected. Jae sends still verify
the chosen side's exact line and price, with the existing 5¢ price-review rule.

Use the **Lo / Med / Hi checkboxes** in either team's Sportsbook Edges table to save a play at Low (5¢), Medium (10¢), or High (15¢) confidence. Only one can be selected per play. Checking another level updates confidence; unchecking the selected level removes the play. Existing saved selections appear checked, including legacy picks at Low. Confidence changes preserve the original saved line, price, projection and review/confirmation status. The shortlist is grouped by slate date in the same browser and persists on refresh. Changing a game's filters or its quoted price preserves the saved selection. A different line or sportsbook can be saved separately. Confirm, return to review, or remove a prop on **Today's Plays**.

Use **Copy table for Google Docs** and paste into a document with normal paste, or choose **Download Excel** for a dated, filterable workbook. Both exports include one row per saved pick on the selected slate, its review status, saved price, projection, edge, and a blank **Partner feedback** cell. Grant Editor access so partners can type in the column, or Commenter access for margin comments in Docs. Each export is a snapshot. Keep the copy containing your partners’ notes when you export again.

**Share app review link** publishes only the displayed date. Anyone with the review link can see those picks and post feedback on individual props. **Update shared list** publishes later edits to the same link. Use **Refresh feedback** on the owner page to read replies. Links expire seven days after the most recent publication. The owner's browser stores its private shortlist, publishing key and previously retrieved comments. Shared reviews and comments use SQLite in the app's temporary directory by default. If hosting resets that directory, the owner can republish from the original browser. Set `TODAYS_PLAYS_DB_PATH` to a persistent volume to retain feedback across redeployments. `NBA_PROPS_PUBLIC_URL` can override the production base URL for another deployment.


### In-season roster moves

Walter Clayton Jr. (NBA ID 1642383) uses his existing Secondary Playmaker and Pesky Guard profile for Dallas from October 21, 2026. He was off the NBA roster on October 19 and 20 after Memphis waived him. [Memphis waiver](https://www.nba.com/grizzlies/news/grizzlies-finalize-202627-opening-night-roster) · [Dallas signing](https://northernarizona.gleague.nba.com/news/mavericks-sign-walter-clayton-jr-to-two-way-contract)

Nique Clifford (NBA ID 1642363) belongs to OKC for NBA game dates from November 8, 2026. Earlier Sacramento rotations use his Sacramento membership. The same player ID carries his statistical history and reviewed roles across the trade. The minutes importer checks team membership on the slate date. [Oklahoma City’s transaction announcement](https://www.nba.com/thunder/news/nique-clifford-261108)

### Dashboard loading and refresh

The November 18 stability update pins Streamlit 1.67.0. This includes the upstream fixes for nested fragments executing twice during overlapping refreshes (the `edges_date` duplicate-key error) and nested content disappearing after a parent refresh. See the [official 2026 release notes](https://docs.streamlit.io/develop/quick-reference/release-notes/2026). Regression tests queue parent/child updates in both orders and verify that each renders once, including player/slider updates with their latest values.

Large prediction-history restores are compressed before crossing the browser connection. The server validates and restores the exact records, while IndexedDB remains the durable copy. Transfers that cannot fit safely fail without sending an oversized message or deleting history. This prevents saved history from closing the connection used by minutes sync.

The TabsNBA connection now owns a small independent refresh panel. New publication timestamps renew source freshness without rebuilding every projection page. Reordering otherwise identical Tabs rows does not trigger a server refresh. Changes to minutes, OUT status, scenario, roster coverage, or source eligibility still refresh the shared dashboard; disconnects and invalid/stale sources remain unchecked. CSV settings also refresh the shared model. These changes do not alter the projection formulas, manual overrides, saved minutes, shortlist, or edge ranking.

Today’s Plays and Archetypes open while league data loads. Player projections, matchup rankings, sportsbook edges and team totals reuse the current session’s game rosters and calculations. Changing a filter or sort can reuse work for the same inputs. Price freshness is checked before reusing odds-based results. Prediction tracking restores the season history once per tracking panel. Player and minutes changes synchronize new forecasts and corrected results. **Reload saved history** rereads the full browser history. Open **Show history and downloads** inside its panel to build the history table and exports.

The app checks completed-game counts against ESPN standings. It can reuse verified team summaries and completed-game lists for up to 30 minutes when a team’s count is unchanged. **Refresh live data** forces those feeds to be checked again. The November 12 box-score checkpoint includes 169 verified 2026–27 games. Only game IDs still listed as completed on the regular-season schedule are used. New or previously incomplete games are fetched and validated individually. The checkpoint’s coverage and checksum are in `data/game_logs_2027.csv.source.json`.

### Jae’s private daily cards

Today’s Plays offers **Related unders** for saved points, threes and PRA Unders.
Select any combination of the other points, P+R, P+A, threes and P+R+A categories
using checkboxes. Each option requires a fresh, unambiguous FanDuel main-market
Under quote for that exact player and game. Missing quotes are labeled; a moved
line is never silently substituted. These are optional lines to review, not
additional model-ranked edges. Existing main projections, saved terms and play-to
prices are unchanged. The private card connection supports these as separately
graded alternates, using their own final stats and first sent prices; the same
alternate selected from multiple main props counts once in the Alt Tracker.

In Today’s Plays, check **For Jae** beside each pick. Checking a box confirms that pick. The green send button shows the number selected for the slate and sends only when you click it. The send checks the current price for the confirmed side at FanDuel and the exact saved line, including picks originally saved at another book. Each dashboard slate date gets its own tab. Game, quote and send times use New York time (EST/EDT). Overs include a fresh, one-sided FanDuel alternate in the same row. For threes it is exactly one make higher. For points and rebounds, the FanDuel alternate prefers the next listed five-point or even-rebound milestone, then falls back to the nearest higher quoted line. Other stats use the nearest higher quoted line. Missing or stale prices remain unavailable. FanDuel alternates are overs. The first send freezes the quote and line. On a later send, a confirmed play with an edited confidence level updates its existing main play-to and break-even percentage from that frozen quote. Repeated sends preserve feedback, grading, alternate terms and the original timestamps. The daily Play to cell displays High in green, Medium in amber, or Low in gray. Changed lines, stale quotes and started games stay unsent. Choose Low (5¢), Medium (10¢), or High (15¢) to save a play from Top Sportsbook Edges. You can change that choice in Today’s Plays before sending. The main play-to price uses that many American odds ticks from the fresh FanDuel quote, counting even money once. At −110 the limits are −115, −120, and −125. Earlier saved picks default to Low. The daily card has one play-to, based on the original FanDuel price and the chosen confidence level. Each daily card sorts complete rows by Eastern tip-off, game and player after a send. Time cells display hours and minutes, with the date included for off-slate timestamps. The sheet keeps the full timestamps, original prices and unrounded probabilities.

**Alternate to shop** shows one pregame line per play. Shared FanDuel and Kalshi milestones come first, favoring five-point and even-rebound marks. For points overs, FanDuel’s Player Points X+ quote takes precedence when its individual player ladder also prices the same threshold. The feed combines both sections under player_points_alternate. Source market IDs distinguish the sections, and a 10+ milestone corresponds to Over 9.5. Conflicting prices inside a milestone stay unavailable. Prices for the same outcome are shown side by side, best gross payout first, using the Kalshi buy ask before fees. Under 9.5 is No on 10+. A separately labeled double-double may fill the slot on a rebound over near 10 when it offers coverage at both venues and no ordinary alternate is shared. A single available venue can also supply a quote. The alternate has no play-to.

For a new private Google Sheet, open **Extensions → Apps Script** and paste [the sheet connector](integrations/jae_sheet.gs). Run `setupCard` to initialize or upgrade all dated tabs, then deploy a **Web app**, executing as yourself with access **Anyone** so Streamlit can call it. The workbook itself stays restricted. Every request to the deployment requires the private write key, and the receiver only appends card rows to that workbook. Copy the **Web app URL** from **Deploy → Manage deployments**. Reload the sheet, choose **Jae card → Set deployed web app URL**, and paste that address. Then choose **Jae card → Show dashboard connection**. Paste the connection into **Today’s Plays → Connect Jae’s Google Sheet** in your own browser. Share the spreadsheet itself with Jae using Google’s Share button.

**Season ROI and overnight grading.** Add [the ROI module](integrations/jae_roi.gs) as a second file in the same bound Apps Script project. Run `setupRoiHome`, then `enableNightlyGrading` as the workbook owner. Home tracks each sent main pick at its frozen FanDuel odds. Positive odds risk one unit. Negative odds risk the absolute price divided by 100 to win one unit. Pushes count their full stake toward settled risk and earn zero net units. Explicit DNPs are void. ROI divides net units by settled risk and excludes open plays, voids and the partner split. Alt Tracker uses the same staking rule at each alternate’s own saved price. The cumulative chart follows both ledgers. Click a slate on Home for each final stat, grade and net units.

The hourly Google trigger checks between 9 p.m. and 10 a.m. Eastern, waits for the full NBA slate, retries missing boxes and revisits recent final scores. If ESPN blocks Google's servers, the workbook reads a public copy of scoreboard and final player stats from the dedicated `nba-final-scores` branch. The score publisher receives no private workbook data. The local nightly job can refresh the results branch; an approved GitHub Actions installation can host the same publisher if the computer is offline. To run an immediate check, use `checkRoiNow`.


### Automatic NBA-model minutes connection

Under **Link NBA model**, pair this browser once using the private minutes connection. Saved NBA-model approvals sync by exact game date, team and opponent once both teams are approved. The prop app checks the private feed every minute without refreshing the rest of the page unless a rotation changes. New approvals update every projection page, invalidate cached game projections and clear earlier preview-slider edits. Exact allocations and zero-minute exclusions take priority over workbook and season-average minutes; each approved team must total 240 minutes. Unapproved games retain the existing fallback and source labels.

The NBA model publishes while its minutes-review page is open. A newly saved approval supersedes the previous approval for that game; unsaved drafts do not. Keep that page open until its sync confirmation appears. The prop app can read the last published approvals while the NBA model is closed. A failed refresh shows a warning and keeps the last verified approvals in the current session. Disconnect to use the existing manual upload instead. The read connection is saved only in this browser; pair a new browser separately.

The private relay uses separate read/write credentials, authenticated HTTPS and checksums. It stores approvals outside the partner workbook. Credentials, game rotations and private relay code are not published to this repository. The existing importer validates roster membership, starters, dates, exclusions and minute totals before a received snapshot can replace current projections.

Linked approvals now resolve roster membership by NBA player ID plus the matching
profile/workbook name. An approved game rotation may put a known player on a new
team without requiring a code release for each roster move. That membership applies
only to the approved slate date; statistical history, archetypes, manual overrides
and baseline workbook minutes stay intact. For example, Kobe Bufkin's existing
profile can accompany his approved Utah rotation even though the preseason roster
lists New Orleans. This is the owner's game roster, not an inferred transaction date.

The full source checksum, both team approvals, 240-minute totals, five starters,
duplicate-player checks and out-player exclusions are still validated first.
A truly missing positive-minute profile or an identity conflict pauses only that
game, with its reason shown in **Minutes sync details** and on each projection page.
Other verified games continue loading. A rejected game cannot reuse an old projection
snapshot or silently fall back to season-average minutes. A later corrected approval
is checked on the next minute poll and resumes that game automatically. Structural
or transfer failures still retain the last verified session snapshot, or pause
numerical projections if none has been verified. Manual JSON uploads retain their
existing strict roster validation.

### Sportsbook Edges review flags — November 18

The live roster also includes `data/roster_additions.csv`: Leaky Black (SAC),
Norchad Omier (CLE), Graham Ike (GSW), and Tony Bradley (UTA), added November 18.
NBA identities/team sources and provisional role reasons are recorded in that file.
These additions do not replace existing profiles or manual overrides, or allocate
saved minutes. Their initial saved minutes are zero; exact-game approved rotations
and the session's Tabs blend supply their effective minutes. The usual current-season
ESPN summaries and historical NBA logs supply player rates. On November 18 all four
matched usable current-season summaries (9, 4, 11, and 8 appearances, respectively).
The existing explicitly labeled archetype fallback applies if individual data is
unavailable. The published roster file contains no paid Tabs projections.

The Tabs browser reader recognizes separate OUT badges even when rendered text
touches the player's name, excluding photo initials from names. Unmatched reserves
with explicit zero minutes do not block the entire team; unmatched positive-minute
players still do. Every positive player in the user's rotation still needs an
individually matched Tabs row. The PHI-only Labaron Philon Jr. name alias maps to
the existing Labaron Philon profile. No missing row is inferred to mean OUT.

Role badges explain the effect on the selected Over or Under in plain language,
show the recent-role projection, and state whether its directional edge still
clears the strict 5% cutoff. Unchecked categories say that the role could not be
assessed. Click a role badge to open **Technical details** for sample sizes and
the existing calculation. These display changes do not alter projections,
probabilities, rankings, review flags, or saved plays.

`edge_review.py` appends review evidence and scenario values without replacing model means,
probabilities, prices, EV or existing edge ordering. `edge_review.json` holds the initial,
unvalidated sensitivity thresholds. The default **All plays** view retains every eligible
row; **More robust plays**, **Waiting on news**, and **Needs review / unchecked** only filter
visibility. Click the orange **Minutes risk**, purple **ROLE** and blue **Q** badges for evidence.
A gray question mark means a check is unavailable, never that it passed.
The **History** badges are informational head-to-head signals using up to five
recent meetings from this season and last season, while playing for the current
team with at least ten minutes. At least three meetings are required. Red **History −**
requires at least 75% of results and the average to oppose today's recommended side;
green **History +** requires the same threshold in support of it. Pushes count in the
sample but support neither side. Compact 14px popups show MM/DD/YY dates, abbreviated
stats (Pts, Reb, Ast, 3PM, Stl, Blk, PRA), minutes and O/U/P against today's line.
The longer rules remain under Technical details. Other popup font sizes are unchanged.
These are comparisons to today's line, not historical bet results or a probability.
Missing stats, unverified player IDs and samples below three games do not produce a
warning or count as evidence supporting a bet. Prior-team games, future games and
conflicting duplicate box scores are excluded. Threes use actual makes for this
line comparison; the attempt-based matchup rating is unchanged. Public logs are
indexed once per dashboard data snapshot with no extra network requests. Projections,
probabilities, edge ordering, the More robust filter and saved plays are unchanged.
Selecting **More robust plays** reviews all verified upcoming games for the selected
date and sportsbook and shows one table, grouped by each player's strongest EV.
The full-slate count stays visible before player/stat/direction filters; game labels,
Lo/Med/Hi saves and full-projection cards retain their original event identity.
**Slate coverage and review details** lists per-game counts and unfinished checks;
failed feeds, blocked rotations and absent quotes are reported, never counted as passes.
Other review views keep the single-game selector. The full slate is loaded only when
the robust view is selected, reusing cached quotes and calculations. Main projections,
probabilities and review thresholds are unchanged.
The gray **Minutes unverified** badge explains when rotation or price data is incomplete.
The minutes popup shows the source-only projections and their EV at the original odds.
The full-rotation calculation sits under **Technical details**.
Injury popups group names by status and team, with one explanation per type of risk.
Own-player, opponent, teammate-absence, and possible-return risks remain separate so grouping
does not blur their different effects on an Over or Under.

- **Early injury alerts** use TabsNBA’s The Feed when Browser connection and injury
  alerts are enabled. They show separately while awaiting NBA confirmation, including
  before minutes are published. The NBA report remains the official injury input.
- **Minutes:** TabsNBA is the default independent comparison, via the prepared Chrome connector
  or a private CSV upload. [Connector 0.5.0](integrations/tabs_browser_connector/README.md)
  reads the signed-in page in the background in Chrome. Select a specific tab with the
  toolbar action to use a custom If/Then scenario. Click the action on the dashboard
  to return to automatic sync. If embedded access fails, one open Projections tab can
  supply the comparison. Multiple tabs require explicit selection.
  It refreshes the shared projection snapshot only
  when its contents change. The shared connection runs even with **Data & connections** collapsed.
  The CSV reads **Tabs Min**, never **My Min** or fantasy-platform player IDs. Match player,
  team, opponent and Eastern slate date; explicit browser OUT rows can supply zero, while
  absent CSV rows never imply zero. Live checks require a verified publication within two hours.
  A first read of a complete same-day rotation up to 12 hours old may be used as saved
  minutes only with explicit approval. Live checks remain pending.
  The last validated browser snapshot is backed up in the user's browser local storage and
  restored into their private Streamlit session; it is never bundled or globally cached.
  Backups are retained separately for each team and exact game date/opponent. Viewing one team
  in Tabs cannot replace the other teams' saved rotations. A partial player/search view, an
  unmapped active player or an older response cannot replace a complete saved rotation.
  The connection panel lists every stored team and timestamp; **View saved player minutes**
  shows the actual retained allocations. A disconnect, stale feed or invalid new read preserves that snapshot for the same game/date,
  including its original scenario, OUT statuses and timestamps. Refreshing the app also restores
  it. **Saved Tabs minutes** identifies retained data: projections keep the last valid blend,
  while the live minutes check remains pending and cannot qualify a play as more robust.
  Fresh valid data replaces the backup on reconnection; other dates cannot use it.
  See `integrations/tabs_browser_connector/README.md` for permissions and installation.
  A fresh, matched full rotation now blends 50/50 with the user's minutes, before player
  rates, matchup effects and normal team allocation, on all projection pages. If either
  source has a healthy player at zero, average both values normally: 8 and 0 become 4.
  Explicit Tabs **OUT** statuses and game-specific approved **Out/Doubtful** injury zeroes
  override the mean and stay at zero, even if the other source has not caught up. Healthy
  zero-minute reserves still average normally. Injury exclusions apply only to that approved
  date and opponent; a new healthy approval releases the restriction.
  Rebalance active minutes to 240, retaining injury zeroes and a 48-minute cap. Source
  totals within two minutes of 240 allow rounding reconciliation; larger gaps, unknown
  profiles or missing active players leave that team's original minutes in use and unchecked.
  Exception: if every supplied browser row is fresh and mapped, with known Projected/Out
  status, and its full team allocation totals exactly 240, an omitted player has an
  assumed zero allocation for Tabs only. This is labeled in **Tabs minutes basis**,
  never an injury designation. CSV omissions, stale/rejected rows and short rotations
  cannot use this inference. For example, Jalen Slawson’s 8 user minutes average with
  that inferred zero to 4, while other Pacers can complete their two-source checks.
  Saved user minutes are never overwritten. Source-only scenarios preserve the user's full
  rotation and TabsNBA's full rotation separately; rebuild incoming players from their real
  baseline rather than dividing a zero-minute projection.
  The orange flag means either rotation gives negative EV at the quoted price or
  assigns zero minutes. Exactly break-even does not trigger the warning. A zero-minute
  assignment gets no win probability, even on Unders. The popup compares both
  projections and their EV with the blended model. These full-rotation results can
  differ from the single-player Good-to minutes check.
- **Role:** require at least three recent and five preceding appearances, with 45/60 minimum
  minutes. Compare up to five recent with ten preceding games. Points use 2PA, 3PA and FTA at
  fixed shooting conversion; threes use 3PA; assists use the current 50/50 potential-assist / pass
  opportunity approach with daily NBA tracking verified against ESPN boxes. The scenario scales
  the player's allocation weight by recent/current-season opportunity rate, holding minutes,
  team targets and normalized archetype effects fixed. An adverse 10% window-to-window opportunity
  change or loss of the 5% edge triggers purple. Green **ROLE +** requires both a favorable
  trend of at least 10% (20% for rebounds) and a better estimate for the selected side at
  unchanged minutes. Neither badge changes projections, prices or rankings. Only active
  players contribute to scenario totals. A missing profile at zero minutes cannot block
  teammates. After a trade, team-specific summaries must match the current team's game
  count, minutes, attempts and assists. Earlier teams never fill the recent windows.
  Steal and block role checks remain unchecked.
  The assist-role review reuses the public per-game passing checkpoint in
  `data/review_passing_2026-27.csv.gz` after app restarts. The adjacent
  `.source.json` gives the last game date, row count and checksum.
  The passing job maintains the rolling copy on the `nba-review-passing`
  branch independently of grading. Each run reconciles NBA tracking against final
  ESPN boxes, checks every incomplete date in the last 14 days and rotates through
  older cached gaps. Up to five recent dates receive a second, sequential attempt
  with a 20-second timeout. Already verified records survive a partial response.
  If a recent final is missing, a recent slate falls below 90% coverage, or the
  first job fails, a second GitHub-hosted runner retries against the latest
  published copy. Manual and deployment runs also check the recovery job.
  The coverage alarm does not determine a player's eligibility. Neither job
  changes projections or publishes picks, odds or approved rotations.
  Active dashboard reads recheck a current backup after ten minutes, a lagging
  one after two minutes and an empty one after one minute. Refresh review checks
  requests an immediate background recheck. A failed download or checksum
  mismatch leaves the last verified copy available.
  Successful daily NBA responses are also saved atomically in the app's temporary
  cache as soon as the background request completes, even without another page rerun.
  The feed can reuse these on a process restart while checking for corrections;
  failed or empty refreshes never overwrite saved counts. A fresh cloud container
  can still lose temporary storage, so the bundled checkpoint remains the fallback.
  Each archived game is rechecked against the current player ID, game ID, Eastern date,
  assists and minutes; new or mismatched games request fresh NBA daily tracking in the
  background. Up to three missing passing-data games are allowed across the player's
  current-team season sample. The check uses only verified counts and their matching
  minutes, keeping the original recent/preceding appearance windows fixed. At least
  three verified recent and five verified preceding games, with 45/60 minutes, must
  remain; otherwise the check stays pending. Four or more missing games also stay
  pending. Missing games are never treated as zero or fabricated passing counts.
  When an ESPN team total disagrees with the individual lines, the box loader
  checks both teams against the NBA regular-season player log for that Eastern date.
  The final scores, matchup, complete player list, rounded minutes and every
  recorded counting stat must agree. The app can confirm previously checked
  games offline using the checksummed `data/game_logs_nba_<year>.csv.gz` file.
  An unresolved discrepancy still leaves the game out. The season appearance
  check and the original passing windows remain in effect.
  Passing coverage and recent/preceding potential-assist and pass rates appear in Technical
  details. Complete shooting fields are not required for an assist-only check. This checkpoint
  is used only for review flags and what-if scenarios, not production assists or team totals.
- **Recent rebounding trend:** compare total rebounds / total minutes in the last five
  positive-minute appearances with the preceding five to ten, on the current team and
  before tip-off. Require 45 recent / 60 preceding minutes, complete rebound records,
  and a positive preceding rate. A decline of at least 20% flags an Over; an increase
  of at least 20% flags an Under (equality counts). Recent-rate projection = recent
  REB/min × the player's projected minutes. Remaining edge uses the same book-implied
  total and bet direction. The combined comparison uses the stressed minutes instead.
  This simple comparison is not normalized back to the team's rebound target and adds
  no new opponent adjustment. It never replaces the main REB, PRA, probabilities, EV,
  or rankings. Other role checks remain unchanged. A flagged rebound trend cannot
  enter More robust plays; unflagged rebounds still need all other checks and scenario
  edges above 5%. Missing samples stay unchecked. Sample totals and the calculation
  are available under **Technical details** in the popup.
- **Injuries:** use both teams' matched official report, at most 30 minutes old. A key
  Questionable/Doubtful teammate flags Unders; an Over is flagged when that teammate is
  excluded (0 projected minutes) or their minutes are unknown. Positive projected minutes
  count as included, so that teammate alone does not flag an Over. This is a direction-aware
  screening rule, not proof that every absence helps an Over. The player's own Q/Doubtful
  status (even below the key-player threshold), unresolved key opponents, and Out players
  still assigned minutes flag both directions. Missing/stale reports remain unchecked.
  An unmatched **Out** player no longer makes the whole game unchecked when the exact
  game's complete approved 240-minute team rotation excludes him (omitted, or explicitly
  zero with no conflicting projected minutes). This also covers inactive players without
  prop-model profiles; it does not label them free agents or change any minutes. Unmatched
  Q/Doubtful names, ambiguous identities, incomplete reports, and missing/wrong-game
  approvals remain unchecked. Unresolved roster matches are named in the report summary.
  The banner immediately below the selected game lists key Q/Doubtful players and their
  statuses even when they do not flag a given bet; it follows game changes independently
  of the notification scope. Full verified alternative rotations are not yet supplied by
  the feed, so no numerical in/out projection is fabricated. No projections, PRA,
  probabilities, EV or original edge rankings change.
- **More robust:** the blended play must have positive EV and pass the minutes risk check.
  The blended play, both source rotations, role-only, and both source-plus-role scenarios
  must all retain a directional projection gap strictly greater than 5%, rounded consistently to two decimal places.
  Missing/stale sources, incomplete reports or adverse availability warnings prevent qualification.
  Passing this filter is not a calibrated win-confidence rating or demonstrated profitable rule.

Passing retrieval runs in the background when the Edges view needs it. The minutes connection
is shared across pages; changed input invalidates the game caches. Freshness is rechecked on
normal page renders. **Refresh review checks** reads completed results; missing Tabs inputs
retain the user's minutes with unchecked flags. Explicit player-slider overrides still apply
only to that individual preview. PRA and probabilities follow the new final projection.
**Tabs minutes last updated** appears above the plays in both game and full-slate views.
It reports the source publication time in Denver time for the exact dated matchup, identifies
saved/stale/partial/missing rotations, and offers per-team details for the full slate.
**Refresh Tabs minutes** asks the connector for the latest displayed data while preserving
the original publication time and previous backups.
**Open TabsNBA** opens the source site. CSV mode requires a new upload. Timestamp display updates
stay in the browser; changed allocations still use the existing shared projection refresh.
The downloadable review snapshot includes all scenario details for later comparison with results.
No picks are automatically sent, modified or graded by this feature.

Validation includes immutable original columns on the real five-game snapshot, full-rotation
scenario equivalence to the existing allocation pipeline, missing/stale/wrong-game sources,
Over/Under direction, equality at 5%, combined-stress failure, incomplete passing data, injury
uncertainty, and Streamlit filter reruns without probability recomputation.

### Recent similar-player matchup evidence (November 18, 2026)

Sportsbook Edges matchup ratings preview the three most recent other-player
appearances against that opponent with the same approved archetype. Click a rating
or **Show up to 10 performances** to pin the panel and expand to ten; use Close,
Escape or click outside to dismiss. Fewer available games are shown honestly.
Rows show the player, Eastern game date, actual minutes, category totals and usual
production at those minutes. Threes emphasize 3PA with 3PM alongside. Rebounds and
PRA retain separate offensive/defensive archetype populations for their components.

These are current-season completed box scores already loaded by the app, limited
to appearances with at least five minutes. The selected player's own games are
excluded. “Usual” uses only that peer's earlier current-season appearances, requiring
three earlier valid games for the statistic; missing results remain unavailable.
The full rating explanation stays under **Technical details**. Recent examples are
display-only: projections, ratings, season weights, probabilities and rankings are
unchanged. Evidence is indexed once per cached history refresh; hovering and
expanding perform no network request or model rerun.

Expanded matchup panels stay attached to the selected rating until dismissed or
another rating is explicitly clicked. Expansion updates the open panel in place;
passive hover over another row or team table cannot replace its archetype.

Hover, focus or click a **Min** value in either the game or all-slate Sportsbook
Edges table to see your projected minutes, TabsNBA's projected minutes, and the
minutes used by the model. Values come from the loaded game projection; the hover
does not fetch data or rerun calculations. Missing sources stay unavailable, valid
zeroes remain zero, and zeroes inferred from a complete Tabs rotation are labeled.
