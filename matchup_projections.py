"""Archetype-versus-opponent per-minute adjustments, with explicit sample counts."""
import json
import numpy as np
import pandas as pd
from live_projections import STAT_NAMES, name_key
from season_pipeline import ROOT, apply_overrides, load_rules
from archetype_model import assign_named_roles, validate_named_roles

OFF_STATS = ['PTS','AST','OREB','FGM','FGA','FG3M','FG3A','FTM','FTA','TOV']
DEF_STATS = ['DREB','STL','BLK','PF']
HEAT_STATS = ['PTS','AST','DREB','OREB','FG3M','FG3A','STL','BLK']
MATCHUP_PRIOR_GAMES = 10.
SCORING_MATCHUP_PRIOR_GAMES = 5.
MATCHUP_POLICY_VERSION = 'archetype-season-blend-pts-3pa-ast-reb-5-stl-blk-20-v3'
PRIOR_GAMES_BY_FIELD = {
    'Matchup prior games': MATCHUP_PRIOR_GAMES,
    'PTS/3PA matchup prior games': SCORING_MATCHUP_PRIOR_GAMES,
    'AST/REB matchup prior games': 5.,
    'STL/BLK matchup prior games': 20.,
}
PRIOR_FIELD_BY_STAT = {
    **dict.fromkeys(('PTS', 'FG3A', 'FG3M', '3PA', '3PM'), 'PTS/3PA matchup prior games'),
    **dict.fromkeys(('AST', 'OREB', 'DREB', 'REB'), 'AST/REB matchup prior games'),
    **dict.fromkeys(('STL', 'BLK'), 'STL/BLK matchup prior games'),
}
MATCHUP_METADATA = [*PRIOR_GAMES_BY_FIELD, 'Off prior samples', 'Off current samples',
                    'Def prior samples', 'Def current samples', 'Off current games', 'Def current games']


def assign_game_archetypes(logs, roster):
    """Current approved labels win; archived labels cover former NBA players."""
    rules = load_rules()
    features = json.loads((ROOT / 'clustering_features.json').read_text())
    # Former/low-minute players also need semantic roles before entering matchup
    # samples. Raw archived unnamed IDs must not form separate hidden groups.
    archives = []
    for side, filename in [('off','player_clusters_detailed.csv'),('def','def_player_clusters_detailed.csv')]:
        reference = pd.read_csv(ROOT / 'references' / filename)
        assigned, _ = assign_named_roles(reference, reference, features[f'cluster_players_{side}'],
                                         side, rules, apply_overrides, prior_mode=True)
        archives.append(assigned[['PLAYER_ID','PLAYER_NAME','Cluster']].rename(columns={'Cluster':f'{side.title()}Cluster'}))
    archived = archives[0].merge(archives[1][['PLAYER_ID','DefCluster']],on='PLAYER_ID',validate='one_to_one')
    # A low-minute player may lack a roster assignment but have real historical
    # features. Use that player's reviewed/named historical role for samples.
    labels = roster[['PLAYER_ID','PLAYER_NAME','OffCluster','DefCluster']].copy()
    historical = archived.set_index('PLAYER_ID')
    for kind in ['Off','Def']:
        labels[f'{kind}Cluster'] = labels[f'{kind}Cluster'].fillna(labels.PLAYER_ID.map(historical[f'{kind}Cluster']))
    archived = archived[~archived.PLAYER_ID.isin(roster.PLAYER_ID)]
    labels = pd.concat([labels,archived],ignore_index=True)
    for kind in ['Off','Def']:
        final = apply_overrides(labels.rename(columns={f'{kind}Cluster':'Cluster'}),kind.lower(),rules)
        validate_named_roles(final,kind.lower(),rules)
        labels[f'{kind}Cluster'] = final.Cluster
    keys = []
    for row in labels.itertuples():
        keys.append({'_key':name_key(row.PLAYER_NAME),'OffCluster':row.OffCluster,'DefCluster':row.DefCluster})
    for row in roster.itertuples():
        if hasattr(row,'WorkbookPlayerName'):
            finalized = labels.loc[labels.PLAYER_ID.eq(row.PLAYER_ID)].iloc[0]
            keys.append({'_key':name_key(row.WorkbookPlayerName),'OffCluster':finalized.OffCluster,'DefCluster':finalized.DefCluster})
    lookup = pd.DataFrame(keys).drop_duplicates()
    lookup = lookup[~lookup._key.duplicated(keep=False)]
    frame = logs.copy()
    frame['_key'] = frame.PLAYER_NAME.map(name_key)
    return frame.merge(lookup,on='_key',how='left',validate='many_to_one').drop(columns='_key')


RECENT_OPPONENT_GAMES = 5


def matchup_effects(logs, *, include_recent=False):
    """Mean player-game per-36 deviations shrunk toward an average matchup.

    STL/BLK use 20 neutral prior samples; all other stats retain three.
    Decay is unchanged. Counts are player-games, not games.
    Missing or zero cluster baselines produce unavailable effects, never invented zeroes.
    """
    effects = {}
    if include_recent:
        games = (logs[['Opponent', 'GAME_DATE', 'GAME_ID']].drop_duplicates()
                 .sort_values(['GAME_DATE', 'GAME_ID']).groupby('Opponent').tail(RECENT_OPPONENT_GAMES))
        recent_ids = games.groupby('Opponent').GAME_ID.agg(set).to_dict()
    valid = logs[logs.MIN.ge(5)].sort_values(['GAME_DATE','GAME_ID','ESPN_PLAYER_ID'])
    for kind,stats in [('Off',OFF_STATS),('Def',DEF_STATS)]:
        for cluster, group in valid.dropna(subset=[f'{kind}Cluster']).groupby(f'{kind}Cluster'):
            rates = group.reindex(columns=stats).div(group.MIN,axis=0)*36
            means = rates.mean().to_numpy()
            for opponent, opponent_rows in group.groupby('Opponent'):
                result = {'samples':len(opponent_rows), 'games':opponent_rows.GAME_ID.nunique(),
                          'stat_games':{}}
                if include_recent:
                    ids = recent_ids[opponent]
                    appearances = opponent_rows.index[opponent_rows.GAME_ID.isin(ids)]
                    observed = rates.loc[appearances].replace([np.inf, -np.inf], np.nan)
                    averages, counts = observed.mean(), observed.count()
                    result['recent'] = dict(games=len(ids), stats={
                        stat: (float(averages[stat]), int(counts[stat])) for stat in stats if counts[stat]})
                values_by_stat = rates.loc[opponent_rows.index].to_numpy(dtype=float).T
                game_ids = opponent_rows.GAME_ID.to_numpy()
                for stat, values, mean in zip(stats, values_by_stat, means):
                    finite = np.isfinite(values)
                    result['stat_games'][stat] = (result['games'] if finite.all() else
                                                  pd.unique(game_ids[finite & pd.notna(game_ids)]).size)
                    if not np.isfinite(mean) or mean <= 0:
                        result[stat] = np.nan
                        continue
                    differences = (values[~np.isnan(values)] / mean - 1) * 100
                    if not len(differences):
                        result[stat] = np.nan
                        continue
                    half_life = 15 if stat == 'AST' else 10 if stat in ['OREB','DREB','STL','BLK','PF'] else 999
                    weights = 0.5 ** (np.arange(len(differences)-1,-1,-1)/half_life)
                    neutral_samples = 20 if stat in ['STL','BLK'] else 3
                    result[stat] = float(np.dot(differences,weights)/(neutral_samples+weights.sum()))
                if kind == 'Off':
                    result['FG3M'] = result['FG3A']  # Preserve player's own 3P conversion rate.
                    result['stat_games']['FG3M'] = result['stat_games']['FG3A']
                effects[(kind,int(cluster),opponent)] = result
    return effects


def matchup_prior_games(stat):
    """FG3M inherits the opponent effect fitted to FG3A."""
    return PRIOR_GAMES_BY_FIELD[PRIOR_FIELD_BY_STAT.get(stat, 'Matchup prior games')]


def blend_matchup_effect(prior, current, stat, completed_games, prior_games=None):
    """Blend the two smoothed season effects using distinct games for this opponent, role and stat."""
    if prior_games is None:
        prior_games = matchup_prior_games(stat)
    if not np.isfinite(prior_games) or prior_games <= 0:
        raise ValueError('Matchup prior games must be positive')
    old, new = prior.get(stat, np.nan), current.get(stat, np.nan)
    completed = float(completed_games) if pd.notna(completed_games) else 0.
    games = current.get('stat_games', {}).get(stat, current.get('games', 0))
    games = max(0., min(float(games), completed)) if np.isfinite(completed) and np.isfinite(games) else 0.
    weight = games / (games + prior_games) if np.isfinite(new) and games > 0 else 0.
    if np.isfinite(old):
        return ((1-weight)*old + weight*new, weight, 'blend') if weight else (old, 0., 'prior')
    if weight:
        return weight*new, weight, 'current'
    return np.nan, 0., 'none'


def apply_matchup(baselines, roster, teams, prior_effects, current_effects, opponent=None):
    """Gradually blend matchup seasons; keep baselines for absent effects.

    Missing matchup evidence is not missing player production. Preserve the
    baseline only for affected stats, retaining unavailable percentages and
    real sample counts so these players cannot acquire invented matchup ratings.
    """
    clusters = roster.set_index('PLAYER_ID')
    counts = teams.set_index('TEAM_ABBREVIATION').GAMES_PLAYED.to_dict() if 'TEAM_ABBREVIATION' in teams else {}
    output = []
    for _,base in baselines.iterrows():
        row = base.to_dict()
        target = opponent or row.get('Opponent','')
        row['Opponent'] = target
        row.update(PRIOR_GAMES_BY_FIELD)
        # A missing profile uses the same baseline as an unassigned archetype.
        player = clusters.loc[row['PLAYER_ID']] if row['PLAYER_ID'] in clusters.index else None
        missing_role = False
        fallback_stats = []
        sources = set()
        for kind,stats in [('Off',OFF_STATS),('Def',DEF_STATS)]:
            cluster = player[f'{kind}Cluster'] if player is not None else np.nan
            unclassified = pd.isna(cluster)
            missing_role = missing_role or unclassified
            key = (kind,int(cluster),target) if pd.notna(cluster) else None
            prior, current = prior_effects.get(key,{}), current_effects.get(key,{})
            side_sources = set()
            for stat in stats:
                pct, weight, source = blend_matchup_effect(prior,current,stat,counts.get(target,0))
                side_sources.add(source)
                row[f'{stat} matchup current weight'] = weight
                row[f'Prior {stat} %'] = prior.get(stat,np.nan)
                row[f'Current {stat} %'] = current.get(stat,np.nan)
                row[f'{stat} %'] = pct
                row[f'Baseline {stat}'] = base.get(stat,np.nan)
                base_value = base.get(stat,np.nan)
                if unclassified or not np.isfinite(pct):
                    # Keep real baseline production in team shares without
                    # inventing an archetype, matchup effect or sample count.
                    row[stat] = max(0,base_value) if np.isfinite(base_value) else np.nan
                    if not unclassified:
                        fallback_stats.append(stat)
                else:
                    row[stat] = max(0,base_value*(1+pct/100)) if np.isfinite(pct) and np.isfinite(base_value) else np.nan
            sources.update(side_sources)
            row[f'{kind} prior samples'] = prior.get('samples',0) if side_sources & {'prior','blend'} else 0
            row[f'{kind} current samples'] = current.get('samples',0) if side_sources & {'current','blend'} else 0
            row[f'{kind} samples'] = row[f'{kind} prior samples'] + row[f'{kind} current samples']
            row[f'{kind} current games'] = current.get('games',0) if side_sources & {'current','blend'} else 0
        row['Matchup data'] = ('2025–26 + 2026–27 blend' if 'blend' in sources or {'prior','current'} <= sources
                               else '2025–26' if 'prior' in sources else
                               '2026–27 (shrunk toward neutral)' if 'current' in sources else 'Unavailable')
        row['Baseline REB'] = base.get('REB',np.nan)
        row['REB'] = row['OREB'] + row['DREB']
        row['PRA'] = row['PTS'] + row['REB'] + row['AST']
        row['Matchup fallback stats'] = ', '.join(fallback_stats)
        row['Matchup status'] = ('Baseline fallback — missing archetype' if missing_role else
            'Baseline fallback — missing matchup history' if fallback_stats else 'Available')
        output.append(row)
    return pd.DataFrame(output)


def prior_season_profiles(logs, roster):
    """Full previous regular-season per-game averages, matched without fuzzy guesses."""
    from live_projections import match_player_stats
    grouped = logs.groupby(['ESPN_PLAYER_ID','PLAYER_NAME'],as_index=False)
    profiles = grouped[['MIN',*STAT_NAMES]].mean()
    profiles['GP'] = grouped.size()['size']
    matched = match_player_stats(roster,profiles)
    return pd.DataFrame([{'PLAYER_ID':player_id,'MIN':row.MIN,
                          **{s:row[s] for s in STAT_NAMES},'BaselineLabel':'2025–26 full regular season'}
                         for player_id,row in matched.items()],columns=['PLAYER_ID','MIN',*STAT_NAMES,'BaselineLabel'])
