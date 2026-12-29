"""Render the selected page without rebuilding the shared model snapshot."""
import streamlit as st

from player_navigation import render_player_navigation, apply_pending_navigation

LABELS = ['Player vs Opponent', "🔥 Today's Best Matchups", '💰 Top Sportsbook Edges',
          "Today's Plays", '🏀 Team Projections', 'Archetypes', 'Role Changes', 'Opinions']
PAGE_KEY = 'projection_active_page'

# Detach only durable input values from Streamlit's hidden-widget cleanup.
# Buttons, table selections and component messages must retain their normal
# one-shot lifecycle, especially sending plays and applying imported minutes.
INPUT_KEYS = {
    'projection_team', 'projection_player', 'projection_opponent', 'projection_sportsbook',
    'opponent_adjustments', 'player_recent_role', 'matchup_date', 'matchup_book',
    'matchup_rank', 'matchup_samples', 'negative_matchups', 'edges_date', 'edges_book', 'edges_direction',
    'edges_player_search', 'edges_plays_only', 'edges_review_view', 'edges_recent_role',
    'edges_game', 'edges_extra_columns', 'injury_alert_scope', 'team_projection_date',
    'team_projection_book', 'team_projection_view', 'team_projection_game',
    'team_players_search', 'team_players_sort', 'team_players_include_zero',
    'archetype_team', 'archetype_rotation', 'opinions_date', 'show_defensive_recency_trial', 'defensive_recency_players',
    'defensive_recency_search', 'defensive_recency_history_documented',
}


def preserve_page_inputs(state):
    for key in list(state):
        note_input = key.startswith('defensive_recency_notes_') and key.endswith(('_team', '_note', '_source'))
        tracking_input = key.startswith('points_tracking_') and key.endswith(('_show_history', '_stat'))
        if key in INPUT_KEYS or note_input or tracking_input or key.startswith(('edges_stat_', 'player_minutes_', 'foul_line_')):
            state[key] = state[key]


@st.fragment(key='projection_pages')
def render_projection_pages(ui, roster, pages, background_edges=None):
    """Tab changes reuse closures over the same verified projection inputs.

    Today's Plays stays mounted so leaving its tab cannot interrupt a send or
    lose a response. Its existing visibility guard prevents hidden alt fetches.
    Other pages and their hourly timers exist only while selected.
    """
    preserve_page_inputs(st.session_state)
    render_player_navigation()
    revision = st.session_state.get('player_navigation_revision')
    apply_pending_navigation(st.session_state, roster)
    if st.session_state.get('player_navigation_revision') != revision:
        st.session_state[PAGE_KEY] = LABELS[0]
    initial = {'plays': LABELS[3], 'edges': LABELS[2], 'roles': LABELS[6],
               'opinions': LABELS[7]}.get(st.query_params.get('view', 'edges'))
    tabs = ui.tabs(LABELS, default=initial, key=PAGE_KEY, on_change='rerun')
    for index, (tab, render) in enumerate(zip(tabs, pages)):
        if tab.open or index == 3:
            with tab:
                render()
        elif index == 2 and background_edges is not None:
            # Keep injury popups/audio active while inspecting another page.
            # This is only the small alert fragment, never odds or edge checks.
            with tab:
                background_edges()
