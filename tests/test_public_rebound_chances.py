import sys
from pathlib import Path
from unittest.mock import patch
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'integrations'))
from public_rebound_chances import enrich_boxes, reconcile
from public_opportunities import for_day


def boxes():
    return pd.DataFrame([
        dict(PLAYER_ID=1,GAME_ID=str(i),ESPN_PLAYER_ID='99',day=f'2026-11-{i:02d}',REB=6,MIN=30,
             FGM=4,FGA=10,FG3M=1,FG3A=3,FTM=2,FTA=2)
        for i in range(1,7)])


def test_reconcile_requires_date_minutes_rebounds_and_valid_chances():
    records=pd.DataFrame([dict(PLAYER_ID=1,GAME_ID=str(i),GAME_DATE=f'2026-11-{i:02d}',GP=1,MIN=30,REB=6,REB_CHANCES=10) for i in range(1,7)])
    records.loc[1,'GAME_DATE']='2026-11-01'
    records.loc[2,'MIN']=20
    records.loc[3,'REB']=5
    records.loc[4,'REB_CHANCES']=2
    records.loc[5,'GP']=2
    assert list(reconcile(records,boxes()).GAME_ID)==['1']


def test_missing_retries_preserve_verified_counts_and_never_add_future_data(tmp_path):
    frame=pd.DataFrame([dict(PLAYER_ID=1,GP=1,MIN=30,REB=6,REB_CHANCES=10)]).set_index('PLAYER_ID')
    with patch('public_rebound_chances.fetch_rebound_day',return_value=frame):
        enriched=enrich_boxes(boxes(),2027,tmp_path)
    with patch('public_rebound_chances.fetch_rebound_day',side_effect=RuntimeError('unavailable')):
        again=enrich_boxes(boxes(),2027,tmp_path)
    assert list(again.REB_CHANCES)==[10]*6
    passing=pd.DataFrame(columns=['PLAYER_ID','GAME_ID','day','AST','POTENTIAL_AST'])
    p=for_day('2026-11-06',(enriched,passing))[('6','99')]
    assert p['rebound_chances']==10
    assert p['prior_rebounding_games']==5
    assert p['prior_rebounds']==30
    assert p['prior_rebound_chances']==50
    assert p['prior_through']=='2026-11-05'
