import unittest

import pandas as pd

from news_watch import watch_games


class NewsWatchTests(unittest.TestCase):
    def setUp(self):
        self.now = pd.Timestamp('2026-11-16T23:20:00Z')
        self.g = dict(Home='CHI', Away='ATL', GameTimeUTC=pd.Timestamp('2026-11-17T02:40Z'))
        self.rows = [dict(PLAYER_ID=1,PLAYER_NAME='Álex Guárd',TEAM_ABBREVIATION='ATL'),
                     dict(PLAYER_ID=2,PLAYER_NAME='Example Wing',TEAM_ABBREVIATION='CHI')]
        self.event = dict(player='Alex Guard', team='ATL', opponent='CHI', at='2026-11-16T23:17Z',
                          day='2026-11-16',status='Available')
        self.key = (self.now.date(),'ATL@CHI','ATL')

    def result(self, events=(), status=None, stamp='2026-11-16T23:15Z', **options):
        entry=dict(submitted=True,players={'Álex Guárd':status} if status else {})
        entry.update(options)
        report=(pd.Timestamp(stamp),'',{self.key:entry})
        data=watch_games([self.g,self.g],lambda day:pd.DataFrame(self.rows),report,list(events),self.now)
        self.assertEqual(len(data),1)
        self.assertEqual(data[0]['day'],'2026-11-16')
        self.assertNotIn('news',data[0]['players'][-1])
        return data[0]['players'][0].get('news')

    def test_either_source_and_later_correction(self):
        self.assertEqual(self.result([self.event], 'Questionable')['source'],'TabsNBA')
        self.assertEqual(self.result(status='Out')['status'],'Out')
        self.assertEqual(self.result([self.event],'Out','2026-11-16T23:19Z')['source'],'NBA')
        self.assertEqual(self.result([self.event],'Out',self.event['at'])['status'],'Conflicting reports')

    def test_no_clearance_from_omissions_stale_ambiguous_or_wrong_game(self):
        for changes in [dict(opponent='BOS'),dict(day='2026-11-15'),dict(team='DAL'),
                        dict(at='2026-11-16T22:49Z'),dict(at='2026-11-16T23:21Z')]:
            self.assertIsNone(self.result([dict(self.event,**changes)]))
        self.assertIsNone(self.result(status='Out',stamp='2026-11-16T22:49Z'))
        self.assertIsNone(self.result(status='Out',submitted=False))
        self.rows.insert(1,dict(self.rows[0],PLAYER_ID=3))
        self.assertIsNone(self.result([self.event],'Out'))

    def test_tip_ends_tracking(self):
        self.assertFalse(watch_games([self.g],lambda day:pd.DataFrame(self.rows),None,[self.event],self.g['GameTimeUTC']))
