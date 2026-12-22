"""Проверки временных границ, слияния и возвращения меток."""
import unittest
import numpy as np
import pandas as pd
from solution import NUM_COLS, preprocess, features, map_labels, merge_short, viterbi

class SolutionTests(unittest.TestCase):
    def test_grid_spatial_isolation_and_duplicate_time(self):
        df = pd.DataFrame({"ID":[1,2,3,4,5], "Time":pd.to_datetime([
            "2026-05-06 10:00:00","2026-05-06 10:00:00","2026-05-06 10:00:01",
            "2026-05-06 10:00:10","2026-05-06 10:02:00"])})
        for c in NUM_COLS:
            df[c] = [1.,3.,5.,9.,100.]
        grid = preprocess(df)
        self.assertEqual(grid.gap_id.tolist(), [0,0,0,1])
        self.assertEqual(grid.Depth.tolist(), [3.,6.,9.,100.])
        feat = features(grid)
        self.assertEqual(feat.shape[1],46)
        self.assertEqual(feat["d1_Depth"].iloc[-1],0.)
        self.assertEqual(map_labels(df,grid,np.array([0,1,2,3]))["class"].tolist(), [1,1,1,3,4])

    def test_merge_only_short_between_long_equal_runs(self):
        lab = np.array([0]*8+[1]*2+[0]*8+[2]*2+[3]*8)
        out = merge_short(lab,np.zeros(len(lab),dtype=int))
        self.assertTrue(np.all(out[:18]==0))
        self.assertTrue(np.all(out[18:]==lab[18:]))
        gaps = np.r_[np.zeros(10,dtype=int),np.ones(len(lab)-10,dtype=int)]
        self.assertTrue(np.array_equal(merge_short(lab,gaps),lab))
        tiny = np.array([0,1,0,1,0])
        self.assertTrue(np.array_equal(merge_short(tiny,np.zeros(len(tiny))),tiny))

    def test_viterbi(self):
        e=np.log([[.9,.1],[.4,.6],[.9,.1]])
        start=np.log([.5,.5]); trans=np.log([[.95,.05],[.05,.95]])
        self.assertEqual(viterbi(e,start,trans).tolist(),[0,0,0])

if __name__=="__main__":
    unittest.main()
