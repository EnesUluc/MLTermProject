"""Run with python src/test_protocol.py. All observations below are synthetic."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import final as f


class ProtocolTests(unittest.TestCase):
    def test_unobserved_label_and_paired_intervals(self):
        df = f.pd.DataFrame({
            f.ID_COL: ["a","b","c","d"], f.GROUP_COL: ["X","X","Y","Y"],
            f.TARGET_COL: ["A","B","A","B"],
            "MLP": ["A","C","A","C"], "Majority": ["A"]*4,
            "LogReg11": ["A","C","A","C"]})
        with TemporaryDirectory() as folder:
            path = Path(folder)
            points = f.summarize(df, ["A","B","C"], path, 100)
            f.np.testing.assert_allclose(points[0], [.5,.5,.5])
            ci = f.pd.read_csv(path/"metrics.csv")
            delta = ci.loc[ci.comparison == "MLP minus LogReg11"]
            self.assertEqual(len(delta), 3)
            self.assertTrue((delta[["estimate","low95","high95"]] == 0).all().all())

    def test_lock_and_replay(self):
        with TemporaryDirectory() as tmp:
            lock = Path(tmp)/"protocol.json"
            out = Path(tmp)/"final"
            with patch.multiple(f, LOCK=lock, OUT=out), patch.object(
                    f,"load_clean_avonet",return_value=(None,None)), patch.object(
                    f,"create_family_holdout_split",return_value=(None,None)), patch.object(
                    f,"protocol",return_value={"labels":["A"]}) as spec, patch.object(
                    f,"predict_once",return_value=f.pd.DataFrame({"x":[1]})) as run, patch.object(
                    f,"summarize") as analyze:
                with patch.object(sys, "argv", ["final.py","freeze"]):
                    f.main()
                    with self.assertRaises(FileExistsError):
                        f.main()
                with patch.object(sys, "argv", ["final.py","evaluate"]):
                    spec.return_value = {"labels":["B"]}
                    with self.assertRaises(SystemExit):
                        f.main()
                    run.assert_not_called()
                    spec.return_value = {"labels":["A"]}
                    f.main()
                    with self.assertRaises(FileExistsError):
                        f.main()
                with patch.object(sys, "argv", ["final.py","report"]):
                    f.main()
                run.assert_called_once()
                self.assertEqual(analyze.call_count, 2)


if __name__ == "__main__":
    unittest.main()
