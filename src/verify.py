"""Validate saved development outputs without loading AVONET or running a model."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

root = Path(__file__).resolve().parents[1] / "results"
tables = root / "tables"


def table(name, rows):
    data = pd.read_csv(tables / (name + ".csv"))
    if len(data) != rows or data.isna().any().any():
        raise ValueError("Unexpected row count or missing results in " + name)
    return data


split = table("split_summary", 10)
np.testing.assert_array_equal(split.Total_Count, split.Train_Count + split.Locked_Test_Count)
np.testing.assert_equal(split.Train_Count.sum(), 8957)
np.testing.assert_equal(split.Locked_Test_Count.sum(), 2042)
np.testing.assert_equal(table("training_audit", 1).species.iloc[0], 8957)
table("class_distribution", 10)
table("feature_summary", 11)
table("m2_baseline_cv_results", 8)
table("m3_controlled_experiments", 16)
folds = table("mlp_grouped_folds", 5)
np.testing.assert_equal(folds.species.sum(), 8957)
np.testing.assert_equal(folds.families.sum(), 191)
cm = table("oof_confusion", 10).iloc[:,1:].values
np.testing.assert_equal(cm.sum(), 8957)
per_class = table("mlp_oof", 12)
np.testing.assert_allclose(2*cm.diagonal()/(cm.sum(0)+cm.sum(1)), per_class["f1-score"][:10])
models = table("m3_model_comparison", 12)
np.testing.assert_allclose(models.Train_Macro_F1_Mean-models.Macro_F1_Mean,
                           models.Overfit_Gap, atol=.00011)
for i in range(1,8):
    figure, = (root/"figures").glob(f"fig{i}_*.png")
    with Image.open(figure) as image:
        image.verify()
print("PASS: development tables and seven figures")
print("Fixed MLP grouped Macro F1 (fold mean, population SD):",
      folds.macro_f1.mean(), folds.macro_f1.std(ddof=0))
print(models[models.CV_Scheme=="StratifiedGroupKFold"][["Model","Macro_F1_Mean","Best_Params"]].to_string(index=False))
