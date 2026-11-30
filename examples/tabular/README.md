# Tabular examples

These standalone examples train a clean model, then use it to generate cooked training and test inputs. Install the [root requirements](../../requirements.txt) before running them.

## CSV headers

Create `examples/tabular/data/` and put one CSV there per dataset. Column names are case-sensitive; extra columns not listed below are ignored.

| Dataset | CSV filename and source | Feature columns | Target columns |
| --- | --- | --- | --- |
| Pima Indians Diabetes (binary) | [`diabetes.csv`](https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv) | `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age` | `Outcome` (0/1) |
| Hepatitis C (multiclass) | Download [`hcvdat0.csv`](https://archive.ics.uci.edu/dataset/571/hcv%2Bdata) from UCI and rename it to `hepatitis_c.csv` | `Age, Sex, ALB, ALP, ALT, AST, BIL, CHE, CHOL, CREA, GGT, PROT` | `Category` (keep the original UCI category strings) |
| Systemic Diseases (multilabel) | `systemic_diseases.csv`, from an authorized [UK Biobank](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/) study cohort export | `Age, Gender, Ethnic, Cholesterol, HDL, Hyperlipidemia, BMI, DBP, SBP, Smoking, Hypertension, Diabetes, ASCVD, MI, Stroke, dem, PD` | `inciASCVD, inciMI, inciStroke, incidem, inciPD` (each 0/1) |

For Hepatitis C, keep the source `Sex` values `m` and `f`. For Systemic Diseases, the loader expects `Male`/`Female` for `Gender`, `Non-Whites`/`Whites` for `Ethnic`, and `yes`/`no` for `Hyperlipidemia`, `Hypertension`, `Diabetes`, and `Smoking`. Use a single `Smoking` column in the CSV; the historical model uses it twice internally. These scripts do not include or construct the study cohort.

## Running an example

From the repository root, run the matching pair:

```bash
python examples/tabular/train_diabetes.py
python examples/tabular/protect_diabetes.py --attack_type datacook

python examples/tabular/train_hepatitis_c.py
python examples/tabular/protect_hepatitis_c.py --attack_type datacook

python examples/tabular/train_systemic_diseases.py
python examples/tabular/protect_systemic_diseases.py --attack_type datacook
```

The training script writes a clean checkpoint beside the scripts. The protection script reads it and prints accuracy for the clean model on raw data and the protected model on both raw and cooked data. For Systemic Diseases these are subset accuracies: all five labels must match. The examples do not export AUC results. To try DataCook (Adv), set `--attack_type datacook-adv` in the second command.
