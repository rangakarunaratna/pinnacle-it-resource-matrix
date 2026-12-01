# Pinnacle IT Resource Matrix: Guided Model Walkthrough and Blind Test

**MAIC01802 AI for IT Professionals, Assessment 2**
Hareen Ranga Karunaratna (Student ID 737219080)

This app runs the full analysis from the assessment live, one step per screen, with the same random seeds as the Colab notebook. It then tests the trained model blind on employees it has never seen, and compares the predictions with a separate answer key. All data is synthetic; no real employee data is used.

## For the examiner

1. Open the app link.
2. **Steps 1 to 8:** press **Run** on each screen, then **Next**. These steps load, cleanse and audit the 10,000 employee training dataset, train the Random Forest and KNN models, and show the evaluation charts, SHAP explanations, executive dashboard and employee explanations.
3. **Step 9:** upload `validation_set_B_2500_unlabelled.csv` (or press **Use Set B from this repository**). The app confirms the file has no answer column, then **Run blind prediction** predicts a pathway for all 2,500 employees.
4. **Step 10:** upload `validation_set_B_2500_answer_key.csv` (sent to you separately, not stored in this repository). The app shows the accuracy of both models, the confusion matrix, and precision, recall and F1 by pathway.

About 7.5% of the answer key labels were changed at random on purpose to represent borderline manager judgement, which limits the highest possible accuracy. The app shows this limit and the accuracy against the rule decisions before the noise. Because the labels come from the author's own rules, the test shows the model learned those rules; it is not evidence of accuracy on real employees.

## Files

| File | Purpose |
|---|---|
| `app.py` | The app screens (Streamlit) |
| `pipeline.py` | The analysis code, step by step, matching the Step 2 notebook (version 5.2) |
| `pinnacle_raw_it_resource_matrix_10000.csv` | Raw training data (10,120 rows, 10,000 unique), from `generate_pinnacle_it_matrix_v2.py`, seed 42 |
| `test_data/validation_set_B_2500_unlabelled.csv` | Set B: 2,500 new employees without the pathway column, from `generate_validation_5000.py`, seed 2026 |
| `requirements.txt` | Python libraries (scikit-learn fixed to the notebook version) |
| `.streamlit/config.toml` | Colour theme |

## Run on your own computer

```
pip install -r requirements.txt
streamlit run app.py
```
