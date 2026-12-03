# YouTube Comment Sentiment: ML Experiments to Deployment

Sentiment classification of YouTube comments (positive / neutral / negative), taken step by step from preprocessing and a baseline model through structured experiments, class-imbalance handling and hyperparameter tuning, to a model packaged for deployment.

Built as a learning project to practise an end-to-end ML workflow with experiment tracking.

---

## Workflow

The `Notebook_Experiments/` folder is numbered in the order the work was done:

| Step | Notebook | What it covers |
|---|---|---|
| 1 | `Step1_yt_comment_prepProcessing` | Cleaning and normalising comments, exploratory analysis |
| 2–4 | `Step2_Building_Baseline_Model`, `Step3_experiment`, `Step4_ImproveBaseLine` | Baseline model, first tracked experiments, improving the baseline |
| 5–7 | `Step5`–`Step7` Experiments 1–3 | Vectoriser choices (bag-of-words vs TF-IDF, n-gram ranges, feature counts) |
| 8 | `Step8_Experiment4A`–`4G` | Handling class imbalance: class weights, undersampling, oversampling, SMOTE-ENN, ADASYN, and comparing models |
| 9–11 | `Step9`–`Step11` | Further experiments, a **data-leakage fix**, and the final improved setup |
| 12 | `Step12_ImprovementsInModel` | Hyperparameter tuning (Optuna) for LightGBM |
| 13–15 | `Step13_Word2Vec`, `Step14_CustomFeatures`, `Step15_Stacking` | Word2Vec embeddings, hand-crafted features, model stacking |
| 5.1 | `Step51_DeepLearning` | A deep-learning (PyTorch) comparison |
| 16 | `Step16_Model_Deployment` | Packaging the final TF-IDF + LightGBM model with a prediction function |

Experiments were tracked with **MLflow**. Confusion matrices for each imbalance strategy are in `Notebook_Images/`.

## Pipeline

The notebook work is being turned into a reproducible pipeline under `src/`, following the cookiecutter data-science layout:

```
src/data/data_ingestion.py       load and split data (test_size from params.yaml)
src/data/data_preprocessing.py   text cleaning
src/model/model_building.py      train the model
src/model/model_evaluation.py    evaluate and log metrics
src/model/register_model.py      register the model in MLflow
```

`dvc.yaml` defines the pipeline stages (data ingestion is wired up so far), and `params.yaml` holds the parameters.

## Run it

```bash
pip install -r requirements.txt
dvc repro            # runs the pipeline stages defined in dvc.yaml
```

To use MLflow tracking, set your tracking URI and credentials as environment variables in a local `.env` file (never committed).

## Tech

Python · scikit-learn · LightGBM · imbalanced-learn · Optuna · Word2Vec (gensim) · PyTorch · MLflow · DVC

## Status

The experiments are complete. Wiring every stage into `dvc.yaml` and adding tests are the next steps.
