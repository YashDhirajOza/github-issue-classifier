# GitHub issue priority classifier in Python

<p align="center"><img src="docs/banner.svg" alt="Issue triage: find the fire with machine learning" width="100%"></p>

It is Monday. There are 400 new issues. One says the database is losing data. The other 399 do not.

This project trains a model to read GitHub issues and sort them into **HIGH**, **MEDIUM** and **LOW** priority. (Yes, the repo name has a typo. It has been filed as LOW.)

## Try the trained model

A small model is included, so you can start straight away:

```bash
pip install pandas scikit-learn nltk matplotlib seaborn joblib
python -m nltk.downloader stopwords
```

```python
from train import GitHubIssueClassifier

clf = GitHubIssueClassifier()
clf.load_model("github_issue_classifier.pkl")
clf.predict_priority("App crashes on startup with data loss",
                     "Critical security vulnerability, production is down")
```

| Issue | Prediction | Confidence |
|---|---|---:|
| App crashes on startup with data loss | **HIGH** | 97% |
| Typo in docs | **LOW** | 91% |
| Add dark mode | **LOW** | 92% |

## Five models enter

All trained on 80,000 issues and tested on 20,000 they had not seen:

| Model | Accuracy | Training time |
|---|---:|---:|
| **Random Forest** | **84.6%** | 57 s |
| Gradient Boosting | 82.8% | 382 s |
| Logistic Regression | 82.1% | 16 s |
| Naive Bayes | 76.0% | under 1 s |
| SGD | 75.3% | 1 s |

Logistic Regression deserves a special mention: nearly as good, in a quarter of the time.

**Where the winner struggles:** when it says HIGH it is almost always right, but it finds only 55% of the HIGH issues. For real triage that is the number to improve first.

## One honest footnote

The dataset has no priority labels, so they were created with keyword rules (`crash` and `security` mean HIGH, `typo` means LOW). The accuracy therefore shows how well a model learned those rules, not how well it agrees with a human. Real labels from maintainers are the best next step.

## How it works

```mermaid
flowchart LR
    A["Title + body"] --> B["Clean text<br/>stem words"] --> C["TF-IDF<br/>10,000 features"] --> D["Classifier"] --> E["HIGH / MEDIUM / LOW"]
```

## Train your own

Download [GitHub Issues from Kaggle](https://www.kaggle.com/datasets/davidshinn/github-issues) and save it as `github_issues.csv`.

| Script | Does |
|---|---|
| `eda.py` | Explores the data |
| `big_train.py` | Reads the full file in chunks, trains and compares the models |
| `train.py` | The same on a small sample |
| `big_test.py` | Tests a saved model, also interactively |

The full training log is in [`result.txt`](result.txt).

Apache 2.0 licensed. Made by [Yash Oza](https://yash-oza.vercel.app). [More projects](https://yash-oza.vercel.app/projects/).
