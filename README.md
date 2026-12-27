# GitHub issue priority classifier in Python

<p align="center"><img src="docs/demo.webp" alt="An outage issue typed in, and the model returning HIGH priority with a confidence for each class" width="100%"></p>

It is Monday. There are 400 new issues. One says the database is losing data. The other 399 do not.

This project trains a model to read GitHub issues and sort them into **HIGH**, **MEDIUM** and **LOW** priority.

**[Try it in the browser](https://github-issue-classifier-seven.vercel.app)** — the page sends your text to the trained model, not to a keyword rule.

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
| App crashes on startup with data loss | **HIGH** | 100% |
| Improve query performance on the dashboard | **MEDIUM** | 62% |
| Typo in docs | **LOW** | 79% |
| Add dark mode | **LOW** | 76% |
| Memory leak in worker after 2 hours | **LOW** | 79% |

That last row is a miss, and it is left in on purpose: "memory leak" should be HIGH.

## Five models enter

All trained on 80,000 issues and tested on 20,000 they had not seen. HIGH is only 6.8% of the
rows, so accuracy alone rewards a model that quietly ignores it. The three models that can
weight their classes now do, and the winner is chosen on macro F1:

| Model | Macro F1 | Accuracy | HIGH recall | Training time |
|---|---:|---:|---:|---:|
| **Gradient Boosting** | **0.809** | 82.6% | **73%** | 146 s |
| Random Forest | 0.806 | 84.2% | 63% | 28 s |
| Logistic Regression | 0.773 | 80.5% | **81%** | 3 s |
| SGD | 0.737 | 77.9% | 65% | under 1 s |
| Naive Bayes | 0.680 | 76.0% | 41% | under 1 s |

![Confusion matrix of the winning model](docs/confusion-matrix.png)

**What changed:** the old pick was Random Forest on accuracy alone, and it found only **55%** of
the HIGH issues. Balanced class weights and a macro F1 pick raise that to **73%**, at the cost of
two points of accuracy. If catching every fire matters more than anything, take Logistic
Regression: **81%** of the HIGH issues, trained in three seconds.

**Where the winner still struggles:** when it says HIGH it is right almost every time, but it
finds 58% of the MEDIUM issues and calls the rest LOW. MEDIUM is the vaguest class, and the
keyword labels below are vaguest there too.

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
| `big_train.py` | Reads the full file in chunks, trains and compares the models, and saves the winner |
| `train.py` | The same on a small sample |
| `big_test.py` | Tests a saved model, also interactively |

The full training log is in [`result.txt`](result.txt).

## The demo page

`index.html` posts to `api/predict.py`, a small serverless function that loads
`github_issue_classifier.pkl` and runs the same preprocessing the training used. If the function
cannot be reached, the page falls back to its keyword rules and says so.

Apache 2.0 licensed. Made by [Yash Oza](https://yash-oza.vercel.app). [More projects](https://yash-oza.vercel.app/projects/).
