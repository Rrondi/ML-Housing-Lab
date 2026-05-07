# California housing ML demo

Interactive **Streamlit** app: scaled features, several regressors (linear, ridge, lasso, KNN, polynomial ridge), and classifiers (KNN, Gaussian Naive Bayes, logistic regression, decision tree).

## Run locally

```bash
cd ml-housing-ml-lab
pip install -r requirements.txt
streamlit run app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## Go live (free public URL)

1. Create a GitHub repository and push this project.
2. Sign in at [Streamlit Community Cloud](https://streamlit.io/cloud).
3. **New app** → connect the repo → main file: `app.py` → Deploy.

First visitor may wait a few seconds while models train; results are cached for the running app.

## CLI (no browser)

```bash
python main.py
```
