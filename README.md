# NLP Practical Exam — Set C
## Fashion Review Analytics: From Raw Text to Streamlit App

This project predicts whether a customer recommends a fashion product based on review text. It supports a quality/returns team by flagging potentially unhappy customers.
### Explanation Video
https://drive.google.com/drive/folders/192OdkKuCllaQhDnX6M_1iLm-Bha0ySEa?usp=sharing
### Dataset
Women's E-Commerce Clothing Reviews: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews

Download `Womens Clothing E-Commerce Reviews.csv` and place it in the repository root (do not commit private or restricted data unless permitted).

### Steps covered
1. NLP fundamentals, missing values, RegEx, tokenization, stop-word removal and lemmatization.
2. Bag-of-Words, TF-IDF and N-Grams.
3. Word2Vec CBoW and Skip-gram, similarity and PCA.
4. Logistic Regression classification, class imbalance, ROC-AUC, threshold selection and model saving.
5. Heuristic rules, VADER sentiment and POS tagging.
6. Streamlit review-analysis app.
7. Results, reflection and submission checklist.

### Installation
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

### Run notebook
Open `NLP_Practical_Exam_SetC.ipynb` in Jupyter and run all cells from top to bottom. The notebook creates `recommend_pipeline.pkl` and `word2vec_skipgram.model`.

### Run Streamlit app
After the notebook has successfully trained and saved the model:
```bash
streamlit run app.py
```

### Results summary
Run the notebook to generate actual metrics. Add the measured accuracy, class-0 precision/recall/F1, ROC-AUC, threshold results and best model here. Do not use estimated values as measured results.

| Model | Accuracy | Precision (0) | Recall (0) | F1 (0) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always recommends baseline | Run notebook | Run notebook | Run notebook | Run notebook | N/A |
| BoW + Logistic Regression | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| TF-IDF + Logistic Regression | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| TF-IDF + bigrams + Logistic Regression | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |
| Averaged Word2Vec + Logistic Regression | Run notebook | Run notebook | Run notebook | Run notebook | Run notebook |

### Deployment
Streamlit Community Cloud: https://share.streamlit.io  
**App URL:** Add your deployed URL here.  
If deployment is blocked, write: `Deployment blocked — local demo in video`.

### Video
**Video URL:** Add Google Drive (Anyone with the link can view) or unlisted YouTube URL here.

### Repository files
- `NLP_Practical_Exam_SetC.ipynb`
- `recommend_pipeline.pkl` (generated after notebook run)
- `word2vec_skipgram.model` (generated after notebook run)
- `text_utils.py`
- `app.py`
- `outputs/`
- `summary_report.md`
- `requirements.txt`
