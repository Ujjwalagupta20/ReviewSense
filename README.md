
# ReviewSense – AI-Powered Customer Feedback Intelligence

ReviewSense is an NLP-based customer review sentiment analysis application that uses Machine Learning to identify whether customer feedback expresses positive or negative sentiment.

The application processes customer reviews using NLP preprocessing techniques, converts text into numerical features using CountVectorizer, and predicts sentiment using a trained Random Forest classifier.

## Features

- Customer review sentiment analysis
- Text preprocessing using NLTK
- Tokenization, stopword removal and stemming
- Text vectorization using CountVectorizer
- Random Forest classification
- Probability-based sentiment classification using threshold tuning
- Interactive web interface built with Bootstrap
- Flask backend integration

## Technology Stack

**Programming Language:** Python

**Libraries and Frameworks:**
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Matplotlib
- Seaborn
- WordCloud
- Flask
- Bootstrap 5
- Pickle

## Dataset

The project uses the Amazon Alexa Reviews dataset.

The dataset contains customer reviews and product ratings. The feedback column is used as the target variable:

- 0 – Negative feedback
- 1 – Positive feedback

After removing the missing review, the dataset contains 3,149 records.

The dataset is imbalanced, with significantly more positive reviews than negative reviews.

## NLP Workflow

1. Data exploration and visualization
2. Text cleaning using Regular Expressions
3. Lowercase conversion and tokenization
4. Stopword removal
5. Stemming using PorterStemmer
6. Feature extraction using CountVectorizer
7. Train-test splitting
8. Random Forest model training
9. Model evaluation and threshold tuning
10. Model saving and Flask integration

## Model Evaluation

Three classification algorithms were explored:

| Model | Testing Accuracy |
|---|---:|
| Random Forest | 94.50% |
| XGBoost | 93.76% |
| Decision Tree | 92.28% |

Random Forest was selected for further improvement.

Due to class imbalance, classification threshold tuning was performed using validation data. A threshold of 0.30 was selected based on the negative-class F1-score.

### Final Random Forest Performance

| Metric | Negative | Positive |
|---|---:|---:|
| Precision | 0.58 | 0.96 |
| Recall | 0.60 | 0.96 |
| F1-score | 0.59 | 0.96 |

**Final Test Accuracy: 93.23%**

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 46 | 31 |
| Positive | 33 | 835 |

The model's negative-class recall improved through threshold tuning, demonstrating the importance of evaluating individual class performance instead of relying only on accuracy.

## Project Structure

```text
ReviewSense/
│
├── Models/
│   └── reviewsense_sentiment.pkl
│
├── templates/
│   └── index.html
│
├── notebooks/
│   └── sentiment_analysis_v1.ipynb
│
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ReviewSense
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask application

```bash
python main.py
```

### 5. Open the application

Visit:

http://127.0.0.1:5000

## Future Enhancements

The following modules are planned for future versions:

- Multi-class sentiment analysis (Positive, Negative and Neutral)
- Topic Modeling using LDA and NMF
- Aspect-Based Sentiment Analysis
- Automated Customer Review Summarization
- Interactive Customer Feedback Analytics Dashboard
- Bulk Review Analysis through CSV Upload

## Project Status

Version 1.0 – Basic Sentiment Analysis Application

Developed using Python, NLP, Machine Learning, Flask and Bootstrap.
