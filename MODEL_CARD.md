
# Model Card â€“ Ticket Priority Classifier

## 1. Model Overview
**Model Name:** Ticket Priority Classifier
**Model Type:** Text Classification
**Algorithm:** TF-IDF Vectorizer + Logistic Regression
**Purpose:** Automatically classify support tickets according to their priority.

## 2. Dataset Information
- Dataset: tickets_labelled.csv
- Total records: 800
- Input features: Ticket title and description
- Target variable: Priority
- Priority classes: Critical, High, Medium, Low
- Missing values: None

## 3. Data Preparation
- Combined ticket title and description.
- Used an 80:20 stratified train-test split.
- Random state: 42
- Training samples: 640
- Testing samples: 160
- Used TF-IDF with English stop-word removal.
- Used unigrams and bigrams.
- Maximum features: 5000.

## 4. Model Training
- Algorithm: Logistic Regression
- Maximum iterations: 2000
- Class weighting: Balanced
- Random state: 42
- TF-IDF and Logistic Regression were combined in a Scikit-learn Pipeline.

## 5. Evaluation Results

| Metric | Result |
|---|---:|
| Accuracy | 0.89 |
| Macro Precision | 0.90 |
| Macro Recall | 0.88 |
| Macro F1-score | 0.89 |
| Weighted F1-score | 0.89 |

### Class-wise F1-score
- Critical: 0.89
- High: 0.83
- Low: 0.95
- Medium: 0.89

## 6. Error Analysis
- Total test tickets: 160
- Misclassified tickets: 17
- Correctly classified tickets: 143

The model made errors mainly between High, Medium and Critical priority classes. Similar ticket descriptions and ambiguous urgency indicators contributed to classification errors.

## 7. Limitations
- The model relies on text patterns and does not fully understand business context.
- It may misinterpret urgency-related words.
- Performance may vary on real-world tickets that differ from the training dataset.
- The model requires further testing before production deployment.

## 8. Future Improvements
- Increase the number of labelled training examples.
- Improve recognition of urgency and business impact.
- Experiment with advanced NLP models.
- Regularly evaluate and retrain the model using new ticket data.

## 9. Model Storage
**Saved Model:** ticket_priority_model.joblib

The trained TF-IDF and Logistic Regression pipeline is saved using Joblib and can be reused for future predictions.

## 10. Conclusion
The Ticket Priority Classifier achieved 89% accuracy on the test dataset. It successfully classifies tickets into four priority categories. The model provides a useful classic machine learning baseline, although further improvements are required to reduce classification errors.
