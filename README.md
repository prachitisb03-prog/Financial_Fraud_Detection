# Graph-Based Machine Learning for Financial Fraud Detection and Transaction Network Analytics

## About the Project
This research project investigates the application of graph-based feature engineering and machine learning techniques to financial fraud detection.

Traditional fraud detection methods primarily analyse individual transaction attributes. This project explores whether incorporating historical account activity and transaction network relationships can help identify potentially fraudulent transactions more effectively.

The project uses the PaySim financial transaction dataset and compares a baseline machine learning model with an enhanced model incorporating historical graph-based features.

## Objectives
- Study and preprocess a financial transaction dataset.
- Represent financial transactions and account relationships using graph structures.
- Extract historical account activity and graph-based features.
- Develop machine learning models for fraud classification.
- Compare transaction-level features with combined transaction and graph-based features.
- Evaluate models using accuracy, precision, recall, F1-score, and confusion matrices.
- Analyse the benefits and limitations of graph-based feature engineering in fraud detection.

## Methodology
1. Dataset collection and preprocessing.
2. Training and testing dataset preparation.
3. Transaction network construction using NetworkX.
4. Historical graph feature engineering for sender and receiver accounts.
5. Baseline Random Forest model development using original transaction features.
6. Model B development using original transaction features combined with historical graph-based features.
7. Model evaluation and comparative performance analysis.

## Models Developed

### Baseline Model
A Random Forest classifier trained using selected original numerical transaction features.

### Model B – Graph-Based Feature Model
A Random Forest classifier incorporating additional historical account activity features:

- Sender previous transaction count
- Receiver previous transaction count
- Sender previous transaction amount
- Receiver previous transaction amount

These features represent account activity from previous time steps and exclude transactions occurring within the current time step.

## Experimental Results

The following results were obtained during model evaluation on the test dataset.

| Metric | Baseline Model | Model B |
|---|---:|---:|
| Accuracy | 99.8544% | 99.8446% |
| Fraud Precision | 0.99 | 0.91 |
| Fraud Recall | 0.58 | 0.60 |
| Fraud F1-Score | 0.73 | 0.72 |
| Frauds Detected | 2,462 | 2,555 |
| Frauds Missed | 1,788 | 1,695 |
| False Alarms | 30 | 246 |

### Preliminary Findings
Model B detected 93 additional fraudulent transactions compared with the baseline model and improved fraud recall from 58% to 60%.

However, Model B also produced more false alarms and showed slightly lower fraud precision and F1-score.

These findings indicate a trade-off between detecting more fraudulent transactions and maintaining a lower false-positive rate. Further experimentation and analysis are required to determine the effectiveness of graph-based features under different evaluation settings.

## Technologies Used
- Python
- Pandas
- NumPy
- NetworkX
- Scikit-learn
- Matplotlib
- Visual Studio Code
- Git and GitHub

## Dataset
The project uses the PaySim Synthetic Financial Dataset, which simulates mobile money transactions.

The dataset contains transaction attributes such as transaction type, amount, sender and receiver accounts, account balances, and fraud labels.

Dataset source: [PaySim Synthetic Financial Dataset – Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

## Team Members
- Avni Singh
- Prachiti Bhalekar

## Project Status
**Implementation and experimentation in progress.**

Completed work includes:
- Dataset preprocessing and chronological splitting.
- Initial transaction graph construction.
- Historical graph feature engineering.
- Baseline Random Forest model development and evaluation (Model A).
- Graph-enhanced Random Forest model development and evaluation (Model B).
- Feature importance analysis for Model A.
- Initial comparative analysis of both approaches.

Further experimentation, model integration, application development, and research documentation are ongoing.

## Academic Details
SY B.Sc. Artificial Intelligence and Machine Learning  
Thakur College of Science and Commerce  
Academic Year: 2026–2027
