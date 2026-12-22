# Presenting Trace

## Résumé bullet

Built a real-time payment fraud scoring API with FastAPI and XGBoost, achieving 96.3% precision, 70.3% recall and 0.795 PR-AUC on 55,135 chronologically held-out transactions.

## Two-minute walkthrough

1. Show the dashboard. Score the high-risk and routine examples. Point out that each FastAPI request returns a score, a threshold, a recommendation and a model version.
2. Start the synthetic replay. Explain that a review recommendation queues a case conceptually. The prototype has no live bank integration or persistent analyst queue.
3. Set the **validation** slider to 0.5. The model catches 43 of 57 frauds with eight false alarms. Reset it to 0.8799. It catches 42 with one false alarm. Explain why sending fewer cases to analysts could matter.
4. Point to the **test** results. Of 54 alerts, 52 were true frauds. There were 74 frauds in total, so 22 went undetected. Those two denominators explain precision and recall.
5. Show the training folds and the saved manifest. The selection process never needed the final test results. A repeated run reproduced the model and selection report exactly in the same environment.

## Questions worth preparing for

**Why use average precision?** Fraud is rare. Ranking quality near the top of the review queue matters. Average precision summarises precision as recall increases, without rewarding a model simply for predicting the majority class.

**Would you keep this threshold at a bank?** Only after checking the cost of fraud, available reviewers, delays and the cost of false alerts. F1 was a transparent starting objective for a benchmark without a business cost matrix.

**What makes this real time?** A warmed server accepts one request at a time without retraining or waiting for a batch. The measured local p95 was 8.47 ms over 500 sequential requests. Concurrent traffic, a cold Lambda function and network delays need separate measurements.

**What prevents production use?** The anonymous PCA components are supplied by the dataset. There is no public transformation from raw payments or customer history into those inputs. The dataset spans about two days. Newer data, repeat-customer checks, feedback delays and monitoring are essential.

**Why keep the first repeated vector?** An identical feature vector cannot appear in both training and evaluation. This also removes some possibly legitimate repeated payments, so the metrics describe first occurrences.
