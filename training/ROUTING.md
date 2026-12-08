# Vendor quotation routing

Both UTF-8 TSV files have a complexity label and a query. The user supplies a vendor quotation separately. No role or persona is required. Each query concerns the quotation itself, including any options it offers or hypothetical quantities and constraints supplied in the question.

| File | Simple | Complex | Total |
|---|---:|---:|---:|
| data/routing_train.tsv | 150 | 150 | 300 |
| data/routing_validation.tsv | 100 | 100 | 200 |

Simple queries ask for direct extraction, formatting, filtering or straightforward arithmetic. Complex queries require reasoning across fields, resolving discrepancies, comparing options, applying conditional terms or recommending a choice. For mixed requests, label the most demanding operation actually requested.

The trainer fits TF-IDF and logistic regression on the training file alone. It saves both fitted steps as a scikit-learn pipeline in `backend/routing_classifier.pkl`. The saved pipeline references `training.features.instruction_features`, so include `training/features.py` with the application at runtime. The router loads it once per process and calls `predict()` locally. Restart the app after retraining. Only load trusted pickle files generated with the pinned dependencies. Run these commands from the project root.

~~~sh
.venv/bin/python -m training.train_router
.venv/bin/python -m training.benchmark_router
.venv/bin/python -m unittest discover -s tests -q
~~~

The local router matched 98 of 100 simple and 96 of 100 complex validation labels. These synthetic English queries include examples retained from prior evaluation, which informed router development. Results measure routing agreement only. They do not measure accuracy of LLM answers on real quotations.
