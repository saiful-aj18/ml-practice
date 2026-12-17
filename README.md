# ML Practice

Small machine learning practice notebooks — learning ML step by step in Python (pandas, scikit-learn, matplotlib, seaborn).

## Contents

- `ML.ipynb` — data preparation (missing values, one-hot encoding, scaling), training a simple linear regression model to predict salary, and visualizing actual vs predicted salaries.
- `lesson-03-train-test-split.ipynb` — train-test split (Lesson 3): split the prepared data into train/test sets and evaluate the linear regression model on unseen data.
- `lesson-04-linear-regression.ipynb` — linear regression (Lesson 4): fit a model on age only, read the slope (coef_) and intercept, and predict salary at age 28.
- `lesson-05-cost-function-gradient-descent.ipynb` — cost function & gradient descent (Lesson 5): gradient descent by hand for linear regression; with learning rate 0.0001 it converges very slowly (m ≈ 1.46, MSE ≈ 1.12 after 1,000 steps).
- `lesson-06-overfitting-underfitting.ipynb` — overfitting / underfitting (Lesson 6): polynomial regression at degrees 1, 3 and 15; train R² rises with degree while test R² collapses at degree 15 — the overfitting demo.
- `lesson-07-logistic-regression.ipynb` — logistic regression (Lesson 7): classification with sigmoid + probability; breast cancer dataset, accuracy ≈ 0.967 with test_size=0.7.
- `lesson-08-evaluation-metrics.ipynb` — evaluation metrics (Lesson 8): confusion matrix + classification report on the Lesson 7 model; accuracy ≈ 0.96, precision 0.97/0.95 and recall 0.91/0.99 per class (test_size=0.2).
- `lesson-09-decision-tree.ipynb` — decision tree (Lesson 9): classification with Gini impurity; Iris dataset, DecisionTreeClassifier with max_depth=3, test accuracy 1.0.
- `lesson-10-random-forest.ipynb` — random forest (Lesson 10): ensemble of decision trees with bagging + majority vote; Iris dataset, 5-fold CV — Decision Tree 0.953 vs Random Forest (100 trees) 0.967; n_estimators 10/100/500 all 0.967; most important feature petal length.
- `lesson-11-k-nearest-neighbors.ipynb` — k-nearest neighbors (Lesson 11): lazy learning, Euclidean distance; Iris dataset, StandardScaler, k=5 accuracy 1.0; k=1/5/15 all 1.0; sample [5.1, 3.5, 1.4, 0.2] predicted setosa.
- `lesson-12-support-vector-machine.ipynb` — support vector machine (Lesson 12): max-margin hyperplane, support vectors, kernel trick; Iris dataset, StandardScaler — linear kernel 0.967, rbf kernel 1.0; rbf support vectors 8/20/18 per class.
- `lesson-13-k-means-clustering.ipynb` — k-means clustering (Lesson 13): unsupervised clustering with centroids + inertia; Iris dataset, StandardScaler — elbow at K=3 (inertia 600.0 → 222.4 → 139.8 → 114.1 → 90.9); cluster sizes 50/47/53, close to the true species.
- `lesson-14-pca.ipynb` — PCA (Lesson 14): dimensionality reduction; Iris dataset, StandardScaler — 4 → 2 components, explained variance 0.7296 + 0.2285 = 0.958; 3 components keep 0.995; scatter plot of the first 2 components.
- `lesson-15-neural-network.ipynb` — neural network (Lesson 15): perceptron + activation functions (step, sigmoid, ReLU); Iris setosa vs versicolor, sklearn Perceptron accuracy 0.95; hand-rolled perceptron learns the AND gate (weights [2, 1], bias -2); OR gate practice.
- `lesson-16-backpropagation-mlp.ipynb` — backpropagation + MLP (Lesson 16): MLPClassifier; XOR with hidden layer (4,) — accuracy 1.0, loss 0.0818; Iris with hidden (10,) — accuracy 0.967; hidden (2,) cannot learn XOR (0.5).
- `lesson-17-cnn-basics.ipynb` — CNN basics (Lesson 17): convolution with a 3×3 edge-detection kernel on a 5×5 image → [[5, 3, 5], [3, 0, 3], [5, 3, 5]]; Keras model — Conv2D + MaxPooling2D + Flatten + Dense, 54,410 trainable params.
- `lesson-18-nlp-bag-of-words.ipynb` — NLP (Lesson 18): text preprocessing + Bag of Words; CountVectorizer vocabulary ['deep', 'fun', 'is', 'learning', 'love', 'machine']; sentiment classifier — 'I loved the amazing film' → positive (1), 'This movie is terrible' → negative (0).
- `lesson-19-model-saving-deployment.ipynb` — model saving + deployment (Lesson 19): joblib save/load; Iris LogisticRegression accuracy 1.0, loaded model predicts [0] (setosa) for [5.1, 3.5, 1.4, 0.2] — same as before saving; Flask /predict endpoint tested with test_client() → {'prediction': 0}; practice — saved/loaded Random Forest, test accuracy 1.0.
- `lesson-20-kaggle-practice.ipynb` — Kaggle practice & project ideas (Lesson 20): competition workflow — train on train.csv, predict on test.csv, submit submission.csv; Iris RandomForest accuracy 1.0, submission.csv 30 rows + header; project ideas — Orderly sales prediction, Kuhelika product recommendation, House Prices regression.
- `lesson-21-ml-in-product.ipynb` — where ML fits in a product (Lesson 21): recommendation, forecasting, segmentation for Orderly/Kuhelika; frequently-bought-together Counter over 5 orders — burger+fries 3, burger+coke 2.
- `lesson-22-content-based-recommendation.ipynb` — content-based filtering (Lesson 22): TF-IDF + cosine similarity on the 6-item Orderly menu; Chicken Burger → Beef Burger 0.57, Chicken Sandwich 0.40; Coke 0.0 with all items. Note: the delivered lesson quoted 0.44/0.42 — those numbers do not reproduce with scikit-learn 1.9.1; the notebook keeps the lesson's exact code and reports the actual outputs.
- `lesson-23-collaborative-filtering.ipynb` — collaborative filtering (Lesson 23): user-item matrix + user-user cosine similarity; Rahim's nearest neighbour Karim 0.87, predicted Fries 3.47 vs Coke 1.47 — recommend Fries; Orderly 4-customer × 5-item run — Karim 0.75, Fries 2.47 vs Coke 1.32; cold-start problem noted.
- `lesson-24-customer-segmentation.ipynb` — customer segmentation (Lesson 24): K-Means (k=3) + StandardScaler on Orderly customers (monthly_orders, avg_bill_taka, days_since_last_order); segments — regular 12.4 orders/483 taka/2 days, churned 2.8/220/21 days, big-bill 6.0/900/5.2 days.
- `lesson-25-demand-forecasting.ipynb` — demand forecasting (Lesson 25): time series → supervised problem with lag features (lag1/lag7/dow), chronological train-test split to avoid leakage; LinearRegression on 60 days of Orderly sales — MAE 392.2 vs mean-baseline 904.3, R² train 0.895; tomorrow's forecast 9240.6.
- `lesson-26-sentiment-analysis.ipynb` — sentiment analysis (Lesson 26): TF-IDF + LogisticRegression on 30 Orderly reviews (15 positive + 15 negative); accuracy 0.88 (7/8), 4 new reviews all correct [1, 0, 1, 0]; with only 12 reviews accuracy drops to 0.333 — unseen words, model guesses positive for everything.
- `lesson-27-ml-api-fastapi.ipynb` — ML API with FastAPI (Lesson 27): serve an sklearn model as HTTP — joblib save/load once at startup, Pydantic validation; Iris LogisticRegression accuracy 1.0, TestClient: /health → {"status": "ok"}, setosa → 0, virginica → 2, missing field → 422.
- `lesson-28-nextjs-integration.ipynb` — Next.js integration (Lesson 28): plug the model into Orderly — browser → Next.js Route Handler → FastAPI → model; ML_API_URL in env, never hardcoded; the TS Route Handler + React code are reference-only (they cannot run in a notebook), the handler logic is verified in Python with TestClient: /health → {"status": "ok"}, setosa → (200, {'prediction': 0}), bad input → 502 from the handler (422 from the API); practice — /api/sentiment proxy, negative review → "অ্যাডমিনকে জানানো হয়েছে".
- `lesson-29-evaluation-improvement.ipynb` — evaluation & improvement (Lesson 29): model drift, monitoring, A/B test, retraining; Iris LogisticRegression accuracy 1.0 → 0.8 after petal-length drift (+0.8) → 0.956 after retraining; A/B test CTR 0.12 vs 0.15, z = 1.96, p = 0.0496 (borderline significant); sarcasm practice — old sentiment model gets 5/5 sarcastic reviews wrong, retrained model 0/5 wrong, test accuracy 0.88 → 1.0.

## Run it

Open `ML.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter, and run the cells top to bottom.

## Requirements

See `requirements.txt`. Install with:

```bash
pip install -r requirements.txt
```
