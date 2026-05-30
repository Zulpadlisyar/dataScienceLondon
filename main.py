import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
import kagglehub
import os



# ======================================
# 1. LOAD DATA
# ======================================
# Download latest version
path = kagglehub.competition_download('data-science-london-scikit-learn')

# print("Path to competition files:", path)

train_path = os.path.join(path, 'train.csv')
test_path = os.path.join(path, 'test.csv')
target_path = os.path.join(path, 'trainLabels.csv')


train_df = pd.read_csv(train_path, header=None)
test_df = pd.read_csv(test_path, header=None)
target = pd.read_csv(target_path, header=None)

y = target.iloc[:, 0]

print("Train Shape:", train_df.shape)
print("Test Shape:", test_df.shape)

# ======================================
# 2. FEATURE SELECTION
# ======================================

selector = ExtraTreesClassifier(
    n_estimators=500,
    random_state=42
)

selector.fit(train_df, y)

importance_df = pd.DataFrame({
    "feature": train_df.columns,
    "importance": selector.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Features")
print(importance_df.head(10))

# Ambil 10 fitur terbaik
top_features = importance_df.head(10)["feature"].tolist()

print("\nSelected Features:")
print(top_features)

# ======================================
# 3. GUNAKAN HANYA 10 FITUR
# ======================================

X_train = train_df[top_features].copy()
X_test = test_df[top_features].copy()

print("\nTrain Feature Shape:", X_train.shape)
print("Test Feature Shape:", X_test.shape)

# ======================================
# 4. MODEL PIPELINE
# ======================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        random_state=42
    ))
])

# ======================================
# 5. CROSS VALIDATION
# ======================================

cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    pipeline,
    X_train,
    y,
    cv=cv,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(scores)

print("\nMean Accuracy:", scores.mean())
print("Std Accuracy:", scores.std())

# ======================================
# 6. TRAIN FULL DATA
# ======================================

pipeline.fit(X_train, y)

# ======================================
# 7. PREDICT TEST
# ======================================

predictions = pipeline.predict(X_test)

# ======================================
# 8. SUBMISSION
# ======================================

submission = pd.DataFrame({
    "Id": range(1, len(predictions) + 1),
    "Solution": predictions
})

submission.to_csv(
    "submission.csv",
    index=False
)

print("\nSubmission Saved!")
print(submission.head())