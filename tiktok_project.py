import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

data = pd.read_csv("tiktok_dataset.csv")

data.head(5)

data.shape

data.dtypes

data.info()

data.describe()

data.isnull().sum()

data=data.dropna()

data.head(10)

data.duplicated().sum()

data[['video_view_count', 'video_like_count', 'video_share_count', 'video_download_count', 'video_comment_count']].boxplot(figsize=(10,5))
plt.show()

data['claim_status'].value_counts(normalize=True)

data['text_length']=data['video_transcription_text'].str.len()

data.groupby('claim_status')['text_length'].mean()

sns.histplot(
    data=data,
    x='text_length',
    hue='claim_status',
    multiple='layer'
)
plt.show()

dcopy=data.copy()

dcopy=dcopy.drop(columns=['#','video_id','video_transcription_text'])

dcopy['claim_status']=dcopy['claim_status'].map({
    'claim': 1,
    'opinion': 0
}) 

dcopy=pd.get_dummies(
    dcopy,
    columns=['verified_status', 'author_ban_status'],
    drop_first=True
)

y=dcopy['claim_status']

X=dcopy.drop(columns=['claim_status'])

X.head(5)

X_train, X_test, y_train, y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val=train_test_split(
    X_train,
    y_train,
    test_size=0.25,
    random_state=42,
    stratify=y_train
)

print("X_train", X_train.shape)
print("X_val", X_val.shape)
print("X_test", X_test.shape)

print("y_train", y_train.shape)
print("y_val", y_val.shape)
print("y_test", y_test.shape)

#MODEL 1- RANDOM FOREST

rf=RandomForestClassifier(random_state=42)

param_grid={
    'max_depth':[5,10,15,None],
    'max_features': ['sqrt'],
    'max_samples': [0.7, 1.0],
    'min_samples_leaf': [1,2],
    'min_samples_split': [2,3],
    'n_estimators': [100, 200]
}

scoring= ['accuracy', 'precision', 'recall', 'f1']

rf_cv= GridSearchCV(
    rf,
    param_grid,
    scoring=scoring,
    cv=5,
    refit='recall'
)

rf_cv.fit(X_train, y_train)

rf_cv.best_score_

rf_cv.best_params_

rf_cv_results= pd.DataFrame(rf_cv.cv_results_)

rf_cv_results.loc[rf_cv.best_index_, 'mean_test_precision']

#MODEL 2- XGBoost

xgb= XGBClassifier(
    random_state=42,
    objective='binary:logistic',
    eval_metric='logloss'
)

param_grid={
    'max_depth':[3,5,7],
    'learning_rate': [0.1, 0.3],
    'n_estimators': [100, 200]
}

scoring= ['accuracy', 'precision', 'recall', 'f1']

xgb_cv= GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring=scoring,
    refit='recall',
    cv=5,
)

xgb_cv.fit(X_train, y_train)

xgb_cv.best_score_

xgb_cv.best_params_

xgb_cv_results= pd.DataFrame(xgb_cv.cv_results_)

xgb_cv_results.loc[xgb_cv.best_index_, 'mean_test_precision']

rf_val_preds_=rf_cv.best_estimator_.predict(X_val)

rf_val_preds_

y_val

cm=confusion_matrix(y_val, rf_val_preds_)

disp= ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Opinion', 'Claim']
)

disp.plot()

plt.show()

print(classification_report(y_val, rf_val_preds_))

xgb_val_preds_=xgb_cv.best_estimator_.predict(X_val)

cm=confusion_matrix(y_val, xgb_val_preds_)

disp= ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Opinion', 'Claim']
)

disp.plot()

plt.show()

print(classification_report(y_val, xgb_val_preds_))

rf_test_preds_=rf_cv.best_estimator_.predict(X_test)


cm=confusion_matrix(y_test, rf_test_preds_)

disp= ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['Opinion', 'Claim']
)

disp.plot()

plt.show()

importances=pd.DataFrame({
    'feature': X_train.columns,
    'importance': rf_cv.best_estimator_.feature_importances_
})

importances= importances.sort_values(
    by='importance',
    ascending=False
)

importances.head(10)

