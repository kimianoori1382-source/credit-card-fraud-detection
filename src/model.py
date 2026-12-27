from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from src.split import temporal_split

def train_baseline(df): 
  train, test = temporal_split(df)

  X_train = train.drop(columns = ["Class"])
  y_train = train["Class"]
  X_test = test.drop(columns = ["Class"])
  y_test = test["Class"]

  scaler = StandardScaler()
  X_train = scaler.fit_transform(X_train)
  X_test = scaler.transform(X_test)

  regressor = LogisticRegression()
  regressor.fit(X_train, y_train)

  y_pred = regressor.predict(X_test)
  probabilities = regressor.predict_proba(X_test)[:, 1]

  return{
    "test_rows" : int(len(test)),
    "train_fraud_rate" : float(y_train.mean()),
    "pr_auc" : float(average_precision_score(y_test, probabilities)),
    "probabilities" : probabilities.tolist()
  }