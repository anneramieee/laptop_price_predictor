from sklearn.ensemble import RandomForestRegressor
import joblib

model = RandomForestRegressor()

# TRAIN MODEL
model.fit(X_train, y_train)

# EVALUATE (optional)
print(model.score(X_test, y_test))

# SAVE MODEL  ← PUT IT RIGHT HERE
joblib.dump(model, "model/laptop_model.pkl")
