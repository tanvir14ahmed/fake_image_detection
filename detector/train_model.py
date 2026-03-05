from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import joblib

real = np.random.rand(50, 128*128*3) * 0.3
fake = np.random.rand(50, 128*128*3) * 0.9
X = np.concatenate((real, fake), axis=0)
y = np.array([0]*50 + [1]*50)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
joblib.dump(model, 'detector/fake_image_model.pkl')
