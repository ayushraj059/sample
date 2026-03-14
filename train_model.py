from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import pickle

# Load dataset
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# Select only 5 key features
selected_features = [
    'mean radius', 'mean texture', 'mean perimeter', 
    'mean area', 'mean smoothness'
]
X = df[selected_features]
y = data.target  # 0=Malignant, 1=Benign

# Train and save model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved with 5 features!")