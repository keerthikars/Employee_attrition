import pickle
import os

# Path to the model file
MODEL_PATH = os.path.join('prediction', 'attrition_model.pkl')

print("Looking for model at:", MODEL_PATH)

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)

print("Model type:", type(model))

# Try feature_names_in_
print("\nTrying feature_names_in_ ...")
if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)
else:
    print("No feature_names_in_ attribute")

# Try booster feature names
print("\nTrying get_booster().feature_names ...")
try:
    booster = model.get_booster()
    print(booster.feature_names)
except Exception as e:
    print("Error reading booster feature names:", e)
