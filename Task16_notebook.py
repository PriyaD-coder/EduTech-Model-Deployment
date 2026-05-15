# Step 1: Import libraries
import pickle

print("Libraries Loaded")
# Step 2: Load trained model
model = pickle.load(open("model.pkl", "rb"))

print("Model Loaded Successfully")
# Step 3: Sample prediction
sample_input = [[5, 3, 1.4, 0.2]]
prediction = model.predict(sample_input)

print("Prediction:", prediction)