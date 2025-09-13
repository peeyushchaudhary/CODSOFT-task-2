import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --- TIMER ---
start_time = time.time()

# Step 1: Load the dataset
file_path = r"D:\movie rating prediction with python\IMDb Movies India.csv"
print("Step 1: Loading dataset...")
data = pd.read_csv(file_path, encoding='latin1')
print(f"Loaded dataset with {len(data)} rows.")

# Step 2: Clean data
print("Step 2: Cleaning data (removing rows without Rating)...")
data = data.dropna(subset=['Rating'])
print(f"Remaining rows: {len(data)}")

# Step 3: Sample a smaller dataset for quick testing
print("Step 3: Sampling 1000 rows for fast training...")
data = data.sample(min(1000, len(data)), random_state=42)

# Step 4: Limit categories (reduce OneHotEncoder size)
print("Step 4: Limiting high-cardinality categories...")
def limit_categories(column, top_n=20):
    top_items = column.value_counts().nlargest(top_n).index
    return column.where(column.isin(top_items), 'Other')

for col in ['Director', 'Actor 1', 'Actor 2', 'Actor 3']:
    data[col] = limit_categories(data[col], top_n=20)

# Step 5: Select features and target
print("Step 5: Selecting features and target...")
X = data[['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']]
y = data['Rating']

# Step 6: Split data
print("Step 6: Splitting train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Build pipeline with Linear Regression (very fast)
print("Step 7: Building pipeline...")
categorical_features = ['Genre', 'Director', 'Actor 1', 'Actor 2', 'Actor 3']
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Step 8: Train model
print("Step 8: Training model...")
model.fit(X_train, y_train)
print("Training complete.")

# Step 9: Evaluate model
print("Step 9: Evaluating model...")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print("\n--- Results ---")
print(f"Mean Absolute Error : {mae:.2f}")
print(f"Root Mean Squared Error : {rmse:.2f}")
print(f"R² Score : {r2:.2f}")

# Step 10: Predict for new movies (example)
print("\nStep 10: Predicting for sample movies...")
new_movies = pd.DataFrame({
    'Genre': ['Drama', 'Comedy, Romance'],
    'Director': ['Gaurav Bakshi', 'Ovais Khan'],
    'Actor 1': ['Rasika Dugal', 'Prateik'],
    'Actor 2': ['Vivek Ghamande', 'Ishita Raj'],
    'Actor 3': ['Arvind Jangid', 'Siddhant Kapoor']
})

predicted_ratings = model.predict(new_movies)
for title, rating in zip(new_movies['Genre'], predicted_ratings):
    print(f"{title}: {rating:.2f}")

print(f"\nTotal script runtime: {time.time() - start_time:.2f} seconds.")
