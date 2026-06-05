
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

def train_model(data_path='diabetes.csv', model_path='model.pkl'):
    # Load dataset
    df = pd.read_csv(data_path)

    # Replace 0 values with NaN in relevant columns
    columns_to_impute = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    df[columns_to_impute] = df[columns_to_impute].replace(0, np.nan)

    # Impute NaN values with the mean of each column
    for col in columns_to_impute:
        df[col].fillna(df[col].mean(), inplace=True)

    # Features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model (RandomForestClassifier for demonstration)
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
    model.fit(X_train, y_train)

    # Save model
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    print(f"Model trained and saved to {model_path}")

if __name__ == '__main__':
    # Assuming diabetes.csv is in the same directory as train.py
    # For this Colab environment, it's actually in /content/
    # We'll need to adjust the path for execution within the 'backend' folder later
    train_model(data_path='../../diabetes.csv', model_path='model.pkl')
