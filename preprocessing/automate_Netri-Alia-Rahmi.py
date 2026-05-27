import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

def run_preprocessing():
    print("Starting preprocessing...")
    # Load raw data
    raw_path = os.path.join("..", "dataset_raw", "wine.csv")
    
    if not os.path.exists(raw_path):
        raw_path = "dataset_raw/wine.csv" # fallback if run from root
        
    df = pd.read_csv(raw_path)
    print(f"Data loaded with shape: {df.shape}")

    # Separating features and target
    X = df.drop(columns=['target'])
    y = df['target']

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalization / Standard Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert back to dataframe for saving
    X_train_df = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_train_df['target'] = y_train.values

    X_test_df = pd.DataFrame(X_test_scaled, columns=X.columns)
    X_test_df['target'] = y_test.values

    # Save to preprocessing folder
    output_dir = "dataset_preprocessing"
    if not os.path.exists(output_dir):
        output_dir = "preprocessing/dataset_preprocessing"
        os.makedirs(output_dir, exist_ok=True)
        
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")

    X_train_df.to_csv(train_path, index=False)
    X_test_df.to_csv(test_path, index=False)
    
    print(f"Preprocessing completed. Data saved to {output_dir}")

if __name__ == "__main__":
    run_preprocessing()
