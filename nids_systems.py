# nids_system.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
import warnings

# Ignore warnings for cleaner output
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """
    Loads the NSL-KDD dataset, assigns column names, and prepares it for processing.
    """
    # Column names for the NSL-KDD dataset
    columns = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'class', 'difficulty'
    ]

    # Load training and testing data
    try:
        train_df = pd.read_csv('data/KDDTrain+.txt', header=None, names=columns)
        test_df = pd.read_csv('data/KDDTest+.txt', header=None, names=columns)
    except FileNotFoundError:
        print("Error: Dataset files not found in 'data/' directory.")
        print("Please download 'KDDTrain+.txt' and 'KDDTest+.txt' from https://www.unb.ca/cic/datasets/nsl.html")
        exit()


    # Drop the 'difficulty' column as it's not needed for classification
    train_df.drop('difficulty', axis=1, inplace=True)
    test_df.drop('difficulty', axis=1, inplace=True)

    # Binarize the 'class' column: 'normal' vs 'anomaly'
    train_df['class'] = train_df['class'].apply(lambda x: 'normal' if x == 'normal' else 'anomaly')
    test_df['class'] = test_df['class'].apply(lambda x: 'normal' if x == 'normal' else 'anomaly')

    return train_df, test_df

def preprocess_data(train_df, test_df):
    """
    Preprocesses the data using One-Hot Encoding for categorical features
    and Standardization for numerical features.
    """
    X_train = train_df.drop('class', axis=1)
    y_train = train_df['class']
    X_test = test_df.drop('class', axis=1)
    y_test = test_df['class']

    # Identify categorical and numerical features
    categorical_features = X_train.select_dtypes(include=['object']).columns
    numerical_features = X_train.select_dtypes(include=np.number).columns

    # Create a column transformer for preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ],
        remainder='passthrough'
    )

    # Fit on training data and transform both training and testing data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    return X_train_processed, y_train, X_test_processed, y_test

def train_and_evaluate_model(X_train, y_train, X_test, y_test):
    """
    Trains a RandomForestClassifier and evaluates its performance.
    """
    print("Training the Random Forest model...")
    # Initialize and train the classifier
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # Make predictions on the test set
    print("Evaluating the model...")
    y_pred = model.predict(X_test)

    # Calculate and print accuracy and classification report
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

if __name__ == "__main__":
    # Main execution block
    print("Loading and preparing data...")
    train_data, test_data = load_and_prepare_data()

    print("Preprocessing data...")
    X_train_proc, y_train_enc, X_test_proc, y_test_enc = preprocess_data(train_data, test_data)

    train_and_evaluate_model(X_train_proc, y_train_enc, X_test_proc, y_test_enc)