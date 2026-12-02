import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
import os

def generate_realistic_upi_data(n_samples=10000):
    """Generate realistic UPI transaction data"""
    np.random.seed(42)

    data = {
        # Transaction amounts (most transactions are small)
        'transaction_amount': np.random.exponential(500, n_samples),

        # Time of day (more transactions during daytime)
        'time_of_day': np.concatenate([
            np.random.normal(14, 3, n_samples//2),  # Day transactions
            np.random.normal(2, 2, n_samples//2)    # Night transactions
        ]),

        # Day of week
        'day_of_week': np.random.choice([0, 1, 2, 3, 4, 5, 6], n_samples, p=[0.1, 0.15, 0.15, 0.15, 0.15, 0.2, 0.1]),

        # Merchant categories
        'merchant_category': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.3, 0.2, 0.15, 0.1, 0.15, 0.1]),

        # User behavior score (most users have good behavior)
        'user_behavior_score': np.random.beta(2, 5, n_samples),

        # Location variance (most users transact from few locations)
        'location_variance': np.random.beta(1, 10, n_samples),

        # Device trust score (most devices are trusted)
        'device_trust_score': np.random.beta(8, 2, n_samples),
    }

    df = pd.DataFrame(data)

    # Ensure values are within bounds
    df['time_of_day'] = df['time_of_day'].clip(0, 23).round().astype(int)
    df['day_of_week'] = df['day_of_week'].clip(0, 6).astype(int)

    # Create fraud labels based on realistic patterns
    fraud_conditions = (
        # Large amount transactions
        (df['transaction_amount'] > 5000) |
        # Very late night transactions
        (df['time_of_day'].between(0, 4)) |
        # Poor user behavior
        (df['user_behavior_score'] < 0.2) |
        # High location variance (unusual locations)
        (df['location_variance'] > 0.8) |
        # Low device trust score
        (df['device_trust_score'] < 0.3) |
        # Weekend large transactions
        ((df['day_of_week'] >= 5) & (df['transaction_amount'] > 2000))
    )

    df['is_fraud'] = fraud_conditions.astype(int)

    # Add realistic noise (5% of labels are wrong)
    fraud_indices = df[df['is_fraud'] == 1].index
    non_fraud_indices = df[df['is_fraud'] == 0].index

    n_noise = int(0.05 * len(df))
    noise_fraud = np.random.choice(fraud_indices, n_noise//2, replace=False)
    noise_non_fraud = np.random.choice(non_fraud_indices, n_noise//2, replace=False)

    df.loc[noise_fraud, 'is_fraud'] = 0
    df.loc[noise_non_fraud, 'is_fraud'] = 1

    return df

def train_fraud_detection_model():
    """Train and save the fraud detection model"""
    print("Generating realistic UPI transaction data...")
    df = generate_realistic_upi_data(15000)

    # Prepare features and target
    features = [
        'transaction_amount', 'time_of_day', 'day_of_week',
        'merchant_category', 'user_behavior_score',
        'location_variance', 'device_trust_score'
    ]

    X = df[features]
    y = df['is_fraud']

    print(f"Dataset shape: {X.shape}")
    print(f"Fraud rate: {y.mean():.3f}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest model
    print("Training Random Forest model...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)

    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print(f"\nROC AUC Score: {roc_auc_score(y_test, y_pred_proba[:, 1]):.4f}")

    # Create models directory
    os.makedirs('ml_models', exist_ok=True)

    # Save model and scaler
    joblib.dump(model, 'ml_models/upi_fraud_model.pkl')
    joblib.dump(scaler, 'ml_models/scaler.pkl')

    print("\nModel saved successfully!")
    print("✓ upi_fraud_model.pkl")
    print("✓ scaler.pkl")

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nFeature Importance:")
    print(feature_importance)

    return model, scaler

if __name__ == '__main__':
    train_fraud_detection_model()