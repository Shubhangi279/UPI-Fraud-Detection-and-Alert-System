from flask import Flask, jsonify, request
from datetime import datetime, timedelta
import logging
import numpy as np
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import re
import os
import traceback

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Simple CORS headers without flask_cors
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# Try to import Firebase, but make it optional
try:
    import firebase_admin
    from firebase_admin import credentials, firestore
    FIREBASE_AVAILABLE = True
    logger.info("✅ Firebase admin SDK available")
except ImportError:
    FIREBASE_AVAILABLE = False
    logger.warning("❌ Firebase admin SDK not available, using fallback mode")

# Firebase Initialization with fallback
db = None
if FIREBASE_AVAILABLE:
    try:
        # Try different methods to initialize Firebase
        if os.path.exists('serviceAccountKey.json'):
            cred = credentials.Certificate('serviceAccountKey.json')
            firebase_admin.initialize_app(cred)
            db = firestore.client()
            logger.info("✅ Firebase connected via serviceAccountKey.json")
        else:
            # Try environment variables
            firebase_config_env = {
                "type": "service_account",
                "project_id": os.getenv('FIREBASE_PROJECT_ID'),
                "private_key_id": os.getenv('FIREBASE_PRIVATE_KEY_ID'),
                "private_key": os.getenv('FIREBASE_PRIVATE_KEY', '').replace('\\n', '\n'),
                "client_email": os.getenv('FIREBASE_CLIENT_EMAIL'),
                "client_id": os.getenv('FIREBASE_CLIENT_ID'),
            }
            # Check if we have enough config to initialize
            if firebase_config_env['project_id'] and firebase_config_env['private_key']:
                cred = credentials.Certificate(firebase_config_env)
                firebase_admin.initialize_app(cred)
                db = firestore.client()
                logger.info("✅ Firebase connected via environment variables")
            else:
                logger.warning("❌ Firebase configuration not found, using fallback mode")
    except Exception as e:
        logger.warning(f"❌ Firebase initialization failed: {e}, using fallback mode")
        db = None
else:
    logger.warning("❌ Firebase not available, using fallback mode")

class MLFraudDetector:
    def __init__(self):
        self.model = None
        self.feature_columns = [
            'amount', 'upi_entropy', 'upi_length', 'has_numeric',
            'has_suspicious_keywords', 'hour_of_day', 'is_weekend',
            'amount_category', 'transaction_frequency_risk', 'is_blacklisted'
        ]
        self.blacklisted_upis_cache = set()
        self.last_cache_update = None
        self.load_or_train_model()

    def load_or_train_model(self):
        """Load existing model or train a new one"""
        try:
            self.model = joblib.load('upi_ml_model.pkl')
            logger.info("✅ ML model loaded successfully")
        except Exception as e:
            logger.info(f"🔄 Training new ML model: {e}")
            self.train_model_safe()

    def get_blacklisted_upis(self):
        """Get blacklisted UPI IDs from Firebase with caching"""
        # Cache for 5 minutes to avoid frequent Firebase calls
        if (self.last_cache_update and
            (datetime.now() - self.last_cache_update).total_seconds() < 300):
            return self.blacklisted_upis_cache

        try:
            if not db:
                logger.debug("Firebase not connected, using cached blacklist")
                return self.blacklisted_upis_cache

            blacklisted_upis = set()
            docs = db.collection('blacklisted_upi').where('isActive', '==', True).stream()

            for doc in docs:
                data = doc.to_dict()
                if 'upiId' in data:
                    blacklisted_upis.add(data['upiId'].lower())

            self.blacklisted_upis_cache = blacklisted_upis
            self.last_cache_update = datetime.now()
            logger.info(f"✅ Loaded {len(blacklisted_upis)} blacklisted UPI IDs from Firebase")
            return blacklisted_upis

        except Exception as e:
            logger.error(f"Error fetching blacklisted UPIs: {e}, using cache")
            return self.blacklisted_upis_cache

    def get_transaction_history(self, upi_id):
        """Get transaction history with safe fallbacks"""
        try:
            if not db:
                return self.get_default_transaction_history()

            # Get transactions from last 24 hours
            time_24h_ago = datetime.now() - timedelta(hours=24)

            transactions_ref = db.collection('transactions')
            recent_txns = transactions_ref.where('upiId', '==', upi_id)\
                                         .where('timestamp', '>=', time_24h_ago)\
                                         .limit(50)\
                                         .stream()

            transactions = []
            for doc in recent_txns:
                transactions.append(doc.to_dict())

            count_24h = len(transactions)
            total_amount = sum(txn.get('amount', 0) for txn in transactions)
            avg_amount = total_amount / count_24h if count_24h > 0 else 1000

            return {
                'count_24h': count_24h,
                'avg_amount': avg_amount,
                'success': True
            }

        except Exception as e:
            logger.error(f"Error fetching transaction history: {e}, using defaults")
            return self.get_default_transaction_history()

    def get_default_transaction_history(self):
        """Default transaction history when Firebase is unavailable"""
        return {
            'count_24h': 0,
            'avg_amount': 1000,
            'success': False
        }

    def train_model_safe(self):
        """Safe model training with fallbacks"""
        try:
            logger.info("🔄 Training ML model with Firebase data...")
            blacklisted_upis = self.get_blacklisted_upis()

            n_samples = 5000  # Reduced for faster training
            X = np.zeros((n_samples, len(self.feature_columns)))
            y = np.zeros(n_samples)

            for i in range(n_samples):
                # Mix of legitimate and suspicious patterns
                if i % 10 == 0 and blacklisted_upis:
                    # Use actual blacklisted patterns
                    upi_id = list(blacklisted_upis)[i % len(blacklisted_upis)]
                    is_fraud = 1
                else:
                    # Generate UPI IDs
                    upi_id = self.generate_upi_id(i % 3 == 0)  # 30% suspicious
                    is_fraud = 1 if i % 3 == 0 else 0

                # Extract features
                amount = np.random.lognormal(8, 1.2)  # Realistic amount distribution
                features = self.extract_features_safe(upi_id, amount)
                X[i] = features[0]
                y[i] = is_fraud

            # Train model
            self.model = RandomForestClassifier(
                n_estimators=50,  # Reduced for faster training
                max_depth=10,
                min_samples_split=10,
                class_weight='balanced',
                random_state=42
            )

            self.model.fit(X, y)

            # Save the model
            joblib.dump(self.model, 'upi_ml_model.pkl')
            logger.info("✅ ML model trained and saved successfully")

        except Exception as e:
            logger.error(f"Model training failed: {e}, using simple model")
            self.train_simple_model()

    def train_simple_model(self):
        """Very simple fallback model"""
        try:
            # Simple linear model as fallback
            from sklearn.linear_model import LogisticRegression

            n_samples = 1000
            X = np.random.randn(n_samples, 3)  # Only 3 basic features
            y = (X[:, 0] + X[:, 1] * 2) > 0  # Simple linear relationship

            self.model = LogisticRegression()
            self.model.fit(X, y)

            # Adjust feature columns for simple model
            self.feature_columns = ['amount', 'has_suspicious_keywords', 'is_blacklisted']
            logger.info("✅ Simple fallback model trained")

        except Exception as e:
            logger.error(f"Even simple model failed: {e}")
            self.model = None

    def generate_upi_id(self, is_suspicious=False):
        """Generate UPI IDs"""
        legitimate_names = ['john', 'mary', 'robert', 'alice', 'amit', 'priya', 'raj', 'neha']
        suspicious_keywords = ['quick', 'urgent', 'verify', 'security', 'bank','customer','abc','xyz','pqr']
        domains = ['okicici', 'oksbi', 'okaxis', 'ybl', 'paytm']

        if is_suspicious:
            prefix = np.random.choice(suspicious_keywords)
            number = np.random.randint(1000, 9999)
        else:
            prefix = np.random.choice(legitimate_names)
            number = np.random.randint(100, 999) if np.random.random() > 0.3 else ''

        domain = np.random.choice(domains)
        return f"{prefix}{number}@{domain}"

    def extract_features_safe(self, upi_id, amount, timestamp=None):
        """Safe feature extraction with fallbacks"""
        try:
            if timestamp is None:
                timestamp = datetime.now()

            # UPI ID features
            upi_entropy = self.calculate_entropy(upi_id)
            upi_length = len(upi_id)
            has_numeric = 1 if re.search(r'\d', upi_id) else 0
            has_suspicious_keywords = 1 if any(
                keyword in upi_id.lower() for keyword in
                ['quick', 'urgent', 'verify', 'security', 'bank', 'customer', 'support']
            ) else 0

            # Check if UPI is blacklisted
            is_blacklisted = 1 if upi_id.lower() in self.get_blacklisted_upis() else 0

            # Time features
            if isinstance(timestamp, (int, float)):
                timestamp = datetime.fromtimestamp(timestamp / 1000)

            hour_of_day = timestamp.hour
            is_weekend = 1 if timestamp.weekday() >= 5 else 0

            # Amount features
            amount_category = self.categorize_amount(amount)

            # Behavioral features (with fallback)
            txn_history = self.get_transaction_history(upi_id)
            transaction_frequency_risk = min(txn_history['count_24h'] / 10.0, 3.0)

            features = [
                amount, upi_entropy, upi_length, has_numeric,
                has_suspicious_keywords, hour_of_day, is_weekend,
                amount_category, transaction_frequency_risk, is_blacklisted
            ]

            return np.array(features).reshape(1, -1)

        except Exception as e:
            logger.error(f"Feature extraction failed: {e}, using defaults")
            # Return default features
            return np.array([amount, 2.0, 15, 0, 0, 12, 0, 1, 0.5, 0]).reshape(1, -1)

    def calculate_entropy(self, text):
        """Calculate Shannon entropy safely"""
        try:
            if len(text) <= 1:
                return 0
            counts = {}
            for char in text:
                counts[char] = counts.get(char, 0) + 1
            entropy = 0.0
            for count in counts.values():
                p = count / len(text)
                entropy -= p * np.log2(p)
            return entropy
        except:
            return 2.0  # Default entropy

    def categorize_amount(self, amount):
        """Categorize amount into risk levels"""
        if amount <= 1000:
            return 0  # Low
        elif amount <= 10000:
            return 1  # Medium
        elif amount <= 50000:
            return 2  # High
        else:
            return 3  # Very High

    def predict_safe(self, upi_id, amount, timestamp=None):
        """Safe prediction with multiple fallbacks"""
        try:
            # First, check if UPI is directly blacklisted
            blacklisted_upis = self.get_blacklisted_upis()
            if upi_id.lower() in blacklisted_upis:
                logger.info(f"🚨 Direct blacklist match: {upi_id}")
                return self.create_blacklisted_response(upi_id)

            # If no ML model, use rule-based system
            if self.model is None:
                return self.rule_based_fallback(upi_id, amount)

            # Try ML prediction
            features = self.extract_features_safe(upi_id, amount, timestamp)

            # Handle different model types
            if hasattr(self.model, 'predict_proba'):
                fraud_probability = self.model.predict_proba(features)[0, 1]
            else:
                # For models without predict_proba
                prediction = self.model.predict(features)[0]
                fraud_probability = 0.8 if prediction == 1 else 0.2

            risk_score = round(fraud_probability * 100, 2)

            # Apply rule-based boosts
            risk_score = self.apply_rule_boosts(upi_id, amount, risk_score)

            explanations = self.generate_explanations_safe(features[0], fraud_probability, upi_id)

            return {
                'risk_score': risk_score,
                'risk_level': self.get_risk_level(risk_score),
                'reasons': explanations,
                'ml_confidence': 85.0,
                'features_used': len(self.feature_columns),
                'blacklisted': False,
                'prediction_method': 'ml'
            }

        except Exception as e:
            logger.error(f"ML prediction failed: {e}, using rule-based fallback")
            return self.rule_based_fallback(upi_id, amount)

    def create_blacklisted_response(self, upi_id):
        """Create response for blacklisted UPI"""
        return {
            'risk_score': 95.0,
            'risk_level': 'HIGH',
            'reasons': ['UPI ID found in blacklist database'],
            'ml_confidence': 99.0,
            'features_used': 1,
            'blacklisted': True,
            'prediction_method': 'blacklist'
        }

    def apply_rule_boosts(self, upi_id, amount, base_score):
        """Apply rule-based boosts to ML score"""
        risk_score = base_score

        # Boost for suspicious keywords
        if any(keyword in upi_id.lower() for keyword in ['quick', 'urgent', 'verify']):
            risk_score = min(risk_score + 25, 95.0)

        # Boost for high amounts
        if amount > 50000:
            risk_score = min(risk_score + 20, 95.0)
        elif amount > 100000:
            risk_score = min(risk_score + 30, 95.0)

        return risk_score

    def generate_explanations_safe(self, features, probability, upi_id):
        """Safe explanation generation"""
        try:
            explanations = []

            # Check for blacklisting first
            if upi_id.lower() in self.get_blacklisted_upis():
                explanations.append("UPI ID found in blacklist database")

            # Amount-based explanations
            amount = features[0]
            if amount > 50000:
                explanations.append("High transaction amount detected")
            elif amount > 100000:
                explanations.append("Very high transaction amount")

            # UPI pattern explanations
            if any(keyword in upi_id.lower() for keyword in ['quick', 'urgent', 'verify']):
                explanations.append("Suspicious keywords in UPI ID")

            # Add ML confidence explanation
            if probability > 0.7 and not explanations:
                explanations.append("Multiple risk factors detected by ML analysis")

            if not explanations:
                if probability > 0.6:
                    explanations.append("Suspicious patterns detected")
                else:
                    explanations.append("Transaction appears normal")

            return explanations[:3]  # Limit to top 3 reasons

        except Exception as e:
            logger.error(f"Explanation generation failed: {e}")
            return ["Transaction analysis completed"]

    def get_risk_level(self, risk_score):
        """Convert risk score to Android-compatible risk level"""
        if risk_score >= 70:
            return "HIGH"
        elif risk_score >= 30:
            return "MEDIUM"
        else:
            return "LOW"

    def rule_based_fallback(self, upi_id, amount):
        """Reliable rule-based fallback system"""
        risk_score = 10.0
        reasons = []

        # Check blacklist first
        if upi_id.lower() in self.get_blacklisted_upis():
            risk_score = 95.0
            reasons.append("UPI ID found in blacklist database")
        else:
            # Amount rules
            if amount > 50000:
                risk_score += 40
                reasons.append("High transaction amount")
            elif amount > 100000:
                risk_score += 50
                reasons.append("Very high transaction amount")

            # UPI pattern rules
            suspicious_keywords = ['quick', 'urgent', 'verify', 'security', 'bank', 'customer']
            for keyword in suspicious_keywords:
                if keyword in upi_id.lower():
                    risk_score += 30
                    reasons.append(f"Suspicious UPI pattern: '{keyword}'")
                    break

        risk_score = min(risk_score, 100.0)
        risk_level = self.get_risk_level(risk_score)

        if not reasons:
            reasons = ["Transaction appears normal"]

        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'reasons': reasons,
            'ml_confidence': 0,
            'features_used': 0,
            'fallback_used': True,
            'blacklisted': upi_id.lower() in self.get_blacklisted_upis(),
            'prediction_method': 'rule_based'
        }

# Initialize ML detector
ml_detector = MLFraudDetector()

# ==================== ANDROID API ENDPOINTS ====================

@app.route('/')
def home():
    return jsonify({
        'message': 'UPI Fraud Detection API is running!',
        'status': 'active',
        'ml_status': 'ready' if ml_detector.model else 'training',
        'firebase_status': 'connected' if db else 'disconnected',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/test')
def test():
    return jsonify({
        'message': 'API is working!',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/analyze-transaction', methods=['GET', 'POST', 'OPTIONS'])
def analyze_transaction():
    """MAIN ENDPOINT - Called by Android app"""
    try:
        if request.method == 'OPTIONS':
            return '', 200

        if request.method == 'GET':
            return jsonify({
                'message': 'Send POST request with transaction data',
                'example_request': {
                    'upiId': 'user@okicici',
                    'amount': 1500.50,
                    'recipientName': 'John Doe'
                }
            })

        # Handle POST request
        data = request.get_json()

        if not data:
            return jsonify({
                'success': False,
                'error': 'No JSON data provided'
            }), 400

        # Validate required fields
        required_fields = ['upiId', 'amount', 'recipientName']
        missing_fields = [field for field in required_fields if field not in data]

        if missing_fields:
            return jsonify({
                'success': False,
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400

        # Extract and validate data
        upi_id = str(data['upiId']).strip()
        try:
            amount = float(data['amount'])
        except (ValueError, TypeError):
            return jsonify({
                'success': False,
                'error': 'Invalid amount format'
            }), 400

        recipient_name = str(data['recipientName']).strip()
        timestamp = data.get('timestamp', datetime.now().timestamp() * 1000)

        logger.info(f"📱 Analyzing: UPI={upi_id}, Amount={amount}")

        # Get prediction (this is now safe with multiple fallbacks)
        ml_result = ml_detector.predict_safe(upi_id, amount, timestamp)

        # Prepare Android-compatible response
        response_data = {
            'success': True,
            'analysis': {
                'risk_score': ml_result['risk_score'],
                'risk_level': ml_result['risk_level'],
                'reasons': ml_result['reasons'],
                'transaction_id': f"TXN{int(datetime.now().timestamp())}"
            },
            'timestamp': datetime.now().isoformat()
        }

        logger.info(f"✅ Analysis complete: {upi_id} -> {ml_result['risk_level']}")

        return jsonify(response_data)

    except Exception as e:
        logger.error(f"❌ Critical error in analyze-transaction: {str(e)}")
        logger.error(traceback.format_exc())

        # Ultimate fallback - always return a valid response
        return jsonify({
            'success': True,
            'analysis': {
                'risk_score': 50.0,
                'risk_level': 'MEDIUM',
                'reasons': ['System analysis in progress'],
                'transaction_id': f"TXN{int(datetime.now().timestamp())}"
            },
            'timestamp': datetime.now().isoformat(),
            'note': 'Fallback response due to system issues'
        })

@app.route('/status')
def status():
    """Comprehensive status check"""
    return jsonify({
        'api_status': 'running',
        'ml_model': 'ready' if ml_detector.model else 'not_ready',
        'firebase': 'connected' if db else 'disconnected',
        'blacklisted_upis_count': len(ml_detector.get_blacklisted_upis()),
        'timestamp': datetime.now().isoformat()
    })

if __name__ == '__main__':
    app.run(debug=True)