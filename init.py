from flask import Flask
from flask_cors import CORS
import os

def create_app():
    app = Flask(__name__)
    CORS(app)  # Enable CORS for all routes

    # Configuration
    app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-123')
    app.config['FIREBASE_CREDENTIALS'] = 'firebase-service-account.json'

    # Register blueprints or routes
    from .app import main_routes
    app.register_blueprint(main_routes)

    return app