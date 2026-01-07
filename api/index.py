# api/index.py
import sys
import os

# pastikan root project masuk sys.path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from app import create_app

app = create_app()
