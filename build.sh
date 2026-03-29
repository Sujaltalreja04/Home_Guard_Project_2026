#!/bin/bash
# Render build script for face recognition API

set -e

echo "🔧 Installing Python dependencies..."
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

echo "✅ Build complete! Render will start the app using Procfile"
