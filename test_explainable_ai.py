#!/usr/bin/env python3
"""
Test script for explainable AI deepfake detection system
"""

import sys
import os
from PIL import Image
import requests
from io import BytesIO

def test_explainable_ai():
    """Test the explainable AI functionality"""
    print("Testing Explainable AI Deepfake Detection System")
    print("=" * 50)
    
    try:
        # Test imports
        print("1. Testing imports...")
        from explainable_ai import DeepfakeExplainer
        print("Successfully imported DeepfakeExplainer")
        
        # Initialize explainer
        print("\n2. Initializing explainer...")
        explainer = DeepfakeExplainer()
        print("Successfully initialized explainer")
        
        # Test with a sample image (you can replace this with your test image)
        print("\n3. Testing with sample image...")
        
        # Create a simple test image if no real image is available
        test_image = Image.new('RGB', (224, 224), color='red')
        
        print("Created test image")
        
        # Test explanation generation
        print("\n4. Generating explanation...")
        result = explainer.explain_prediction(test_image)
        
        if result["success"]:
            print("Successfully generated explanation")
            print(f"   Prediction: {result['prediction']}")
            print(f"   Confidence: {result['confidence']:.2f}%")
            
            if "region_analysis" in result:
                regions = result["region_analysis"]
                if "region_scores" in regions:
                    print(f"   Detected {len(regions['region_scores'])} facial regions")
                else:
                    print("   No facial regions detected (expected for test image)")
            
            print("Explainable AI system is working correctly!")
            
        else:
            print(f"Error generating explanation: {result.get('error', 'Unknown error')}")
            return False
            
    except ImportError as e:
        print(f"Import error: {e}")
        print("   Please install missing packages with: pip install -r requirements.txt")
        return False
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False
    
    return True

def test_flask_app():
    """Test if Flask app dependencies are available"""
    print("\n" + "=" * 50)
    print("Testing Flask App Dependencies")
    print("=" * 50)
    
    try:
        import flask
        import transformers
        import torch
        import cv2
        import mediapipe
        print("All Flask app dependencies are available")
        return True
    except ImportError as e:
        print(f"Missing dependency: {e}")
        return False

def main():
    """Main test function"""
    print("Deepfake Detection with Explainable AI - Test Suite")
    print("=" * 60)
    
    # Test explainable AI
    ai_test_passed = test_explainable_ai()
    
    # Test Flask dependencies
    flask_test_passed = test_flask_app()
    
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Explainable AI: {'PASSED' if ai_test_passed else 'FAILED'}")
    print(f"Flask Dependencies: {'PASSED' if flask_test_passed else 'FAILED'}")
    
    if ai_test_passed and flask_test_passed:
        print("\nAll tests passed! Your explainable AI system is ready.")
        print("\nTo start the Flask app, run:")
        print("   python app.py")
        print("\nThen open http://localhost:5000 in your browser.")
    else:
        print("\nSome tests failed. Please check the errors above.")
        print("   Make sure to install all requirements: pip install -r requirements.txt")
    
    return ai_test_passed and flask_test_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)