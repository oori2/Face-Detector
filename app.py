import cv2
import os
import numpy as np
import base64
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS


app = Flask(__name__)

CORS(app)


cascade_filename = 'haarcascade_frontalface_default.xml'
cascade_path = os.path.join(cv2.data.haarcascades, cascade_filename)

face_cascade = cv2.CascadeClassifier()
if not face_cascade.load(cascade_path):
    print(f"--- FATAL ERROR: Could not load Haar cascade classifier ---")
    print(f"Expected path: {cascade_path}")
    print("Please ensure OpenCV is installed correctly (`pip install opencv-python`)")
    exit()
else:
    print(f"Successfully loaded Haar cascade model: {cascade_filename}")



def base64_to_image(base64_string):
    """Converts a Base64 string (from the web) into an OpenCV image."""
    try:
        
        if "," in base64_string:
            header, base64_data = base64_string.split(",", 1)
        else:
            base64_data = base64_string
            
       
        img_bytes = base64.b64decode(base64_data)
        
        nparr = np.frombuffer(img_bytes, np.uint8)
       
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print(f"Error decoding base64 string: {e}")
        return None


def image_to_base64(image):
    """Converts an OpenCV image (with rectangles) back to a Base64 string."""
   
    _, buffer = cv2.imencode('.png', image)
    
    img_base64 = base64.b64encode(buffer).decode('utf-8')
   
    return f"data:image/png;base64,{img_base64}"


@app.route('/detect', methods=['POST'])
def detect_faces_api():
    """Receives an image, detects faces, and returns the processed image."""
    try:
        data = request.json
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        
        image = base64_to_image(data['image'])
        if image is None:
            return jsonify({'error': 'Invalid image data. Could not decode.'}), 400

       
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

      
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.2,  
            minNeighbors=5,   
            minSize=(30, 30)  
        )
        
        print(f"Found {len(faces)} face(s)")
        
        
        for (x, y, w, h) in faces:
            cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
        
        
        
        processed_image_base64 = image_to_base64(image)
        
        
        return jsonify({
            'image': processed_image_base64,
            'face_count': len(faces)
        })

    except Exception as e:
        print(f"Error during detection: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/')
def index():
    """Serves the index.html file."""
    
    return send_from_directory('.', 'index.html')


if __name__ == '__main__':
    print("Starting Flask server...")
    print("Open http://127.0.0.1:5000 in your browser to use the app.")
    
    app.run(port=5000, debug=True)

