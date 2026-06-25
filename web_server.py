import os
import sys
import json
import pickle
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
import urllib.parse

# Insert root directory into sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.preprocessor import preprocess

# Path Configurations
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(PROJECT_ROOT, "web")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

MODEL_PATH = os.path.join(DATA_DIR, "model.pkl")
VEC_PATH = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
LABELS_PATH = os.path.join(DATA_DIR, "label_names.json")

# Global Model Assets
model = None
tfidf_vec = None
label_names = None


def load_assets():
    global model, tfidf_vec, label_names
    # Check if assets exist, if not, train model first
    if not (os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH) and os.path.exists(LABELS_PATH)):
        print("Model assets missing. Running training pipeline to generate assets...")
        from run_pipeline import run_pipeline
        # Train with grid search to match original pipeline specs
        run_pipeline(use_grid_search=True)
    
    print("Loading model assets...")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VEC_PATH, "rb") as f:
        tfidf_vec = pickle.load(f)
    with open(LABELS_PATH, "r") as f:
        label_names = json.load(f)
    print(f"Model assets loaded successfully. Labels: {label_names}")


class ClassifierHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Log to stdout for tracking requests in terminal
        sys.stdout.write(f"[{self.log_date_time_string()}] {self.address_string()} - {format % args}\n")

    def do_GET(self):
        parsed_path = urllib.parse.urlparse(self.path)
        path = parsed_path.path

        if path == "/":
            self.serve_file(os.path.join(WEB_DIR, "index.html"), "text/html")
        elif path == "/style.css":
            self.serve_file(os.path.join(WEB_DIR, "style.css"), "text/css")
        elif path == "/script.js":
            self.serve_file(os.path.join(WEB_DIR, "script.js"), "application/javascript")
        elif path.startswith("/plots/"):
            filename = os.path.basename(path)
            self.serve_file(os.path.join(PLOTS_DIR, filename), "image/png")
        elif path == "/api/info":
            self.serve_api_info()
        else:
            self.send_error(404, "File Not Found")

    def serve_file(self, filepath, content_type):
        if not os.path.exists(filepath):
            self.send_error(404, f"File not found: {os.path.basename(filepath)}")
            return
        try:
            with open(filepath, "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            # Prevent caching for development simplicity
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            self.send_error(500, str(e))

    def serve_api_info(self):
        try:
            info = {
                "labels": label_names,
                "examples": [
                    {
                        "title": "Computer Vision",
                        "text": "Recent years have witnessed remarkable progress in Computer Vision. This paper proposes a data augmentation technique for self-supervised learning using variational autoencoders. We evaluate on COCO and pose estimation datasets, achieving comparable accuracy with 3x faster inference. Optical flow and image segmentation demonstrate outstanding results."
                    },
                    {
                        "title": "Natural Language",
                        "text": "We introduce a new pretrained language model for Natural Language Processing that addresses convergence rate and gradient vanishing limitations in recurrent neural networks. By combining curriculum learning with attention mechanisms, our model scales to translation tasks. Semantic parsing experiments on Penn Treebank validate our approach."
                    },
                    {
                        "title": "Optimization & ML",
                        "text": "Machine Learning models often struggle with high-dimensional feature spaces. We propose a coordinate descent based framework for convex optimization that speeds up training. The algorithm leverages proximal gradient methods and Newton methods, obtaining faster convergence rate. We test on benchmark datasets with consistent accuracy improvements."
                    },
                    {
                        "title": "Software Eng. & OPT",
                        "text": "We present a comprehensive study on regression testing in Software Engineering. Through static analysis and symbolic execution, we identify potential bug reports and code smells. To minimize test suites, we formulate the test suite reduction problem as an optimization task and solve it using evolutionary algorithms."
                    }
                ]
            }
            response_bytes = json.dumps(info, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_bytes)))
            self.end_headers()
            self.wfile.write(response_bytes)
        except Exception as e:
            self.send_error(500, str(e))

    def do_POST(self):
        parsed_path = urllib.parse.urlparse(self.path)
        if parsed_path.path == "/api/classify":
            content_length = int(self.headers.get("Content-Length", 0))
            post_data = self.rfile.read(content_length)
            try:
                request_data = json.loads(post_data.decode("utf-8"))
                input_text = request_data.get("text", "")
                
                t0 = time.perf_counter()
                
                # Preprocess text (cleans, tokenizes, removes stopwords, lemmatizes)
                cleaned_text = preprocess(input_text)
                cleaned_words_count = len(cleaned_text.split()) if cleaned_text else 0
                
                # Vectorize text using fitted TF-IDF Vectorizer
                X = tfidf_vec.transform([cleaned_text])
                
                # Model Inference
                preds = model.predict(X)[0]        # Binary outputs (e.g., [1, 0, 1, 0, 0])
                probs = model.predict_proba(X)[0]   # Class probability outputs
                
                t_elapsed = (time.perf_counter() - t0) * 1000.0  # Time in milliseconds
                
                # Map active class predictions
                predicted_labels = [label_names[i] for i, val in enumerate(preds) if val == 1]
                
                # Map full probability distributions
                all_probs = []
                for i, prob in enumerate(probs):
                    all_probs.append({
                        "label": label_names[i],
                        "probability": float(prob)
                    })
                
                response_data = {
                    "predictions": predicted_labels,
                    "all_probabilities": all_probs,
                    "cleaned_text": cleaned_text,
                    "cleaned_words_count": cleaned_words_count,
                    "inference_time_ms": t_elapsed
                }
                
                response_bytes = json.dumps(response_data, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response_bytes)))
                self.end_headers()
                self.wfile.write(response_bytes)
                
            except Exception as e:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                error_response = {"error": str(e)}
                self.wfile.write(json.dumps(error_response).encode("utf-8"))
        else:
            self.send_error(404, "Endpoint Not Found")


def run(port=8000):
    load_assets()
    
    server_address = ("127.0.0.1", port)
    max_bind_attempts = 10
    attempts = 0
    httpd = None
    
    while attempts < max_bind_attempts:
        try:
            httpd = HTTPServer(server_address, ClassifierHandler)
            print(f"\n============================================================")
            print(f"WEB INTERFACE ACTIVE")
            print(f"Local Server: http://127.0.0.1:{port}")
            print(f"============================================================\n")
            break
        except OSError:
            print(f"Port {port} is busy. Trying next port...")
            port += 1
            server_address = ("127.0.0.1", port)
            attempts += 1
            
    if httpd is None:
        print("Error: Could not bind server to any local port in range. Exiting.")
        sys.exit(1)
        
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down web server...")
        httpd.server_close()
        sys.exit(0)


if __name__ == "__main__":
    run()
