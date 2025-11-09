"""
Unit 5: Face Recognition with InsightFace
This version downloads images from URLs automatically
"""

import os
import cv2
import numpy as np
import urllib.request
import ssl
import time
from insightface.app import FaceAnalysis

DESKTOP_OUT = r"C:\Users\Asus\OneDrive\Desktop\CV_Outputs"
os.makedirs(DESKTOP_OUT, exist_ok=True)

def url_read_bytes(url, retries=3, timeout=20):
    """Download image from URL"""
    ctx = ssl.create_default_context()
    last_err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                                  "Chrome/122.0 Safari/537.36"
                },
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except Exception as e:
            last_err = e
            time.sleep(1.2*(i+1))
    raise last_err

def url_imread(url):
    """Read image from URL"""
    data = url_read_bytes(url)
    arr = np.asarray(bytearray(data), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image from {url}")
    return img

print("\n" + "="*70)
print(" "*15 + "[Unit 5] Face Recognition with InsightFace")
print("="*70)

# Initialize InsightFace
print("\n[Step 1] Initializing InsightFace model...")
print("   (This will download models on first run - ~100MB)")
try:
    app = FaceAnalysis(providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("   ✓ Model loaded successfully!\n")
except Exception as e:
    print(f"   ✗ Error loading model: {e}")
    print("   Please install: pip install insightface onnxruntime")
    exit()

# Download reference images (famous historical figures)
print("[Step 2] Downloading reference images...")

ref_urls = {
    'Einstein': [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Einstein_1921_by_F_Schmutzer_-_restoration.jpg/400px-Einstein_1921_by_F_Schmutzer_-_restoration.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/d/d3/Albert_Einstein_Head.jpg/400px-Albert_Einstein_Head.jpg",
    ],
    'Group_Person': [
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/TheFiveGymnasts.jpg/400px-TheFiveGymnasts.jpg",
        "https://upload.wikimedia.org/wikipedia/commons/thumb/7/7e/Officer_candidate_school_student.jpg/400px-Officer_candidate_school_student.jpg",
    ]
}

# Test image URLs (will try to match faces here)
test_urls = [
    "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3e/Einstein_1921_by_F_Schmutzer_-_restoration.jpg/600px-Einstein_1921_by_F_Schmutzer_-_restoration.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/TheFiveGymnasts.jpg/800px-TheFiveGymnasts.jpg",
]

# Build face database
face_db = {}

print("\n[Step 3] Building face recognition database...")
for name, urls in ref_urls.items():
    success = False
    for url in urls:
        try:
            print(f"   • Loading {name}...", end=" ")
            img = url_imread(url)
            
            # Detect face
            faces = app.get(img)
            if len(faces) > 0:
                face_db[name] = {
                    'embedding': faces[0].embedding,
                    'image': img
                }
                print(f"✓ Success!")
                cv2.imwrite(os.path.join(DESKTOP_OUT, f"U5_Ref_{name}.jpg"), img)
                success = True
                break
            else:
                print(f"✗ No face detected, trying next...")
        except Exception as e:
            print(f"✗ Error: {str(e)[:50]}")
    
    if not success:
        print(f"   ✗ Failed to load {name}")

if len(face_db) == 0:
    print("\n   ✗ ERROR: No reference faces loaded!")
    print("   Please check your internet connection")
    exit()

print(f"\n   ✓ Database built with {len(face_db)} reference face(s)")

# Load test image
print("\n[Step 4] Loading test image for recognition...")
test_img = None
for i, url in enumerate(test_urls):
    try:
        print(f"   • Attempt {i+1}...", end=" ")
        test_img = url_imread(url)
        print(f"✓ Loaded! Size: {test_img.shape[1]}x{test_img.shape[0]}")
        break
    except Exception as e:
        print(f"✗ Failed")

if test_img is None:
    print("\n   ✗ ERROR: Could not load test image")
    exit()

# Perform face recognition
print("\n[Step 5] Performing face recognition...")

# Detect faces in test image
faces = app.get(test_img)
print(f"   • Detected {len(faces)} face(s) in test image")

if len(faces) == 0:
    print("   ✗ No faces detected in test image!")
    cv2.imwrite(os.path.join(DESKTOP_OUT, "U5_Test_NoFaces.jpg"), test_img)
    exit()

# Create visualization
vis_img = test_img.copy()
h, w = vis_img.shape[:2]

# Recognition results storage
results = []

# Process each detected face
for idx, face in enumerate(faces):
    # Get face embedding
    test_embedding = face.embedding
    
    # Calculate similarity with all faces in database
    best_match = None
    best_similarity = -1
    similarities = {}
    
    for name, data in face_db.items():
        # Calculate cosine similarity
        ref_embedding = data['embedding']
        similarity = np.dot(test_embedding, ref_embedding) / \
                    (np.linalg.norm(test_embedding) * np.linalg.norm(ref_embedding))
        
        similarities[name] = similarity
        
        if similarity > best_similarity:
            best_similarity = similarity
            best_match = name
    
    # Get bounding box
    bbox = face.bbox.astype(int)
    x1, y1, x2, y2 = bbox
    
    # Ensure coordinates are within image bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    
    # Determine if it's a match (threshold = 0.35)
    threshold = 0.35
    if best_similarity > threshold:
        label = f"{best_match}"
        label2 = f"Match: {best_similarity:.3f}"
        color = (0, 255, 0)  # Green for match
        status = "MATCHED"
    else:
        label = "Unknown"
        label2 = f"Score: {best_similarity:.3f}"
        color = (0, 0, 255)  # Red for unknown
        status = "UNKNOWN"
    
    # Draw rectangle
    thickness = max(2, int(min(w, h) / 200))
    cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, thickness)
    
    # Draw labels with background
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(w, h) / 1000)
    font_thickness = max(1, int(font_scale * 2))
    
    # Label 1 (name)
    (label_w, label_h), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
    y_pos = max(y1 - 10, label_h + 5)
    cv2.rectangle(vis_img, (x1, y_pos - label_h - 5), (x1 + label_w + 10, y_pos + 5), color, -1)
    cv2.putText(vis_img, label, (x1 + 5, y_pos), font, font_scale, (255, 255, 255), font_thickness)
    
    # Label 2 (score)
    (label2_w, label2_h), _ = cv2.getTextSize(label2, font, font_scale * 0.7, font_thickness)
    cv2.rectangle(vis_img, (x1, y2), (x1 + label2_w + 10, y2 + label2_h + 10), color, -1)
    cv2.putText(vis_img, label2, (x1 + 5, y2 + label2_h + 5), font, font_scale * 0.7, (255, 255, 255), font_thickness)
    
    # Store results
    result = {
        'face_num': idx + 1,
        'best_match': best_match,
        'similarity': best_similarity,
        'status': status,
        'all_similarities': similarities
    }
    
    # Get age and gender if available
    if hasattr(face, 'age'):
        result['age'] = int(face.age)
    if hasattr(face, 'gender'):
        result['gender'] = 'Male' if face.gender == 1 else 'Female'
    
    results.append(result)

# Print detailed results
print("\n" + "="*70)
print(" "*25 + "RECOGNITION RESULTS")
print("="*70)

for result in results:
    print(f"\n   Face #{result['face_num']}:")
    print(f"      Match: {result['best_match']}")
    print(f"      Confidence: {result['similarity']:.4f} ({result['similarity']*100:.1f}%)")
    
    if result['status'] == 'MATCHED':
        print(f"      Status: ✓ MATCHED")
    else:
        print(f"      Status: ✗ UNKNOWN (below threshold)")
    
    print(f"\n      All Similarities:")
    for name, sim in sorted(result['all_similarities'].items(), key=lambda x: x[1], reverse=True):
        bar = "█" * int(sim * 20)
        print(f"         {name:15s}: {sim:.4f} {bar}")
    
    if 'age' in result:
        print(f"\n      Estimated Age: ~{result['age']} years")
    if 'gender' in result:
        print(f"      Gender: {result['gender']}")

# Save results
output_orig = os.path.join(DESKTOP_OUT, "U5_Test_Original.jpg")
output_result = os.path.join(DESKTOP_OUT, "U5_Recognition_Result.jpg")

cv2.imwrite(output_orig, test_img)
cv2.imwrite(output_result, vis_img)

print(f"\n   ✓ Original saved: {output_orig}")
print(f"   ✓ Result saved: {output_result}")

# Face similarity matrix
if len(face_db) >= 2:
    print("\n" + "="*70)
    print(" "*20 + "FACE SIMILARITY MATRIX")
    print("="*70)
    
    names = list(face_db.keys())
    n = len(names)
    similarity_matrix = np.zeros((n, n))
    
    for i, name1 in enumerate(names):
        for j, name2 in enumerate(names):
            emb1 = face_db[name1]['embedding']
            emb2 = face_db[name2]['embedding']
            sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
            similarity_matrix[i, j] = sim
    
    print("\n   " + "".join([f"{name:>18}" for name in names]))
    for i, name in enumerate(names):
        print(f"   {name:<18}" + "".join([f"{similarity_matrix[i,j]:>18.4f}" for j in range(n)]))

print("\n" + "="*70)
print(" "*15 + "✓ [Unit 5] Complete!")
print("="*70)

print(f"\n   All outputs saved to: {DESKTOP_OUT}\n")

print("   [Interpretation Guide]")
print("   • Similarity > 0.35 → Match (green box)")
print("   • Similarity > 0.60 → Very strong match")
print("   • Similarity < 0.35 → Unknown (red box)")
print("\n   [Customization]")
print("   • Replace ref_urls with your own images")
print("   • Adjust threshold for stricter/looser matching")
print("   • Use GPU: providers=['CUDAExecutionProvider']")

try:
    os.startfile(DESKTOP_OUT)
except Exception:
    pass