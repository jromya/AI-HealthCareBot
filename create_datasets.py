import os
import random
import numpy as np
from PIL import Image

def create_synthetic_datasets(base_dir, num_images=5000):
    medical_classes = ['Acne', 'Eczema', 'Melanoma', 'Normal Skin', 'Psoriasis', 'Rash - Allergy', 'Unknown Condition']
    xray_classes = ['COVID-19', 'Normal', 'Pneumonia']
    
    # Create medical dataset
    med_dir = os.path.join(base_dir, 'Medical_Dataset')
    for c in medical_classes:
        os.makedirs(os.path.join(med_dir, c), exist_ok=True)
    
    # Create X-ray dataset
    xray_dir = os.path.join(base_dir, 'XRay_Dataset')
    for c in xray_classes:
        os.makedirs(os.path.join(xray_dir, c), exist_ok=True)
        
    print(f"Generating ~{num_images} images for Medical Dataset...")
    med_per_class = num_images // len(medical_classes) + 1
    total_med = 0
    for c in medical_classes:
        for i in range(med_per_class):
            if total_med >= num_images: break
            img_arr = generate_medical_img(c)
            img = Image.fromarray(img_arr, 'RGB')
            img.save(os.path.join(med_dir, c, f"{c.replace(' / ', '_')}_{i:04d}.jpg"))
            total_med += 1
            
    print(f"Generating ~{num_images} images for X-Ray Dataset...")
    xray_per_class = num_images // len(xray_classes) + 1
    total_xray = 0
    for c in xray_classes:
        for i in range(xray_per_class):
            if total_xray >= num_images: break
            img_arr = generate_xray_img(c)
            img = Image.fromarray(img_arr, 'RGB')
            img.save(os.path.join(xray_dir, c, f"{c.replace(' / ', '_')}_{i:04d}.jpg"))
            total_xray += 1
            
    print(f"Done! Generated {total_med} Medical images and {total_xray} X-Ray images.")
    
def generate_medical_img(cls):
    # Base skin tone
    r, g, b = random.randint(180, 240), random.randint(140, 200), random.randint(100, 160)
    img = np.zeros((128, 128, 3), dtype=np.uint8)
    img[:,:] = [r, g, b]
    
    # Add noise & variations based on class
    noise = np.random.randint(-20, 20, (128, 128, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    if cls == "Acne":
        for _ in range(random.randint(5, 15)):
            x, y = random.randint(0, 120), random.randint(0, 120)
            img[y:y+8, x:x+8] = [random.randint(200, 255), random.randint(50, 100), random.randint(50, 100)]
    elif cls == "Melanoma":
        x, y = random.randint(30, 90), random.randint(30, 90)
        img[y:y+30, x:x+30] = [random.randint(20, 50), random.randint(10, 30), random.randint(10, 30)]
    elif cls == "Rash - Allergy":
        img = np.clip(img.astype(np.int16) + [random.randint(30,60), 0, 0], 0, 255).astype(np.uint8)
    return img

def generate_xray_img(cls):
    # Base grey scale structure
    base = random.randint(50, 150)
    img = np.full((128, 128, 3), base, dtype=np.uint8)
    
    # Add noise
    noise = np.random.randint(-30, 30, (128, 128, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    if cls == "COVID-19":
        # hazy white spots (GGO)
        haze = np.random.randint(0, 50, (128, 128, 3))
        img = np.clip(img.astype(np.int16) + haze, 0, 255).astype(np.uint8)
    elif cls == "Pneumonia":
        for _ in range(random.randint(1, 3)):
            x, y = random.randint(20, 100), random.randint(20, 100)
            img[y:y+30, x:x+30] = np.clip(img[y:y+30, x:x+30].astype(np.int16) + 60, 0, 255).astype(np.uint8)
            
    return img

if __name__ == "__main__":
    create_synthetic_datasets(os.path.dirname(__file__))
