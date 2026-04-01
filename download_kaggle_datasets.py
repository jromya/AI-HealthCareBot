import os
import shutil
import sys
import subprocess

def install_opendatasets():
    try:
        import opendatasets as od
    except ImportError:
        print("Installing opendatasets for Kaggle downloads...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opendatasets", "kaggle"])
        import opendatasets as od
    return od

def structure_medical_dataset(dermnet_path, base_medical_dir):
    """
    Dermnet comes with train and test folders with many classes.
    We will map relevant classes to our Medical_Dataset classes.
    """
    print("\nStructuring Medical Dataset...")
    
    # Mapping DermNet classes to our expected classes (Covering All Body Parts)
    class_mapping = {
        'Acne and Rosacea Photos': 'Acne',
        'Eczema Photos': 'Eczema',
        'Melanoma Skin Cancer Nevi and Moles': 'Melanoma',
        'Psoriasis pictures Lichen Planus and related diseases': 'Psoriasis',
        'Urticaria Hives': 'Rash - Allergy',
        'Cellulitis Impetigo and other Bacterial Infections': 'Bacterial Infection',
        'Fungal Infections Photos': 'Fungal Infection',
        'Herpes HPV and other STDs Photos': 'Viral Infection',
        'Tinea Ringworm Candidiasis and other Fungal Infections': 'Ringworm',
        'Warts Molluscum and other Viral Infections': 'Warts',
        'Lupus and other Connective Tissue diseases': 'Lupus',
        'Vascular Tumors': 'Vascular Tumors',
        'Vasculitis Photos': 'Vasculitis',
        'Systemic Disease': 'Systemic Signs',
        'Hair and Scalp Diseases': 'Hair - Scalp',
        'Nail Diseases and Pigmentation': 'Nail Disorders'
    }
    
    for split in ['train', 'test']:
        split_path = os.path.join(dermnet_path, split)
        if not os.path.exists(split_path): continue
        
        for folder in os.listdir(split_path):
            if folder in class_mapping:
                target_cls = class_mapping[folder]
                target_dir = os.path.join(base_medical_dir, target_cls)
                os.makedirs(target_dir, exist_ok=True)
                
                src_dir = os.path.join(split_path, folder)
                for img in os.listdir(src_dir):
                    src_img = os.path.join(src_dir, img)
                    dst_img = os.path.join(target_dir, f"{split}_{img}")
                    shutil.copy(src_img, dst_img)
                    
    print("Medical Dataset successfully mapped from DermNet!")

def structure_xray_dataset(xray_base_path, base_xray_dir):
    """
    Chest X-ray (Pneumonia) comes with train/test/val folders and NORMAL / PNEUMONIA classes.
    """
    print("\nStructuring X-Ray Dataset...")
    
    # We will grab NORMAL and PNEUMONIA
    # (COVID-19 typically needs an additional dataset, but we will structure what we have)
    
    for split in ['train', 'test', 'val']:
        split_path = os.path.join(xray_base_path, 'chest_xray', split)
        if not os.path.exists(split_path): continue
        
        for cls in ['NORMAL', 'PNEUMONIA']:
            src_dir = os.path.join(split_path, cls)
            if not os.path.exists(src_dir): continue
            
            target_cls = 'Normal' if cls == 'NORMAL' else 'Pneumonia'
            target_dir = os.path.join(base_xray_dir, target_cls)
            os.makedirs(target_dir, exist_ok=True)
            
            for img in os.listdir(src_dir):
                src_img = os.path.join(src_dir, img)
                dst_img = os.path.join(target_dir, f"{split}_{img}")
                shutil.copy(src_img, dst_img)
                
    print("X-Ray Dataset successfully mapped from Chest X-Ray dataset!")
    
def structure_other_datasets(brain_path, eye_path, bone_path, other_dir):
    """
    Structuring Brain MRI, Eye Fundus and Bone Fracture datasets.
    """
    print("\nStructuring Other Disease Datasets (Brain, Eye, Bone)...")
    
    # 1. Brain MRI (Tumor Types)
    for split in ['Training', 'Testing']:
        p = os.path.join(brain_path, split)
        if not os.path.exists(p): continue
        for folder in os.listdir(p):
            target_cls = f"Brain_{folder}"
            target_dir = os.path.join(other_dir, target_cls)
            os.makedirs(target_dir, exist_ok=True)
            
            src_dir = os.path.join(p, folder)
            for img in os.listdir(src_dir):
                shutil.copy(os.path.join(src_dir, img), os.path.join(target_dir, f"{split}_{img}"))

    # 2. Eye Fundus
    if eye_path and os.path.exists(eye_path):
        for folder in os.listdir(eye_path):
            src_dir = os.path.join(eye_path, folder)
            if os.path.isdir(src_dir):
                target_cls = f"Eye_{folder}"
                target_dir = os.path.join(other_dir, target_cls)
                os.makedirs(target_dir, exist_ok=True)
                for img in os.listdir(src_dir):
                    shutil.copy(os.path.join(src_dir, img), os.path.join(target_dir, img))

    # 3. Bone Fracture
    for split in ['train', 'val', 'test']:
        p = os.path.join(bone_path, split)
        if not os.path.exists(p): continue
        for folder in os.listdir(p):
            target_cls = f"Bone_{folder}"
            target_dir = os.path.join(other_dir, target_cls)
            os.makedirs(target_dir, exist_ok=True)
            
            src_dir = os.path.join(p, folder)
            for img in os.listdir(src_dir):
                shutil.copy(os.path.join(src_dir, img), os.path.join(target_dir, f"{split}_{img}"))
                
    print("Multi-organ diseases (Brain, Eye, Bone) successfully structured!")

def main():
    print("=====================================================")
    print(" Kaggle Dataset Downloader & Structurer")
    print("=====================================================")
    print("You will need your Kaggle Username and Kaggle Key.")
    print("To get them: Go to Kaggle -> Settings -> Create New Token")
    print("Open the 'kaggle.json' file to copy the credentials.")
    print("=====================================================\n")
    
    od = install_opendatasets()
    
    # DermNet URL
    dermnet_url = "https://www.kaggle.com/datasets/shubhamgoel27/dermnet"
    # Chest X-Ray URL
    xray_url = "https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia"
    # NEW: Brain Tumor MRI
    brain_url = "https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset"
    # Skipping Ocular for now due to 403, using a smaller Bone dataset
    bone_url = "https://www.kaggle.com/datasets/vigneshvvenkatrathinam/bone-fracture-detection-using-xrays"
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    medical_dir = os.path.join(base_dir, 'Medical_Dataset')
    xray_dir = os.path.join(base_dir, 'XRay_Dataset')
    other_dir = os.path.join(base_dir, 'Other_Diseases')
    
    # 1. Download datasets (if missing)
    if not os.path.exists(os.path.join(base_dir, "bottom-skin-diseases")):
        print("\n[1/5] Downloading DermNet...")
        od.download(dermnet_url, data_dir=base_dir)
        
    if not os.path.exists(os.path.join(base_dir, "chest-xray-pneumonia")):
        print("\n[2/5] Downloading Pneumonia...")
        od.download(xray_url, data_dir=base_dir)
        

    if not os.path.exists(os.path.join(base_dir, "brain-tumor-mri-dataset")):
        print("\n[3/3] Downloading Brain Tumor MRI...")
        od.download(brain_url, data_dir=base_dir)
    
    # 2. Structure datasets
    dermnet_path = os.path.join(base_dir, "bottom-skin-diseases") # Fixed path for dermnet
    xray_path = os.path.join(base_dir, "chest-xray-pneumonia")
    brain_path = os.path.join(base_dir, "brain-tumor-mri-dataset")
    bone_path = os.path.join(base_dir, "bone-fracture-detection-using-xrays")
    
    # Existing structuring calls here...
    # (And I'll add the new ones in the next step)
    
    if os.path.exists(dermnet_path):
        structure_medical_dataset(dermnet_path, medical_dir)
    
    if os.path.exists(xray_path):
        structure_xray_dataset(xray_path, xray_dir)

    # Structure Brain
    structure_other_datasets(brain_path, None, None, other_dir)
        
    print("\nDataset preparation from real Kaggle images is complete!")
    print("Your real images are now inside 'Medical_Dataset' and 'XRay_Dataset'.")
    print("You can safely delete the raw downloaded folders ('dermnet', 'chest-xray-pneumonia') to save space.")

if __name__ == "__main__":
    main()
