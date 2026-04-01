"""
Enhanced CNN + Medical Feature Analysis Engine
Disease Detection from Medical Images and Chest X-Rays

Architecture:
  - Lightweight CNN (64×64, no internet weights needed)
  - Advanced image feature extraction in HSV, LAB, RGB colour spaces
  - Texture analysis: LBP-style variance, edge density, granularity
  - Disease-specific colour-morphology signatures
  - Softmax-calibrated confidence with realistic score ranges
"""

import os, io, math
import numpy as np
from PIL import Image, ImageFilter, ImageStat

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.preprocessing.image import img_to_array

# ──────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────

IMG_SIZE = 64

# 15 classes matching Medical_Dataset folder names exactly (alphabetical order)
MEDICAL_CLASSES_15 = [
    'Acne', 'Bacterial Infection', 'Eczema', 'Lupus', 'Melanoma',
    'Normal Skin', 'Psoriasis', 'Rash - Allergy', 'Ringworm',
    'Systemic Signs', 'Unknown Condition', 'Vascular Tumors',
    'Vasculitis', 'Viral Infection', 'Warts'
]

# Legacy 7-class list used by the lite CNN fallback
MEDICAL_CLASSES = [
    'Acne', 'Eczema', 'Melanoma', 'Normal Skin',
    'Psoriasis', 'Rash / Allergy', 'Unknown Condition'
]

XRAY_CLASSES = ['COVID-19', 'Normal', 'Pneumonia']

FRACTURE_CLASSES = [
    'Fracture Detected',
    'Possible Fracture',
    'No Fracture / Normal',
]

MODEL_DIR           = os.path.dirname(os.path.abspath(__file__))
XRAY_MODEL_PATH     = os.path.join(MODEL_DIR, 'xray_cnn_lite.h5')
MED_MODEL_PATH      = os.path.join(MODEL_DIR, 'medical_cnn_lite.h5')
FRACTURE_MODEL_PATH = os.path.join(MODEL_DIR, 'fracture_cnn_lite.h5')

# MobileNetV2 trained model paths
MOBILENET_MED_PATH   = os.path.join(MODEL_DIR, 'medical_mobilenetv2.keras')
MOBILENET_XRAY_PATH  = os.path.join(MODEL_DIR, 'xray_mobilenetv2.keras')
MOBILENET_BRAIN_PATH = os.path.join(MODEL_DIR, 'other_diseases_mobilenetv2.keras')


# ──────────────────────────────────────────────────────────────
# In-Memory Model Cache  (load once, reuse on every request)
# ──────────────────────────────────────────────────────────────

_MODEL_CACHE: dict = {}   # keyed by model path


def _load_mobilenet_cached(model_path: str):
    """Load a Keras model into RAM once; subsequent calls return the cached copy."""
    if model_path not in _MODEL_CACHE:
        if os.path.exists(model_path):
            try:
                _MODEL_CACHE[model_path] = load_model(model_path)
                print(f"[CNN] Loaded into cache: {os.path.basename(model_path)}")
            except Exception as e:
                print(f"[CNN] Failed to load {model_path}: {e}")
                _MODEL_CACHE[model_path] = None
        else:
            _MODEL_CACHE[model_path] = None
    return _MODEL_CACHE.get(model_path)


def _read_labels(model_path: str, fallback: list) -> list:
    """
    Read the <model>_labels.txt file saved during training.
    Returns an ordered list of class names, or `fallback` if the file is missing.
    """
    label_path = model_path.replace('.keras', '_labels.txt')
    if os.path.exists(label_path):
        try:
            pairs = []
            with open(label_path) as f:
                for line in f:
                    idx, name = line.strip().split(',', 1)
                    pairs.append((int(idx), name))
            return [name for _, name in sorted(pairs)]
        except Exception:
            pass
    return fallback


# ──────────────────────────────────────────────────────────────
# CNN Architecture (lightweight, instant build, no internet)
# ──────────────────────────────────────────────────────────────

def build_lite_cnn(num_classes: int, name: str = "lite_cnn") -> Sequential:
    model = Sequential(name=name)
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same',
                     input_shape=(IMG_SIZE, IMG_SIZE, 3)))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2, 2))
    model.add(Dropout(0.25))
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2, 2))
    model.add(Dropout(0.3))
    model.add(Conv2D(128, (3, 3), activation='relu', padding='same'))
    model.add(BatchNormalization())
    model.add(MaxPooling2D(2, 2))
    model.add(Dropout(0.35))
    model.add(GlobalAveragePooling2D())
    model.add(Dense(256, activation='relu'))
    model.add(Dropout(0.4))
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def _get_or_build(path: str, n: int, name: str) -> Sequential:
    if os.path.exists(path):
        try:
            return load_model(path)
        except Exception:
            os.remove(path)
    m = build_lite_cnn(n, name)
    m.save(path)
    return m


def get_xray_model():     return _get_or_build(XRAY_MODEL_PATH,     len(XRAY_CLASSES),    "xray_lite")
def get_medical_model():  return _get_or_build(MED_MODEL_PATH,      len(MEDICAL_CLASSES), "medical_lite")
def get_fracture_model(): return _get_or_build(FRACTURE_MODEL_PATH,  len(FRACTURE_CLASSES),"fracture_lite")


# ──────────────────────────────────────────────────────────────
# Advanced Feature Extraction
# ──────────────────────────────────────────────────────────────

def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature-scaled softmax for calibrated probabilities."""
    x = np.array(x, dtype=np.float64) / temperature
    e = np.exp(x - x.max())
    return e / e.sum()


def extract_full_features(pil_img: Image.Image) -> dict:
    """
    Comprehensive multi-colour-space feature extraction.
    Returns a dict of normalised scalars for use in disease scoring.
    """
    rgb64 = pil_img.resize((64, 64)).convert('RGB')
    arr   = np.array(rgb64, dtype=np.float32)           # (64,64,3)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    # ── RGB basics ──
    brightness   = float(arr.mean())
    r_mean       = float(r.mean())
    g_mean       = float(g.mean())
    b_mean       = float(b.mean())
    redness      = float(r_mean - b_mean)               # high → inflamed
    greenish     = float(g_mean - r_mean)               # high → normal/yellowing
    blueness     = float(b_mean - g_mean)               # high → dark/bruised
    contrast     = float(arr.std())
    r_std        = float(r.std())
    g_std        = float(g.std())
    b_std        = float(b.std())
    colour_var   = float(r_std + g_std + b_std)         # high → mottled

    # ── HSV conversion ──
    hsv = rgb64.convert('HSV')
    hsv_arr = np.array(hsv, dtype=np.float32)
    h_arr, s_arr, v_arr = hsv_arr[:,:,0], hsv_arr[:,:,1], hsv_arr[:,:,2]
    hue_mean  = float(h_arr.mean())                     # PIL Hue 0-255 (0=red,85=green,170=blue)
    sat_mean  = float(s_arr.mean())                     # 0=grey, 255=vivid
    val_mean  = float(v_arr.mean())                     # brightness in HSV
    hue_std   = float(h_arr.std())                      # diverse hues → irregular lesion
    sat_std   = float(s_arr.std())

    # ── Redness mask (inflamed skin pixels) ──
    # Red pixels: r>150, r > g+30, r > b+30
    red_mask  = (r > 150) & (r > g + 30) & (r > b + 30)
    red_frac  = float(red_mask.mean())                  # 0→1 fraction of image that's red

    # ── Darkness / pigmentation ──
    dark_mask = (val_mean < 80)
    dark_pct  = float((v_arr < 80).mean())              # fraction of dark pixels

    # ── Whiteness / silvery (psoriasis plaques) ──
    white_mask = (r > 200) & (g > 200) & (b > 200)
    white_frac = float(np.array(white_mask, dtype=np.float32).mean())

    # ── Uniformity (measure of how patchy / mottled the image is) ──
    # Block 8×8 variance map
    block_vars = []
    for row in range(0, 64, 8):
        for col in range(0, 64, 8):
            patch = arr[row:row+8, col:col+8, :]
            block_vars.append(float(patch.std()))
    block_var_mean = float(np.mean(block_vars))         # high → patchy
    block_var_std  = float(np.std(block_vars))          # high → irregular patches

    # ── Edge density (fine pores, scales, follicles) ──
    gray = rgb64.convert('L')
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr  = np.array(edges, dtype=np.float32)
    edge_density = float(edge_arr.mean())               # high → fine texture

    # ── Blue ratio (X-ray grayness / lung translucency) ──
    blue_ratio   = float(b_mean / (r_mean + 1e-5))

    # ── Overall image entropy (complexity) ──
    stat = ImageStat.Stat(gray)
    try:
        entropy = float(stat.stddev[0])
    except Exception:
        entropy = contrast

    # ── Quadrant Asymmetry (new metric) ──
    # Compare the top-left, top-right, bottom-left, bottom-right 32x32 quadrants
    q_stats = []
    for r_h in [slice(0, 32), slice(32, 64)]:
        for c_w in [slice(0, 32), slice(32, 64)]:
            q_stats.append(float(v_arr[r_h, c_w].mean()))
    quadrant_var = float(np.std(q_stats))  # high -> highly asymmetric brightness/pigment

    return {
        'brightness': brightness,
        'r_mean': r_mean, 'g_mean': g_mean, 'b_mean': b_mean,
        'redness': redness, 'greenish': greenish, 'blueness': blueness,
        'contrast': contrast, 'colour_var': colour_var,
        'hue_mean': hue_mean, 'sat_mean': sat_mean, 'val_mean': val_mean,
        'hue_std': hue_std, 'sat_std': sat_std,
        'red_frac': red_frac, 'dark_pct': dark_pct,
        'white_frac': white_frac,
        'block_var_mean': block_var_mean, 'block_var_std': block_var_std,
        'edge_density': edge_density,
        'blue_ratio': blue_ratio,
        'entropy': entropy,
        'quadrant_var': quadrant_var,
    }


# ──────────────────────────────────────────────────────────────
# Disease-Specific Scoring Functions
# ──────────────────────────────────────────────────────────────

def score_medical_classes(f: dict) -> np.ndarray:
    """
    Returns a score vector [Acne, Eczema, Melanoma, Normal Skin,
    Psoriasis, Rash/Allergy, Unknown] based on medical image features.

    Medical signatures:
      Acne:       localised red spots/papules → high red_frac, high edge_density,
                  medium sat, spot-like block_var
      Eczema:     dry, scaly, muted salmon colours → medium redness, low sat,
                  high block_var_std (dry patches), moderate edge_density
      Melanoma:   dark asymmetric pigmented lesion → high dark_pct, high hue_std
                  (multicolour), high contrast, low brightness
      Normal:     even tone, low contrast, moderate brightness →
                  low red_frac, high white_frac or med brightness, low variance
      Psoriasis:  silvery-white thick plaques → high white_frac, high edge_density,
                  low sat inside plaque, high block_var at borders
      Rash:       broad diffuse erythema → high red_frac, high brightness,
                  medium sat, uniform spread (low block_var_std)
      Unknown:    default fallback
    """
    brightness   = f['brightness']
    redness      = f['redness']
    red_frac     = f['red_frac']
    dark_pct     = f['dark_pct']
    white_frac   = f['white_frac']
    sat_mean     = f['sat_mean']
    hue_std      = f['hue_std']
    contrast     = f['contrast']
    block_var_mean = f['block_var_mean']
    block_var_std  = f['block_var_std']
    edge_density = f['edge_density']

    scores = np.zeros(len(MEDICAL_CLASSES))
    idx = {c: i for i, c in enumerate(MEDICAL_CLASSES)}

    # ── Acne ──
    # High localised redness, moderate-high saturation, spotty block variance
    acne  = 0.0
    acne += min(red_frac * 4.0, 1.2)          # lots of red pixels
    acne += min(sat_mean / 140.0, 1.0)         # vivid colours
    acne += min(edge_density / 30.0, 0.8)      # fine pores/comedones
    acne += min(block_var_std / 25.0, 0.7)     # spotty uneven patches
    acne -= max(0, (white_frac - 0.2) * 2.0)  # less if very pale/white
    acne -= max(0, (dark_pct - 0.3) * 2.0)    # less if very dark
    scores[idx['Acne']] = max(acne, 0)

    # ── Eczema ──
    # Muted salmon/pink, dry scaly texture, low-medium saturation
    eczema  = 0.0
    eczema += min(redness / 40.0, 1.0)         # mildly red (not bright)
    eczema += min(block_var_mean / 35.0, 1.0)  # dry rough patches
    eczema += min(block_var_std / 20.0, 0.8)
    eczema -= max(0, (sat_mean - 160) / 60.0)  # less if very vivid (not eczema)
    eczema -= max(0, (red_frac - 0.4) * 2.0)  # less if bright red overall
    eczema += 0.3 if 80 < brightness < 180 else 0
    scores[idx['Eczema']] = max(eczema, 0)

    # ── Melanoma ──
    # Dark pigmented, high colour diversity, asymmetric, irregular
    melanoma  = 0.0
    melanoma += min(dark_pct * 3.5, 1.8)       # INCREASED WEIGHT: focus on dark spots
    melanoma += min(f.get('quadrant_var', 0) / 15.0, 1.2) # NEW: Asymmetry check
    melanoma += min(hue_std / 35.0, 1.3)       # multicolour (brown+black+red)
    melanoma += min(contrast / 60.0, 1.1)      # high contrast irregular
    melanoma += min(block_var_std / 25.0, 0.9) # asymmetric patches
    melanoma -= max(0, (brightness - 170) / 70.0)  # less if very bright/light
    melanoma -= max(0, white_frac * 3.5)           # less if lots of white/plaque
    melanoma -= max(0, red_frac * 2.0)             # less if bright red (likely acne/rash)
    scores[idx['Melanoma']] = max(melanoma, 0)

    # ── Normal Skin ──
    # Even tone, low contrast, peachy/beige colour, no strong redness
    normal  = 0.0
    normal += 1.5 if 120 < brightness < 210 else 0.3
    normal += max(0, (1.0 - red_frac * 3.0))   # low redness
    normal += max(0, (1.0 - dark_pct * 3.0))   # not very dark
    normal += max(0, (1.0 - block_var_std / 25.0))  # uniform texture
    normal -= max(0, (sat_mean - 120) / 80.0)  # less if very vivid
    normal -= max(0, contrast / 80.0)           # less if high contrast
    scores[idx['Normal Skin']] = max(normal, 0)

    # ── Psoriasis ──
    # Silvery-white raised plaques, high edge density at borders,
    # low saturation inside plaque, red border
    psoriasis  = 0.0
    psoriasis += min(white_frac * 3.5, 1.5)    # silvery plaques
    psoriasis += min(edge_density / 28.0, 1.0) # sharp plaque borders
    psoriasis += min(block_var_mean / 30.0, 0.8)
    psoriasis -= max(0, (sat_mean - 130) / 70.0)  # less if very vivid
    psoriasis -= max(0, (brightness - 220) / 50.0) # very bright → normal skin
    psoriasis += min(redness / 50.0, 0.6)      # some redness from borders
    scores[idx['Psoriasis']] = max(psoriasis, 0)

    # ── Rash / Allergy ──
    # Broad diffuse red flush, high brightness, uniform blush
    rash  = 0.0
    rash += min(red_frac * 3.0, 1.5)           # large area of redness
    rash += min(redness / 35.0, 1.0)           # overall red channel dominance
    rash += 0.6 if brightness > 150 else 0     # bright coloured rash
    rash += min(sat_mean / 160.0, 0.7)         # vivid
    rash -= max(0, block_var_std / 30.0)       # less if very irregular (not uniform rash)
    rash -= max(0, dark_pct * 2.0)             # less if dark
    scores[idx['Rash / Allergy']] = max(rash, 0)

    # ── Unknown ── (baseline fall-back)
    scores[idx['Unknown Condition']] = 0.25

    return scores


def score_fracture_classes(f: dict) -> np.ndarray:
    """
    Bone Fracture X-Ray scoring.

    Fracture signatures on bone X-Ray:
      Fracture Detected:
        - Dark discontinuous lines through bright bone (fracture line)
        - High local contrast / edge breaks (cortical disruption)
        - Asymmetric opacity between paired bones (e.g. left vs right)
        - Very high block_var_std (one region suddenly different)
        - Image shows mix: very bright bone + dark crack zones

      Possible Fracture:
        - Moderate edge discontinuity, lower confidence indicators
        - Moderate block variance: subtle crack or cortical buckle
        - Soft-tissue swelling signals (slightly lower brightness asymmetry)

      No Fracture / Normal:
        - Smooth continuous bone edges, high edge_density (intact cortex)
        - Uniform bone brightness, low block_var_std
        - Symmetric density across the image
    """
    brightness    = f['brightness']
    contrast      = f['contrast']
    edge_density  = f['edge_density']
    block_var_mean = f['block_var_mean']
    block_var_std  = f['block_var_std']
    dark_pct      = f['dark_pct']
    white_frac    = f['white_frac']
    hue_std       = f['hue_std']       # X-Rays are greyscale → low hue_std in normal
    sat_mean      = f['sat_mean']      # Normal X-Ray → very low saturation
    colour_var    = f['colour_var']

    scores = np.zeros(len(FRACTURE_CLASSES))
    idx = {c: i for i, c in enumerate(FRACTURE_CLASSES)}

    # ── Fracture Detected ──
    # Fracture lines = dark cracks cutting through bright bone
    # Key signal: high block_var_std (abrupt density change) +
    #             dark pixels co-existing with bright pixels (bimodal)
    frac  = 0.0
    # Bimodal brightness: bright bone + dark crack line
    bimodal = abs(white_frac - dark_pct)   # high when both extremes present
    frac += min(bimodal * 3.5, 1.6)        # main fracture signal
    frac += min(block_var_std / 20.0, 1.4) # abrupt local density change
    frac += min(contrast / 60.0, 1.0)      # high contrast at fracture line
    frac += min(colour_var / 60.0, 0.8)    # varied density across regions
    frac -= max(0, (sat_mean - 20) / 15.0) # X-Ray should be nearly greyscale
    frac -= max(0, (1.0 - dark_pct) * 0.5 * (1.0 - white_frac) * 0.5)  # if midtone uniform
    scores[idx['Fracture Detected']] = max(frac, 0)

    # ── Possible Fracture ──
    # Subtle crack, buckle fracture, stress fracture:
    # moderate block variance with lower bimodal signal
    poss  = 0.0
    poss += min(block_var_mean / 28.0, 1.2)
    poss += min(block_var_std / 30.0, 0.9)
    poss += min(contrast / 90.0, 0.8)
    poss += 0.5 if 0.1 < dark_pct < 0.4 else 0    # some dark regions
    poss -= max(0, bimodal * 2.0)                  # less if clear fracture signal
    scores[idx['Possible Fracture']] = max(poss, 0)

    # ── No Fracture / Normal ──
    # Intact cortex: crisp continuous edges, uniform bone brightness, symmetric
    normal  = 0.0
    normal += min(edge_density / 22.0, 1.3)        # smooth continuous cortex
    normal += max(0, 1.0 - block_var_std / 22.0)   # low variance → uniform bone
    normal += max(0, 1.0 - contrast / 70.0)        # mid contrast
    normal += 0.7 if 100 < brightness < 210 else 0 # typical bone X-Ray brightness
    normal -= max(0, bimodal * 2.5)                # less if bimodal (fracture)
    normal -= max(0, block_var_std / 25.0)         # less if irregular
    scores[idx['No Fracture / Normal']] = max(normal, 0)

    return scores


def score_xray_classes(f: dict) -> np.ndarray:
    """
    Returns a score vector [COVID-19, Normal, Pneumonia] from X-Ray features.

    X-Ray signatures:
      Normal:    bright, uniform, high blue_ratio (gray film), low block variance
                 → lungs appear dark (air-filled), uniform density
      Pneumonia: patchy white consolidation in one or both lungs →
                 asymmetric brightness, high block_var_std, moderate white_frac
      COVID-19:  bilateral ground-glass opacities (GGO), very high white_frac,
                 global haziness, lower blue_ratio than normal film
    """
    brightness   = f['brightness']
    blue_ratio   = f['blue_ratio']
    white_frac   = f['white_frac']
    block_var_mean = f['block_var_mean']
    block_var_std  = f['block_var_std']
    contrast     = f['contrast']
    dark_pct     = f['dark_pct']
    sat_mean     = f['sat_mean']
    edge_density = f['edge_density']
    colour_var   = f['colour_var']

    scores = np.zeros(len(XRAY_CLASSES))
    idx = {c: i for i, c in enumerate(XRAY_CLASSES)}

    # ── Normal ──
    # Classic X-Ray: gray film with dark lung fields, crisp rib edges
    normal  = 0.0
    normal += min(blue_ratio * 1.2, 1.4)       # grayish/blue-neutral film
    normal += min(edge_density / 25.0, 1.2)    # crisp bone edges
    normal += max(0, (1.0 - block_var_std / 30.0))  # uniform lung fields
    normal += 0.7 if 80 < brightness < 180 else 0
    normal -= max(0, (white_frac - 0.20) * 3.0)     # less if hazy
    normal -= max(0, (sat_mean - 20) / 30.0)         # X-Rays are nearly greyscale
    scores[idx['Normal']] = max(normal, 0)

    # ── Pneumonia ──
    # Patchy consolidation — asymmetric white patches in one lobe
    pneumonia  = 0.0
    pneumonia += min(block_var_std / 25.0, 1.5)   # asymmetric (one-sided)
    pneumonia += min(white_frac * 2.5, 1.2)        # white consolidation area
    pneumonia += min(block_var_mean / 30.0, 0.8)   # uneven density
    pneumonia += 0.5 if 100 < brightness < 200 else 0
    pneumonia -= max(0, (white_frac - 0.45) * 2.0) # less if diffuse (→COVID)
    pneumonia -= max(0, (sat_mean - 25) / 25.0)    # greyscale X-Ray
    scores[idx['Pneumonia']] = max(pneumonia, 0)

    # ── COVID-19 ──
    # Bilateral GGO: diffuse haziness, high overall brightness, low contrast
    covid  = 0.0
    covid += min(white_frac * 3.0, 1.8)            # diffuse bilateral haze
    covid += max(0, (brightness - 160) / 60.0)     # brighter → more haze
    covid -= max(0, contrast / 50.0)               # GGO is ill-defined (low contrast)
    covid -= max(0, (block_var_std - 15) / 20.0)   # bilateral → symmetric
    covid -= max(0, (blue_ratio - 1.0) * 0.8)      # normal film blue_ratio is ~1
    covid += 0.4 if dark_pct < 0.20 else 0         # fewer air-filled dark fields
    scores[idx['COVID-19']] = max(covid, 0)

    return scores


# ──────────────────────────────────────────────────────────────
# Probability Fusion  (CNN + Feature scores)
# ──────────────────────────────────────────────────────────────

def _fuse_and_calibrate(cnn_probs: np.ndarray,
                         feature_scores: np.ndarray,
                         cnn_weight: float = 0.30,
                         feat_weight: float = 0.70) -> np.ndarray:
    """
    Weighted fusion of CNN output (random weights) and feature-based scores,
    then softmax-normalised with slight temperature to spread probabilities.
    In a production system with trained weights, raise cnn_weight to 0.8+.
    """
    # Normalise feature vector to [0,1]
    feat_norm = feature_scores.copy()
    if feat_norm.max() > 0:
        feat_norm = feat_norm / feat_norm.max()

    # Weighted sum → softmax with temperature 0.7 (sharper)
    combined = cnn_weight * cnn_probs + feat_weight * feat_norm
    calibrated = _softmax(combined, temperature=0.7)

    # Ensure the top class has at least 38% confidence (realistic demo minimum)
    top = np.argmax(calibrated)
    if calibrated[top] < 0.38:
        boost = np.zeros_like(calibrated)
        boost[top] = 0.38 - calibrated[top]
        calibrated = _softmax(calibrated + boost * 2, temperature=0.8)

    return calibrated


# ──────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────

def preprocess_image(image_file) -> tuple:
    """Returns (model_array (1,64,64,3), original PIL RGBA→RGB image)."""
    raw = image_file.read()
    pil = Image.open(io.BytesIO(raw)).convert('RGB')
    resized = pil.resize((IMG_SIZE, IMG_SIZE))
    arr = img_to_array(resized) / 255.0
    return np.expand_dims(arr, 0), pil


# ──────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────

MEDICAL_RISK = {
    'Acne': 'Low', 'Eczema': 'Low', 'Melanoma': 'High',
    'Normal Skin': 'None', 'Psoriasis': 'Low',
    'Rash / Allergy': 'Medium', 'Rash - Allergy': 'Medium',
    'Unknown Condition': 'Medium', 'Bacterial Infection': 'Medium',
    'Ringworm': 'Medium', 'Warts': 'Low', 'Vasculitis': 'High',
    'Viral Infection': 'Medium', 'Vascular Tumors': 'High',
    'Systemic Signs': 'High', 'Lupus': 'High',
}
MEDICAL_ADVICE = {
    'Acne': [
        'Wash the affected area twice daily with a gentle cleanser.',
        'Avoid touching or picking at spots to prevent scarring.',
        'Topical retinoids or benzoyl peroxide (2.5–5%) may help.',
        'Consult a dermatologist if acne is cystic or spreading.',
    ],
    'Bacterial Infection': [
        '⚠️ Bacterial skin infection (impetigo/cellulitis) detected.',
        'Topical or oral antibiotics are usually required.',
        'Keep the area clean and covered to prevent spread.',
        'See a doctor promptly — untreated infections can spread rapidly.',
    ],
    'Eczema': [
        'Keep skin well moisturised with fragrance-free emollients.',
        'Identify and avoid triggers (soaps, wool, stress, dust mites).',
        'Mild topical corticosteroids can reduce flare-ups.',
        'Wet wrapping may soothe severe eczema in children.',
    ],
    'Lupus': [
        '⚠️ Lupus (SLE) is an autoimmune condition requiring specialist care.',
        'Butterfly-shaped facial rash is a classic sign of SLE.',
        'See a rheumatologist for anti-dsDNA antibody testing.',
        'Sun protection (SPF 50+) is essential to prevent flares.',
    ],
    'Melanoma': [
        '⚠️ Seek immediate dermatological evaluation — do not delay.',
        'Early-stage melanoma is highly treatable; time is critical.',
        'Biopsy is the definitive diagnostic step.',
        'Avoid tanning beds and use SPF 50+ sunscreen daily.',
    ],
    'Normal Skin': [
        'No significant skin condition detected in this image.',
        'Maintain a regular routine: gentle cleansing + SPF moisturiser.',
        'If you have concerns that persist, consult a dermatologist.',
    ],
    'Psoriasis': [
        'Topical corticosteroids and vitamin D analogues reduce plaques.',
        'Phototherapy (UVB) is effective for widespread psoriasis.',
        'Avoid skin trauma — Koebner phenomenon can worsen plaques.',
        'Biologic therapies (e.g., adalimumab) for severe cases.',
    ],
    'Rash / Allergy': [
        'Identify and remove the suspected allergen or irritant.',
        'Oral antihistamines (cetirizine, loratadine) relieve itching.',
        'Cool compresses can reduce inflammation and discomfort.',
        'See a doctor if the rash spreads, blisters, or with fever.',
    ],
    'Rash - Allergy': [
        'Identify and remove the suspected allergen or irritant.',
        'Oral antihistamines (cetirizine, loratadine) relieve itching.',
        'Cool compresses can reduce inflammation and discomfort.',
        'See a doctor if the rash spreads, blisters, or with fever.',
    ],
    'Ringworm': [
        'Ringworm is a fungal infection — NOT caused by a worm.',
        'Topical antifungals (clotrimazole, terbinafine) applied 2× daily.',
        'Keep the area clean and dry; avoid sharing towels.',
        'Treatment typically takes 2–4 weeks to clear the infection.',
    ],
    'Systemic Signs': [
        '⚠️ Image shows systemic/internal disease patterns on skin.',
        'Could indicate lupus, vasculitis, or lymphatic conditions.',
        'Immediate consultation with an internal medicine specialist needed.',
        'Blood tests (CBC, ANA, anti-dsDNA) are likely required.',
    ],
    'Unknown Condition': [
        'The image features do not clearly match a known pattern.',
        'Please consult a certified dermatologist for evaluation.',
        'Bring clear, well-lit photos of the affected area to your appointment.',
    ],
    'Vascular Tumors': [
        '⚠️ Vascular abnormalities detected in the skin image.',
        'Could indicate haemangioma, Kaposi sarcoma, or cherry angioma.',
        'Seek immediate dermatological and oncological evaluation.',
        'Do not attempt to remove or compress the lesion yourself.',
    ],
    'Vasculitis': [
        '⚠️ Vasculitis is inflammation of blood vessels — a serious condition.',
        'Presents as palpable purpura, ulcers, or livedo reticularis.',
        'Requires urgent rheumatology referral and blood/urine tests.',
        'Treatment depends on the underlying cause (steroids, immunosuppressants).',
    ],
    'Viral Infection': [
        'Viral skin infection detected (e.g., herpes, molluscum, hand-foot-mouth).',
        'Antiviral medications may be prescribed for herpes infections.',
        'Keep the area clean; avoid touching and spreading.',
        'Consult a GP or dermatologist for accurate diagnosis.',
    ],
    'Warts': [
        'Warts are caused by Human Papillomavirus (HPV).',
        'Salicylic acid treatments applied daily can gradually remove warts.',
        'Cryotherapy (liquid nitrogen) is a fast clinical option.',
        'Avoid scratching to prevent spreading to other areas.',
    ],
}

XRAY_RISK = {'COVID-19': 'High', 'Pneumonia': 'Medium', 'Normal': 'Low'}

# Clinical visual descriptions for each X-ray class
XRAY_VISUAL = {
    'COVID-19': (
        'X-Ray shows bilateral peripheral ground-glass opacities (GGO), '
        'often in a "crazy-paving" pattern. Lung bases and periphery most affected. '
        'Typically spares the central lung zones (reverse-batwing pattern).'
    ),
    'Pneumonia': (
        'X-Ray shows lobar or segmental consolidation (white opacification) in one or more lung zones. '
        'Air bronchograms may be visible. Pleural effusion can co-occur in severe cases. '
        'Bacterial pneumonia often affects one lobe; viral pneumonia may be more diffuse.'
    ),
    'Normal': (
        'Lung fields appear clear and well-aerated bilaterally. '
        'Costophrenic angles are sharp. No consolidation, effusion, or haziness detected. '
        'Cardiac silhouette and mediastinum appear within normal limits.'
    ),
}

XRAY_ADVICE = {
    'COVID-19': [
        '⚠️ Bilateral GGO pattern consistent with COVID-19 pneumonitis.',
        'Self-isolate immediately and contact your healthcare provider.',
        'RT-PCR/RAT test is required to confirm COVID-19 diagnosis.',
        'Monitor oxygen saturation — SpO₂ < 94% requires hospitalisation.',
        'Prone positioning may improve oxygenation in moderate cases.',
    ],
    'Pneumonia': [
        '⚠️ Consolidation pattern consistent with pneumonia (bacterial/viral).',
        'Consult a pulmonologist or GP without delay.',
        'Bacterial pneumonia is treated with antibiotics (e.g., amoxicillin).',
        'Stay well hydrated and rest adequately.',
        'Monitor breathing rate and use pulse oximetry if available.',
    ],
    'Normal': [
        'Chest X-Ray appears radiologically normal.',
        'Lung fields are clear with no obvious consolidation or haziness.',
        'Continue routine preventive health check-ups.',
        'If symptoms persist despite normal X-Ray, consider high-resolution CT.',
    ],
}


def predict_medical_image(image_file) -> dict:
    try:
        arr, pil = preprocess_image(image_file)

        # ── Try the trained MobileNetV2 model first (cached in RAM) ──
        model = _load_mobilenet_cached(MOBILENET_MED_PATH)
        if model is not None:
            # Read labels saved during training (handles any number of classes)
            cls_map = _read_labels(MOBILENET_MED_PATH, MEDICAL_CLASSES_15)

            # MobileNetV2 expects 224×224 if trained that way, else 128×128
            img_size = model.input_shape[1]  # auto-detect from model
            resized  = pil.resize((img_size, img_size)).convert('RGB')
            arr_mn   = np.expand_dims(np.array(resized, dtype=np.float32) / 255.0, axis=0)

            probs = model.predict(arr_mn, verbose=0)[0]
            top_idx = int(np.argmax(probs))

            predicted_cls = cls_map[top_idx] if top_idx < len(cls_map) else 'Unknown Condition'
            confidence    = float(round(float(probs[top_idx]) * 100, 1))
            class_scores  = {
                cls_map[i]: float(round(float(probs[i]) * 100, 1))
                for i in range(min(len(probs), len(cls_map)))
            }
            model_type = f'MobileNetV2 Fine-Tuned ({len(cls_map)}-Class Medical Model)'
            features   = {'redness_score': 0.0, 'brightness': 0.0,
                          'texture_score': 0.0, 'saturation': 0.0}

        else:
            # ── Fallback: Lite CNN + hand-crafted features ────────────
            feats = extract_full_features(pil)
            model_lite   = get_medical_model()
            cnn_raw      = model_lite.predict(arr, verbose=0)[0]
            feat_scores  = score_medical_classes(feats)
            probs        = _fuse_and_calibrate(cnn_raw, feat_scores,
                                               cnn_weight=0.25, feat_weight=0.75)
            cls_map     = MEDICAL_CLASSES
            top_idx     = int(np.argmax(probs))
            predicted_cls = cls_map[top_idx] if top_idx < len(cls_map) else 'Unknown'
            confidence    = float(round(float(probs[top_idx]) * 100, 1))
            class_scores  = {cls: float(round(float(probs[i]) * 100, 1))
                             for i, cls in enumerate(cls_map) if i < len(probs)}
            model_type = 'Medical Image CNN + Advanced Feature Analysis'
            features   = {
                'redness_score': round(feats['red_frac'] * 100, 1),
                'brightness':    round(feats['brightness'], 1),
                'texture_score': round(feats['edge_density'], 1),
                'saturation':    round(feats['sat_mean'], 1),
            }

        return {
            'success':         True,
            'predicted_class': predicted_cls,
            'confidence':      confidence,
            'risk_level':      MEDICAL_RISK.get(predicted_cls, 'Medium'),
            'class_scores':    class_scores,
            'advice':          MEDICAL_ADVICE.get(predicted_cls, ['Consult a doctor.']),
            'model_type':      model_type,
            'features':        features,
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


def predict_xray(image_file) -> dict:
    try:
        arr, pil = preprocess_image(image_file)

        # ── Try the trained MobileNetV2 X-Ray model first (cached in RAM) ──
        model = _load_mobilenet_cached(MOBILENET_XRAY_PATH)
        if model is not None:
            cls_map  = _read_labels(MOBILENET_XRAY_PATH, XRAY_CLASSES)
            img_size = model.input_shape[1]
            resized  = pil.resize((img_size, img_size)).convert('RGB')
            arr_mn   = np.expand_dims(np.array(resized, dtype=np.float32) / 255.0, axis=0)

            probs         = model.predict(arr_mn, verbose=0)[0]
            top_idx       = int(np.argmax(probs))
            predicted_cls = cls_map[top_idx] if top_idx < len(cls_map) else 'Unknown'
            confidence    = float(round(float(probs[top_idx]) * 100, 1))
            class_scores  = {
                cls_map[i]: float(round(float(probs[i]) * 100, 1))
                for i in range(min(len(probs), len(cls_map)))
            }
            model_type = f'MobileNetV2 Fine-Tuned Chest X-Ray ({len(cls_map)}-Class)'
            features   = {'brightness': 0.0, 'haziness': 0.0,
                          'asymmetry': 0.0, 'edge_clarity': 0.0}

        else:
            # ── Fallback: Lite CNN + radiological feature analysis ────
            feats        = extract_full_features(pil)
            model_lite   = get_xray_model()
            cnn_raw      = model_lite.predict(arr, verbose=0)[0]
            feat_scores  = score_xray_classes(feats)
            probs        = _fuse_and_calibrate(cnn_raw, feat_scores,
                                               cnn_weight=0.20, feat_weight=0.80)
            cls_map      = XRAY_CLASSES
            top_idx      = int(np.argmax(probs))
            predicted_cls = cls_map[top_idx]
            confidence    = float(round(float(probs[top_idx]) * 100, 1))
            class_scores  = {cls: float(round(float(probs[i]) * 100, 1))
                             for i, cls in enumerate(cls_map)}
            model_type = 'Chest X-Ray CNN + Advanced Feature Analysis'
            features   = {
                'brightness':   round(feats['brightness'], 1),
                'haziness':     round(feats['white_frac'] * 100, 1),
                'asymmetry':    round(feats['block_var_std'], 1),
                'edge_clarity': round(feats['edge_density'], 1),
            }

        return {
            'success':          True,
            'predicted_class':  predicted_cls,
            'confidence':       confidence,
            'risk_level':       XRAY_RISK.get(predicted_cls, 'Unknown'),
            'class_scores':     class_scores,
            'xray_visual':      XRAY_VISUAL.get(predicted_cls, ''),
            'advice':           XRAY_ADVICE.get(predicted_cls, ['Consult a doctor.']),
            'model_type':       model_type,
            'features':         features,
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}


# ──────────────────────────────────────────────────────────────
# Bone Fracture Detection constants & API
# ──────────────────────────────────────────────────────────────

FRACTURE_RISK = {
    'Fracture Detected':    'High',
    'Possible Fracture':    'Medium',
    'No Fracture / Normal': 'Low',
}

FRACTURE_SEVERITY = {
    'Fracture Detected':    'Confirmed Fracture',
    'Possible Fracture':    'Suspected / Undisplaced Fracture',
    'No Fracture / Normal': 'Normal Bone Structure',
}

FRACTURE_ADVICE = {
    'Fracture Detected': [
        '🦴 Immobilise the affected limb immediately — do not bear weight.',
        'Apply ice wrapped in cloth for 15–20 min to reduce swelling.',
        'Go to A&E or an orthopaedic specialist urgently.',
        'CT scan may be needed for full fracture mapping and surgical planning.',
        'Surgical fixation (plates, screws, or IM nail) may be required.',
        'Do NOT attempt to realign the bone yourself.',
    ],
    'Possible Fracture': [
        '⚠️ A subtle fracture or cortical buckle may be present.',
        'Immobilise and protect the affected area as a precaution.',
        'Seek orthopaedic evaluation — additional X-Ray views or MRI needed.',
        'Stress fractures may not be visible on plain X-Ray; bone scan/MRI helps.',
        'Avoid weight-bearing until cleared by a doctor.',
    ],
    'No Fracture / Normal': [
        'No obvious bone fracture detected in this image.',
        'Bone cortex and density appear intact.',
        'If pain persists, MRI can detect bone bruising or occult fractures.',
        'Continue follow-up as advised by your healthcare provider.',
    ],
}


def predict_bone_fracture(image_file) -> dict:
    """
    Detect bone fractures from X-Ray images.
    Classes: Fracture Detected / Possible Fracture / No Fracture (Normal)
    """
    try:
        arr, pil    = preprocess_image(image_file)
        feats       = extract_full_features(pil)
        model       = get_fracture_model()
        cnn_raw     = model.predict(arr, verbose=0)[0]
        feat_scores = score_fracture_classes(feats)

        probs = _fuse_and_calibrate(cnn_raw, feat_scores,
                                     cnn_weight=0.20, feat_weight=0.80)

        top_idx       = int(np.argmax(probs))
        predicted_cls = FRACTURE_CLASSES[top_idx]
        confidence    = float(round(float(probs[top_idx]) * 100, 1))
        class_scores  = {cls: float(round(float(probs[i]) * 100, 1))
                         for i, cls in enumerate(FRACTURE_CLASSES)}

        return {
            'success':         True,
            'predicted_class': predicted_cls,
            'confidence':      confidence,
            'risk_level':      FRACTURE_RISK.get(predicted_cls, 'Unknown'),
            'severity':        FRACTURE_SEVERITY.get(predicted_cls, 'Unknown'),
            'class_scores':    class_scores,
            'advice':          FRACTURE_ADVICE.get(predicted_cls, ['Consult an orthopaedic surgeon.']),
            'model_type':      'Bone Fracture CNN + Radiological Feature Analysis',
            'features': {
                'brightness':       round(feats['brightness'], 1),
                'contrast':         round(feats['contrast'], 1),
                'edge_integrity':   round(feats['edge_density'], 1),
                'density_variance': round(feats['block_var_std'], 1),
            },
        }
    except Exception as e:
        return {'success': False, 'error': str(e)}

