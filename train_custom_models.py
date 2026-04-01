"""
Optimized Multi-Model Training Pipeline
Medical Skin Disease + Chest X-Ray + Brain Tumor Classifiers
Uses: MobileNetV2 + Transfer Learning + Fine-Tuning + Class Balancing
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight


IMG_SIZE = 224  # Full MobileNetV2-recommended resolution for best accuracy
BATCH_SIZE = 16  # Smaller batch fits on most CPUs without OOM


# ─────────────────────────────────────────────────────────────────
# Phase 1 Model – Frozen base (warm-up)
# ─────────────────────────────────────────────────────────────────

def build_model(num_classes: int, input_size: int = IMG_SIZE) -> Model:
    """
    Elite Medical Architecture:
    - MobileNetV2 Base
    - Dual Pooling (Average + Max) to capture texture + fine details
    - Dense layers with Label Smoothing
    """
    base = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(input_size, input_size, 3)
    )
    base.trainable = False

    x = base.output
    # Dual Pooling: Captures more detail than average pooling alone
    gap = GlobalAveragePooling2D()(x)
    gmp = tf.keras.layers.GlobalMaxPooling2D()(x)
    x = tf.keras.layers.Concatenate()([gap, gmp])
    
    x = BatchNormalization()(x)
    x = Dense(512, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = Dropout(0.4)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.35)(x)
    
    # Label Smoothing helps with ambiguous medical data
    out = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    return model


def enable_fine_tuning(model: Model, unfreeze_from: int = 50) -> Model:
    """
    Elite Phase 2: Unfreeze from layer 50 (deeper than basic mode)
    """
    # Find the MobileNetV2 layer within the model
    # Note: Our model structure is: [Input, Base, Pooling, ...]
    for layer in model.layers:
        if 'mobilenetv2' in layer.name:
            layer.trainable = True
            # Unfreeze only from the specified index onwards
            for i, sub in enumerate(layer.layers):
                sub.trainable = (i >= unfreeze_from)
        else:
            layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
        metrics=['accuracy']
    )
    return model


# ─────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────

def train_and_evaluate(
    dataset_dir: str,
    model_save_path: str,
    target_size: tuple = (IMG_SIZE, IMG_SIZE),
    batch_size: int = BATCH_SIZE,
    phase1_epochs: int = 10,
    phase2_epochs: int = 20,
) -> tuple:

    print(f"\n{'='*60}")
    print(f"  Dataset  : {dataset_dir}")
    print(f"  Save To  : {model_save_path}")
    print(f"  Img Size : {target_size[0]}×{target_size[1]}")
    print(f"{'='*60}\n")

    # ── Data generators ──────────────────────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=0.2
    )
    val_datagen = ImageDataGenerator(
        rescale=1. / 255,
        validation_split=0.2
    )

    train_gen = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    val_gen = val_datagen.flow_from_directory(
        dataset_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    classes = list(train_gen.class_indices.keys())
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}\n")

    # ── Class weights (fixes imbalanced datasets) ─────────────────
    y_train = train_gen.classes
    cw_array = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    class_weights = {i: float(w) for i, w in enumerate(cw_array)}
    print("Class weights:", {classes[i]: round(w, 2) for i, w in class_weights.items()})

    # ── Build model ───────────────────────────────────────────────
    model = build_model(num_classes)

    # ── Callbacks ────────────────────────────────────────────────
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    base_callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=5,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(model_save_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=3, min_lr=1e-7, verbose=1),
    ]

    # ── Phase 1: Warm-up (frozen base) ───────────────────────────
    print(f"\n--- Phase 1: Warm-Up Training ({phase1_epochs} epochs, base frozen) ---")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=phase1_epochs,
        callbacks=base_callbacks,
        class_weight=class_weights,
    )

    # ── Phase 2: Fine-Tuning (unfreeze last layers) ───────────────
    print(f"\n--- Phase 2: Fine-Tuning ({phase2_epochs} epochs, last layers unfrozen) ---")
    model = enable_fine_tuning(model, unfreeze_from=100)

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=phase2_epochs,
        callbacks=base_callbacks,
        class_weight=class_weights,
    )

    # ── Evaluation ────────────────────────────────────────────────
    print("\n--- Final Evaluation ---")
    val_gen.reset()
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=classes, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    final_acc = np.mean(y_pred == y_true)
    print(f"\n✅ Validation Accuracy: {final_acc*100:.1f}%")
    print(f"✅ Model saved: {model_save_path}\n")

    # Save class index mapping alongside the model
    label_path = model_save_path.replace('.keras', '_labels.txt')
    with open(label_path, 'w') as f:
        for cls_name, idx in train_gen.class_indices.items():
            f.write(f"{idx},{cls_name}\n")
    print(f"✅ Labels saved: {label_path}")

    return model, train_gen.class_indices


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    # ── Dataset paths ────────────────────────────────────────────
    DATASETS = {
        'medical': {
            'dir':   os.path.join(BASE_DIR, 'Medical_Dataset'),
            'model': os.path.join(BASE_DIR, 'Health_App', 'medical_mobilenetv2.keras'),
        },
        'xray': {
            'dir':   os.path.join(BASE_DIR, 'XRay_Dataset'),
            'model': os.path.join(BASE_DIR, 'Health_App', 'xray_mobilenetv2.keras'),
        },
        'brain': {
            'dir':   os.path.join(BASE_DIR, 'Other_Diseases'),
            'model': os.path.join(BASE_DIR, 'Health_App', 'other_diseases_mobilenetv2.keras'),
        },
    }

    results = {}
    for name, cfg in DATASETS.items():
        if not os.path.exists(cfg['dir']):
            print(f"\n⚠️  Directory not found, skipping: {cfg['dir']}")
            continue
        print(f"\n{'#'*60}")
        print(f"  TRAINING: {name.upper()} MODEL")
        print(f"{'#'*60}")
        results[name] = train_and_evaluate(
            dataset_dir=cfg['dir'],
            model_save_path=cfg['model'],
            phase1_epochs=10,
            phase2_epochs=20,
        )

    print("\n" + "="*60)
    print("  ALL MODELS TRAINED SUCCESSFULLY")
    print("="*60)
    for name, (model, classes) in results.items():
        print(f"  {name}: {len(classes)} classes -> {list(classes.keys())}")
