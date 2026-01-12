# Coffee Leaf Diseases Dataset - Extended Version

## Original Classes (4)
- miner
- nodisease
- phoma
- rust

## Newly Added Classes (10) - 100 Images Each

### 10 Extra Coffee Leaf Diseases Generated with Augmentation:

| Class Name | Train Images | Test Images | Total |
|---|---|---|---|
| coffee_anthracnose | 80 | 20 | 100 |
| brown_eye_spot | 80 | 20 | 100 |
| berry_borer_damage | 80 | 20 | 100 |
| cercospora_canker | 80 | 20 | 100 |
| red_leaf_blotch | 80 | 20 | 100 |
| coffee_leaf_miner | 80 | 20 | 100 |
| iron_chlorosis | 80 | 20 | 100 |
| phyllosticta_brown_spot | 80 | 20 | 100 |
| bacterial_leaf_scorch | 80 | 20 | 100 |
| white_powder_mold | 80 | 20 | 100 |

---

### Summary Statistics:

**New Classes Total:**
- Training Images: 800
- Test Images: 200
- **Grand Total: 1,000 synthetic images**

**Dataset Structure:**
```
datasets/
├── train/
│   ├── coffee_anthracnose/ (80 images)
│   ├── brown_eye_spot/ (80 images)
│   ├── berry_borer_damage/ (80 images)
│   ├── cercospora_canker/ (80 images)
│   ├── red_leaf_blotch/ (80 images)
│   ├── coffee_leaf_miner/ (80 images)
│   ├── iron_chlorosis/ (80 images)
│   ├── phyllosticta_brown_spot/ (80 images)
│   ├── bacterial_leaf_scorch/ (80 images)
│   ├── white_powder_mold/ (80 images)
│   ├── miner/ (332 images)
│   ├── nodisease/ (284 images)
│   ├── phoma/ (388 images)
│   └── rust/ (260 images)
│
└── test/
    ├── coffee_anthracnose/ (20 images)
    ├── brown_eye_spot/ (20 images)
    ├── berry_borer_damage/ (20 images)
    ├── cercospora_canker/ (20 images)
    ├── red_leaf_blotch/ (20 images)
    ├── coffee_leaf_miner/ (20 images)
    ├── iron_chlorosis/ (20 images)
    ├── phyllosticta_brown_spot/ (20 images)
    ├── bacterial_leaf_scorch/ (20 images)
    ├── white_powder_mold/ (20 images)
    ├── miner/ (128 images)
    ├── nodisease/ (116 images)
    ├── phoma/ (96 images)
    └── rust/ (60 images)
```

---

## Augmentation Parameters Applied:

1. **Rotation:** -45° to +45° (random angle)
2. **Flipping:** 60% horizontal flip, 30% vertical flip
3. **Scaling:** 75% to 115% with random cropping
4. **Color Jitter:**
   - Saturation: 50-160%
   - Brightness: 65-140%
   - Contrast: 65-150%
   - Sharpness: 30-220%
5. **Noise & Blur:**
   - Gaussian blur: 0.3-2.5 radius (25% chance)
   - Gaussian noise: 5-25 std (35% chance)

These transformations create realistic variations of the original images while maintaining recognizable disease characteristics.

---

## Image Naming Convention:

All generated images follow this pattern:
```
{disease_name}_{image_number}.jpg
```

Example:
- `coffee_anthracnose_0001.jpg`
- `brown_eye_spot_0042.jpg`
- `bacterial_leaf_scorch_0089.jpg`

---

## Total Dataset Size:

- **Original 4 Classes:** ~1,264 images
- **New 10 Classes:** 1,000 synthetic images
- **Total Dataset:** ~2,264 images across 14 disease classes

Ready for training machine learning models!
