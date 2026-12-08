# Fine-Grained Ship Detection in High-Resolution Optical Remote Sensing Images

**Team 19 | Deep Learning Project | Amrita Vishwa Vidyapeetham, Bengaluru**

A comparative study of YOLO11s-based architectures for fine-grained ship detection in high-resolution optical satellite imagery using the ShipRSImageNet dataset.

---

## Project Overview

Fine-grained ship detection in optical remote-sensing images is challenging because ships appear at widely varying scales, are often densely clustered in ports, and can have highly similar visual characteristics. These difficulties are compounded by imbalanced class distributions.

This project studies three families of modifications to the lightweight **YOLO11s** detector:

1. **Attention-based models** — attention blocks inserted into the YOLO11s feature pipeline.
2. **Transformer-based models** — transformer modules integrated with YOLO11s.
3. **Hybrid CNN backbones** — replacing the YOLO11s backbone with alternative CNN feature extractors while retaining the YOLO11s neck and detection head.

Experiments are evaluated at two label granularities on ShipRSImageNet:

- **Level 2:** 25 ship classes.
- **Level 3:** 50 fine-grained ship classes.

The project report documents **42 trained model runs** evaluated using a common experimental protocol. The repository contains the available experiment notebooks, comparison workbook, report, report source assets, and presentation.

## Main Result

The best-performing model reported in the project is a **YOLO11s neck and detection head with an ImageNet-pretrained ResNet50 backbone**, combined with repeat-factor sampling and class-weighted loss.

| Test metric | Level 2 (25 classes) | Level 3 (50 classes) |
|---|---:|---:|
| Precision | 0.674 | 0.654 |
| Recall | 0.650 | 0.721 |
| F1-score | 0.662 | 0.686 |
| mAP@0.5 | **0.671** | **0.722** |
| mAP@0.5:0.95 | **0.536** | **0.616** |

The report states that the Level 3 test mAP@0.5 of the ResNet50 hybrid is 25.5 percentage points higher than the plain YOLO11s result of 0.467.

**Interpretation caveat:** Results are from a single run (seed 42). The model families also differ in backbone initialization: the attention and transformer variants are trained from scratch, while selected hybrid backbones use ImageNet pretraining. The report therefore describes the comparison as indicative rather than a fully controlled statistical comparison.

## Dataset

**ShipRSImageNet** is a fine-grained ship detection dataset for high-resolution optical remote-sensing imagery.

Dataset details reported in the project:

| Property | Value |
|---|---:|
| Images | 3,435 |
| Ship instances | 17,573 |
| Level 2 categories | 25 |
| Level 3 categories | 50 |
| Training images | 2,198 |
| Validation images | 550 |
| Test images | 687 |
| Annotation source format | COCO |
| Detector input size | 640 × 640 |
| Bounding-box type | Horizontal bounding boxes |

The dataset itself is **not included** in this repository. You must obtain the dataset and its annotations from the dataset's official distribution/source and configure the paths expected by the notebooks. Please follow the dataset's license and usage conditions.

## Architectures Evaluated

### 1. Attention-Based Models

The available attention experiment notebooks cover:

- Squeeze-and-Excitation (SE)
- Convolutional Block Attention Module (CBAM)
- Efficient Channel Attention (ECA)
- Global Attention Mechanism (GAM)
- Coordinate Attention
- Efficient Multi-Scale Attention (EMA)
- Efficient Local Attention (ELA)
- Simple Attention Module (SimAM)

The report discusses additional attention variants (including NAM, Shuffle Attention and Triplet Attention) in its experimental study. Not all of those variants have a separate notebook in the supplied project archive.

### 2. Transformer-Based Models

The repository includes notebooks for:

- Swin Transformer
- Pyramid Vision Transformer (PVT)
- BiFormer
- MobileViT

### 3. Hybrid CNN Backbones

The repository includes Level 2 and Level 3 notebooks for:

- ResNet50
- EfficientNet-B3
- DenseNet121
- ConvNeXt-Tiny
- ResNet50 with a transformer encoder

The hybrid approach uses the CNN backbone to extract multi-scale feature maps, which are passed to the YOLO11s neck and detection head.

## Proposed Best Architecture: YOLO11s + ResNet50

The best model replaces the original YOLO11s backbone with an ImageNet-pretrained ResNet50 feature extractor while retaining the YOLO11s neck and detection head.

High-level pipeline:

```text
Input satellite image (640 × 640)
              |
              v
       ResNet50 backbone
              |
       Multi-scale features
          P3, P4, P5
              |
              v
       YOLO11s neck
   SPPF + C2PSA + feature fusion
              |
              v
    YOLO11s detection head
              |
              v
   Bounding boxes + ship classes
```

The report describes the backbone feature maps as:

- P3: 512 × 80 × 80
- P4: 1024 × 40 × 40
- P5: 2048 × 20 × 20

For the best reported detector, the report gives approximately **32.9 million parameters** and **82.3 GFLOPs** at 640 × 640 input resolution.

## Experimental Configuration

The common training configuration documented in the report is:

| Parameter | Setting |
|---|---|
| Detector | YOLO11s-based |
| Input size | 640 × 640 |
| Epoch budget | 50 |
| Early-stopping patience | 15 |
| Batch size | 8 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0005 |
| Learning-rate schedule | Cosine decay |
| Mixed precision | Automatic Mixed Precision (AMP) |
| Random seed | 42 |
| Data-loader workers | 2 |
| Hardware | Kaggle NVIDIA Tesla T4 GPU |
| Evaluation | Train, validation and test splits |

The report records Ultralytics versions in the range **8.4.190–8.4.220** and PyTorch **2.11** for the experiments.

### Data balancing and augmentation

The reported pipeline includes:

- COCO-to-YOLO annotation conversion.
- Repeat-factor sampling for under-represented classes.
- Class-weighted loss for the ResNet50 hybrid experiments.
- Mosaic augmentation.
- Random scaling and translation.
- Horizontal flipping.
- HSV colour jitter.
- Letterbox resizing to 640 × 640.

The training image list is reported as increasing from 2,198 images to 3,007 entries at Level 3 and 3,214 entries at Level 2 through repeat-factor sampling. Validation and test images are not duplicated.

## Key Findings

- The ResNet50 hybrid is the best-performing model in the reported experiments at both annotation levels.
- EfficientNet-B3 is a competitive alternative with lower model complexity; its reported Level 3 test mAP@0.5 is 0.685.
- GAM is the strongest attention add-on in the report, with Level 3 test mAP@0.5 of 0.503.
- PVT is the strongest transformer add-on in the report, with Level 3 test mAP@0.5 of 0.467.
- Most attention and transformer add-ons do not consistently outperform the plain YOLO11s baseline.
- Small, visually similar ship categories such as Motorboat, Fishing Vessel and Sailboat remain difficult.
- The report identifies longer training, multiple random seeds, higher-resolution or P2-level detection, and oriented bounding boxes as possible future directions.

See `report/Final_Project_Report.pdf` and `results/model_comparison.xlsx` for the detailed analysis and comparison tables.

## Repository Structure

```text
Fine-Grained-Ship-Detection/
│
├── notebooks/
│   ├── attention/
│   │   ├── YOLO11s + Coordinate Attention.ipynb
│   │   ├── YOLO11s + ECA (Efficient Channel Attention).ipynb
│   │   ├── YOLO11s + ELA (Efficient Local Attention).ipynb
│   │   ├── YOLO11s + EMA (Efficient Multi-scale Attention).ipynb
│   │   ├── YOLO11s + GAM-level2.ipynb
│   │   ├── YOLO11s + SE (Squeeze-and-Excitation).ipynb
│   │   ├── YOLO11s + SimAM -both.ipynb
│   │   └── yolo11s+cbam.ipynb
│   │
│   ├── transformers/
│   │   ├── yolo11s_biformer_level3_and_level2.ipynb
│   │   ├── yolo11s_mobilevit_level3_and_level2.ipynb
│   │   ├── yolo11s_pvt_level3_and_level2.ipynb
│   │   └── yolo11s_swin_level3_and_level2.ipynb
│   │
│   └── hybrid/
│       ├── level2/
│       └── level3/
│
├── results/
│   └── model_comparison.xlsx
│
├── report/
│   ├── Final_Project_Report.pdf
│   └── source/
│       ├── report.tex
│       ├── llncs.cls
│       ├── figures and images
│       └── supporting source assets
│
├── presentation/
│   └── Project_Presentation.pptx
│
├── .gitignore
└── README.md
```

## Running the Notebooks

The notebooks were supplied as research/experiment notebooks and may contain environment-specific paths and dataset setup cells. They are not packaged as a single command-line training application.

### Recommended environment

The experiments were conducted using Kaggle GPU notebooks with an NVIDIA Tesla T4. A GPU environment with sufficient memory is recommended.

The report records PyTorch and Ultralytics as the core deep-learning and detection frameworks. The notebooks also use common Python libraries such as NumPy, pandas, OpenCV, PyYAML and Matplotlib, depending on the experiment.

A starting environment setup (adjust versions to match the notebook) is:

```bash
python -m venv .venv
```

Windows activation:

```powershell
.venv\Scripts\activate
```

Install the core packages:

```bash
pip install torch torchvision
pip install ultralytics
pip install numpy pandas opencv-python pyyaml
pip install matplotlib seaborn openpyxl
pip install jupyter
```

Some notebooks may require additional packages or custom model modules. Check the import and setup cells in the notebook you intend to run.

### Execution steps

1. Obtain ShipRSImageNet and its COCO annotations.
2. Prepare the directory structure expected by the selected notebook.
3. Open the notebook in Kaggle, Jupyter or another compatible notebook environment.
4. Update dataset and output paths in the configuration cells.
5. Run the preprocessing and annotation-conversion cells.
6. Execute the training and evaluation cells.
7. Review the generated metrics and plots.

**Important:** The repository does not include ShipRSImageNet, trained model checkpoints, or a universal dataset configuration file. Reproducing the experiments requires setting up the dataset paths and the environment for the selected notebook.

## Evaluation Metrics

The project reports standard object-detection metrics:

- **Precision:** Fraction of predicted detections that are correct.
- **Recall:** Fraction of ground-truth objects that are detected.
- **F1-score:** Harmonic mean of precision and recall.
- **mAP@0.5:** Mean Average Precision at an IoU threshold of 0.5.
- **mAP@0.5:0.95:** Mean Average Precision averaged over IoU thresholds from 0.5 to 0.95.

Classification accuracy is not reported because object detection does not have a single fixed set of negative examples in the same way as ordinary classification.

## Limitations

As documented in the project report:

- Results are based on one run with random seed 42; run-to-run variation is not quantified.
- The evaluated model families do not all use identical weight initialization.
- Models were not individually hyperparameter-tuned.
- The plain YOLO11s baseline was not run at Level 2 in the same way as the other experiments.
- The ConvNeXt-Tiny result suggests an optimization issue that was not fully diagnosed.
- Comparisons with published studies are not strict because dataset splits, annotations and evaluation setups can differ.

## Future Work

Potential directions identified in the report include:

- Repeat experiments with multiple random seeds and confidence intervals.
- Evaluate attention modules on pretrained hybrid backbones.
- Extend training to 100–200 epochs and tune optimizers for each backbone.
- Improve small-ship detection using higher-resolution inputs, tiling or a P2 detection scale.
- Investigate oriented bounding-box detection.
- Explore hierarchical learning across Level 2 and Level 3 labels.
- Apply pruning, quantization or knowledge distillation for efficient deployment.

## Project Documentation

- **Project report:** `report/Final_Project_Report.pdf`
- **Presentation:** `presentation/Project_Presentation.pptx`
- **Model comparison workbook:** `results/model_comparison.xlsx`
- **Experiment notebooks:** `notebooks/`

## Team

**Team 19**

| Team member | Registration number |
|---|---|
| Santhosh Sanka | BL.SC.U4AIE24248 |
| Surya Pramod | BL.SC.U4AIE24252 |
| Varshith K.C.S | BL.SC.U4AIE24235 |

**Course:** Deep Learning (24AIE304)  
**Programme:** B.Tech – Computer Science and Engineering (Artificial Intelligence)  
**Institution:** Amrita School of Computing, Amrita Vishwa Vidyapeetham, Bengaluru  
**Semester:** V

## Acknowledgements

We acknowledge Amrita Vishwa Vidyapeetham, Bengaluru, and the faculty members of the Amrita School of Computing for their guidance and support during this project. We also acknowledge the ShipRSImageNet dataset authors and the developers of the open-source frameworks used in the experiments.

## References

1. Zhang, Z., et al. “ShipRSImageNet: A Large-Scale Fine-Grained Dataset for Ship Detection in High-Resolution Optical Remote Sensing Images.” *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing*, 2021.
2. Ultralytics. YOLO and Ultralytics documentation: https://docs.ultralytics.com/
3. He, K., et al. “Deep Residual Learning for Image Recognition.” CVPR, 2016.
4. Hu, J., et al. “Squeeze-and-Excitation Networks.” CVPR, 2018.
5. Woo, S., et al. “CBAM: Convolutional Block Attention Module.” ECCV, 2018.
6. Liu, Z., et al. “Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows.” ICCV, 2021.

---

*This repository contains the project artifacts and experiment notebooks supplied for Team 19's Deep Learning project.*
