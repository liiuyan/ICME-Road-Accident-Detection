# Data and experiment files

**English** | [简体中文](README.zh-CN.md) · [Reproduction instructions](../README.md#download-the-repository)

Clone the repository and run `git lfs pull` from its root. All eight detectors use this copy of the data. Model-specific annotations, split order and prepared module inputs remain in their respective subdirectories here.

| Location | Contents |
|---|---|
| `difficult_v2/` | Development images and annotations for training (2,973), validation (636) and internal testing (636) |
| `final_test/` | The paper’s independent final test set, 1,567 images including 600 accident images |
| [DATA_MANIFEST.json](DATA_MANIFEST.json) and [label_identity.csv](label_identity.csv) | Split and image identities, image and annotation hashes |
| `../<model>/checkpoints/` | Detector initialization, selected accident detectors, trained heads and their thresholds |
| `../<model>/evaluation/reference/` | Archived predictions, paper results and model-specific reference inputs |
| `../<model>/environment/` | Environment versions, installation requirements and the file inventory. YOLO11s and YOLO12s include release wheels |

For example, from the repository root, run `cd YOLO11s` followed by `python3 -B verify.py` to check that model’s files and archived results. From the same directory, follow the [YOLO11s installation and training instructions](../YOLO11s/README.md). The complete collection is subject to the code, data and weight terms described in the [repository license section](../README.md#license).

Prepared inputs provide identity checks for images, proposals and features. Both training routes use full-image features extracted from the current detector. Validation selects checkpoints and thresholds. Internal test remains separate. Only `final_test` contributes to the reported test metrics.

## Data sources and attribution

Training, validation and internal testing draw on CADP (Shah et al., 2018), BDD100K (Yu et al., 2020), DAWN (Kenk and Hassaballah, 2020) and separately licensed accident images. The final test set uses one frame per selected video from ACCIDENT (Picek et al., 2026) and the Nexar Dashcam Collision Prediction Dataset (Moura et al., 2025). The authors screened and annotated the images using a single accident class. Retain attribution to the sources and follow their respective terms. The repository MIT license covers only the authors’ original code and documentation.
