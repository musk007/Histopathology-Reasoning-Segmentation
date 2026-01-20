# Histopathology Reasoning-Based Segmentation

The code currently availabel provides a **two-stage pipeline** for generating reasoning-grounded segmentation instructions using GPT with an optional Gemini text check, then generating the corresponding **binary segmentation masks** for histopathology images using Gemini.


---

## Overview

### Envirnoment creation
Please create an environment using the provided requirements.yaml file

```bash
conda env create -f environment.yaml
conda activate histopathology-seg
```

#### Note: Please make sure to fill the corresponding fields in the bash files
### Stage 1 — Cancer-specific terminology extraction (GPT)
- In this stage we utilize API calls to an MLLM to extract cancer-specific terminology from TCGA reports as well as online resources (URLs). 
- 30 random reports were chosen per cancer type and passed along with the URLs to the LLM.
- Reports from the following studies were downloaded from TCGA and included in the analysis
    - [PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD)
    - [COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD)
    - [BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA)
    - [LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD)

- To extract the terminologies run the following [jupyrt notebook](terminology_extraction/terminology_extractor.ipynb).
- The extracted terminologies are available [here](terminology_extraction/extracted_terminlogy).

### Stage 2 — Instruction Generation (GPT)
- Generates **pathologist-style segmentation instructions**
- Uses **pre-computed spatial metadata** (bbox, centroid, quadrant, edge contact) available for the colon dataset GlaS at API_calls/json_files/masks_metadata.json, and similar information for the other datasets for prostate, breast and lung.
- Outputs structured JSON per image and per region
- Optionally verifies instructions using **Gemini**

To run this code run the following command:

```bash
$ bash scripts/instruction_creator.sh
```

### Stage 3 — instruction reorganization for evaluation
- Consumes GPT-generated instructions
- Produces **structuresd json files for each image and its corresponding masks**
- Saves masks using **region IDs followed by a list of each mask and its corresponding prompts** (evaluation-friendly)

To run this code run the following command:

```bash
$ python utils/json_mapper.py
```


### Stage "Gemini Mask Generation"
- Consumes GPT-generated instructions
- Produces **binary (black/white) segmentation masks**
- Saves masks using **region IDs as filenames** (evaluation-friendly)

To run this code run the following command:

```bash
$ bash scripts/Gemini_segmentation.sh
```


### Stage "Gemini Segmentation Evaluation" — Evaluate Generated Masks
- Loades the Gemini-generated masks
- Compares them to the groundtruth masks
- Creates a csv file for output

To run this code run the following command:

```bash
$ bash scripts/evaluator.sh
```
---

## Repository Structure (key files)

├── API_usage_glas_multiple.py # GPT-based instruction generation
├── run_glas.sh # Bash runner for Stage 1
├── run_gemini_seg.py # Gemini-based mask generation
├── run_gemini_seg.sh # Bash runner for Stage 2
├── prompts/
│ ├── system_msg.txt
│ └── user_instructions.txt
├── dataset_demo/
│ └── GlaS/
│ └── masks_metadata.json # Spatial metadata per mask
└── README.md





### Datasets used for creating the final dataset are listed in the table below. The processed dataset can be found at thiis [link](https://drive.google.com/drive/folders/1SFOhFOxrn0dKoulKEC2-R6fOUas-C0Wa?usp=sharing)

Dataset | Description | Download | Paper 
--------|-------------|----------|--------
| GlaS | Colorectal gland segmentation | [download](https://www.kaggle.com/datasets/sani84/glasmiccai2015-gland-segmentation) |[paper](https://arxiv.org/pdf/1603.00275v2)
| Prostate grading | Gleason grading for prostate tissue microarrays | [download](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OCYCMP) | [paper](https://www.nature.com/articles/s41598-018-30535-1)
| TIGER | Breast cancer tissue infiltration lymphocyte segmentation | [download](https://tiger.grand-challenge.org/Data/) |
| WSSS4LUAD | Lung tissue semantic segmentation | [download](https://wsss4luad.grand-challenge.org/) | [paper](https://arxiv.org/abs/2204.06455)
