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
<!-- ### Stage 1 — Cancer-specific terminology extraction (GPT)
- In this stage we utilize API calls to an MLLM to extract cancer-specific terminology from TCGA reports as well as online resources (URLs).
- 30 random reports were chosen per cancer type and passed along with the URLs to the LLM.
- Reports from the following studies were downloaded from TCGA and included in the analysis
    - [PRAD](https://portal.gdc.cancer.gov/projects/TCGA-PRAD)
    - [COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD)
    - [BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA)
    - [LUAD](https://portal.gdc.cancer.gov/projects/TCGA-LUAD)

- To extract the terminologies run the following [jupyrt notebook](terminology_extraction/terminology_extractor.ipynb).
- The extracted terminologies are available [here](terminology_extraction/extracted_terminlogy). -->

### Stage 1 — Mask & Info Extraction (CPU)
- Generates ** independant binary masks ** from existing multi class masks
- **GlaS:** Uses **size, eccentricity, and dimensions** of the connected components in a mask to create at least 1 (largest) and at most 4 masks(largest, longest, roundest and peripheral with area~ mean glands area).
- **Prostate:** Uses **connectivity** to seperate each connected component into its own mask.
- **Breast & Lung:** Uses **label** to seperate each class into its own mask.
run the following commands:
```bash
$ python data_preprocessing/glas_feature_extractor.py # for Glas/colon dataset
$ python data_preprocessing/breast_preprocessing.py # for breast/TIGER dataset
$ python data_preprocessing/prostate_preprocessing.py # for prostate dataset
$ python data_preprocessing/lung_preprocessing.py # for lung/WSSS4LUAD dataset
```
- To extract dataset-specific mask information, run the following command:
```bash
$ python data_preprocessing/glas_mask_info_extractor.py # for Glas/colon dataset
$ python data_preprocessing/metaDataClassWise.py # for breast & lung datasets
```
- Note that mask-specific information for the prostate dataset are extracted and foldered in a json file in the destination folder for each image.
- Another option exists to apply the [Set of Marks](https://arxiv.org/abs/2310.11441) method to the masks by overlaying them with numbers

- To create mask-specific contoured images (as described in the paper), please run the following script:
```bash
$ python data_preprocessing/Image_contouring.py 
```

### Stage 2 — Instruction Generation (GPT)
- Generates **pathologist-style segmentation instructions**
- Uses **pre-computed spatial metadata** (bbox, centroid, quadrant, edge contact) available for the colon dataset GlaS at API_calls/json_files/masks_metadata.json, and similar information for the other datasets for prostate, breast and lung.
- Outputs structured JSON per image and per region
- Optionally verifies instructions using **Gemini**

To run this code, first update the path to the dataset (contoured version) as well as the API keys for both GPT and Gemini at scripts/prompt_generator.sh. Note that the default models and temperature set in the script are the ones used for the data generation. Next, run the bash file:

```bash
$ bash API_calls/script/prompt_generator.sh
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





### Token Count for used text resources
Texts were extracted from online resources, TCGA pdf files and already available extracted TCGA reports.

 Cancer | Text Source | # Tokens | Overall Tokens 
----|--------|---------|-------|
 PRAD  | Online (3)<br> TCGA pdfs (15) <br> TCGA extracted text (10) | 3,998 <br> 20,829 <br> 16,482 | 41,309 
 COAD  | Online (4)<br> TCGA pdfs (15) <br> TCGA extracted text (10) | 5,420 <br> 14,028 <br> 15,431 | 34,879 
 BRCA  | Online (4)<br> TCGA pdfs (15) <br> TCGA extracted text (10) | 7,432 <br> 26,488 <br> 5,344 | 39,264 
 LUAD  | Online (3)<br> TCGA pdfs (11) <br> TCGA extracted text (14) | 10,372 <br> 14,990 <br> 10,135 | 35,497 



 Cancer | Online sources | Cancer | Online sources 
----|--------|----|--------|
 PRAD  | [source 1](https://www.pathologyoutlines.com/topic/prostategrading.html) <br> [source 2](https://www.cancerresearchuk.org/about-cancer/prostate-cancer/stages/grades) <br> [source 3](https://www.pathologyoutlines.com/topic/prostatehistology.html) | BRCA  | [source 1](https://www.pathologyoutlines.com/topic/breastmalignantductalnos.html) <br> [source 2](https://link.springer.com/article/10.1186/bcr287) <br> [source 3](https://www.pathologyoutlines.com/topic/breastmalignantdcis.html) <br> [source 4](https://www.pathologyoutlines.com/topic/breastnormal.html)
 COAD  | [source 1](https://jgo.amegroups.org/article/view/410/html)<br> [source 2](https://www.nature.com/articles/s41598-017-16516-w) <br> [source 3](https://www.pathologyoutlines.com/topic/colontumoradenocarcinoma.html) <br> [source 4](https://www.pathologyoutlines.com/topic/colonhistology.html) |  LUAD  | [source 1](https://www.pathologyoutlines.com/topic/lungtumoradenocarcinoma.html) <br> [source 2](https://www.jto.org/article/S1556-0864(15)31920-1/fulltext#:~:text=REFERENCES-,Abstract:,interventions-targeting-the-tumor-stroma) <br> [source 3](https://www.ncbi.nlm.nih.gov/books/NBK534789/)
 
 * Tokens were calculated using [OpenAI's online tokenizer](https://platform.openai.com/tokenizer)





### Datasets used for creating the final dataset are listed in the table below. The processed dataset can be found at this [link](https://drive.google.com/drive/folders/1SFOhFOxrn0dKoulKEC2-R6fOUas-C0Wa?usp=sharing)

Dataset | Description | Download | Paper 
--------|-------------|----------|--------
| GlaS | Colorectal gland segmentation | [download](https://www.kaggle.com/datasets/sani84/glasmiccai2015-gland-segmentation) |[paper](https://arxiv.org/pdf/1603.00275v2)
| Prostate grading | Gleason grading for prostate tissue microarrays | [download](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OCYCMP) | [paper](https://www.nature.com/articles/s41598-018-30535-1)
| TIGER | Breast cancer tissue infiltration lymphocyte segmentation | [download](https://tiger.grand-challenge.org/Data/) |
| WSSS4LUAD | Lung tissue semantic segmentation | [download](https://wsss4luad.grand-challenge.org/) | [paper](https://arxiv.org/abs/2204.06455)




### Current baselines used for evaluation
Model | Modality | Github | Paper | Requires training
------|-------------|----------|--------|--------
BiomedParse | Multiple Medical Modalities | [project page](https://microsoft.github.io/BiomedParse/) | [paper](https://www.nature.com/articles/s41592-024-02499-w) | No
SAM 3 | Natural Images | [project page](https://ai.meta.com/sam3/) | [paper](https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/) | No
MediSee | Histopathology | [github](https://github.com/maianhpuco/DualProtoSeg) | [paper](https://arxiv.org/abs/2504.11008) | No
DualProtoSeg | Multiple Medical Modalities | [github](https://github.com/Edisonhimself/MediSee) | [paper](https://arxiv.org/pdf/2512.10314) | Yes