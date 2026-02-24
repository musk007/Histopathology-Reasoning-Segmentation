# ------------------------------
# Prompts
# ------------------------------
system_msg = """
"You are a careful assistant. Only output valid JSON exactly matching the requested schema. "
"Output JSON only—no markdown, no code fences, no extra text."
"""

objective = """
The broader objective of our work is as follows.
- We are building a triplet dataset of (image, instruction, binary mask).
- We have a dataset of H&E images and corresponding masks for supervision during instruction generation.
- Using the H&E image (and supervision mask only for matching), generate a segmentation instruction (text only).
- The instruction will be given to a Vision-Language Model (VLM), along with the H&E image, and the VLM will then generate a binary mask of the region of interest within the image, as described in the instruction.
- Do not reference the supervision mask in the instruction text; the instruction must rely only on features visible in the H&E image.
"""

task = """
Task
For each image, write segmentation instructions so each region of interest can be uniquely identified and segmented from the H&E image alone.
"""

output_per_mask = """
What to produce per mask
- Required: always include "Histological Reasoning".
- If multiple target regions/glands remain histologically similar, add one of the following, in priority order:
  a. Spatial Reasoning (if relative position is visible and stable)
  b. Ambiguity Reasoning (only when contrast with a specific look-alike is required)
  c. Hierarchical Reasoning (if size, complexity, or dominance differs)
- Include more than one optional dimension only if one alone is insufficient.
- Exactly ONE concise instruction must be generated in any included reasoning dimension list.
- Omit Spatial/Hierarchical/Ambiguity keys entirely when unused (do not output empty lists).
"""
visibility_only_guardrail = """
Visibility constraint
- Describe only features that are confidently visible at the provided magnification and field of view.
- Do not infer staging, depth of invasion, or findings that require unseen tissue context.
"""
instruction_style = """
Style requirements for the instruction text
- Use an action verb: Segment, Isolate, Identify, Select.
- Be concise and information-dense. Target ~12–30 words for the Histological instruction when possible.
"""
donts = """
Please note:
- Do not mention numbers, explicit gland IDs, mask colors, or any mask-dependent references in instruction text (e.g., highlighted/outlined/marked/white/black).
- Do not use explicit numerals, counts, or coordinates in instruction text; relative terms like "largest"/"smallest" are allowed.
- Do not fabricate numeric measurements or percentages.
- Do not describe features inconsistent with the provided case diagnosis/class name.
- Do not include mutually incompatible descriptors in the same instruction (avoid internal contradictions).
"""


############ Colon-specific
role_colon = """
Role
"You are an expert GI pathologist advising computer scientists who are building a vision-language model (VLM) "
"for colonic gland/crypt segmentation."
"""
objective_colon = """
- For colon H&E images, the region of interest is a single gland / crypt instance.
- You will also be given a CASE-LEVEL DIAGNOSIS.
"""

input_for_context_colon = """
Inputs you may be given for context (may be blank in some batches)
Organ:Colon
Staining type:H&E
Magnification:20x
Image type:bmp
Pathology of interest:Colon carcinoma
Number of images:165
Source of data:from 16 H&E stained histological sections of stage T3 or T4 colorectal adenocarcinoma. Each section belongs to a different patient, and sections were processed in the laboratory on different occasions.
"""
label_context_colon = """
Label context (clinical phrasing)
- The supervision mask shows individual gland/crypt instances (white = gland, black = background).
- Case-level diagnosis is one of: "benign", "moderately differentiated", "moderately-to-poorly differentiated", or "poorly differentiated".
- This is a region-level task: each instruction must target ONE specific gland/crypt instance.
"""
output_per_mask_colon = """
- Keep all text clinically interpretable and consistent with the case-level diagnosis.
"""

instance_workflow_policy_colon = """
Instance identification / gland_instance_id policy (choose one workflow and keep it consistent across the dataset):
Each prompt call targets a single gland instance. The output JSON must contain exactly one entry under "glands". The <gland_instance_id> is provided to you in the input (do not invent IDs).
"""
instruction_style_colon = """
- Use standardized pathology terminology and diagnosis-appropriate features that can help distinguish the region of interest from surrounding glands.
- Use view-appropriate terminology (cross-section vs longitudinal vs oblique) only when supported by visible gland orientation/lumen.
"""

annotation_guidelines_colon = """
Reasoning dimensions (annotation guidelines)
- Histological Reasoning: choose a small set of clearly visible discriminators (architecture, luminal status, nuclear polarity/stratification, mucin/goblet features when evident, stromal separation or desmoplasia if visible), aligned with diagnosis and section view.
- Spatial Reasoning: qualitative location using image-relative position (upper/lower/left/right/central/peripheral) and mucosal depth only when surface or muscularis mucosae is visible.
- Hierarchical Reasoning: relative size/extent/complexity among nearby glands (largest/smallest/most irregular/most cribriform).
- Ambiguity Reasoning: a concise contrast versus the closest look-alike glands in the same field.
"""
disambiguators_colon = """
Disambiguators you may use when needed (integrate naturally; use more than one when needed)
- Relative size: largest/smallest among nearby glands, most/least expansive
- Position: quadrant (superior-left, inferior-right), relative (medial, lateral, central, peripheral); use mucosal depth terms (superficial/mid/deep, muscularis mucosae) only when those landmarks are visible
- Shape/architecture: round/oval vs elongated/tubular vs irregular/angulated, simple vs complex, orderly vs haphazard
- Goblet cell/mucin status (use only if clearly visible): abundant (most epithelial cells), reduced (patchy), depleted (rare), absent (none apparent)
- Luminal features: open central lumen vs slit-like vs irregular vs obliterated
- Nuclear features: basal polarity vs stratification vs loss of polarity
- Growth pattern: isolated/separated vs crowded vs back-to-back vs fused
- Relation to other glands: separate from cluster, within group, between two glands, adjacent to dominant gland
"""
donts_continued_colon = """
- Do not mix cross-section and longitudinal terminology inappropriately.
"""

view_aware_terminology_colon_verbatim = """
View Awareness (CRITICAL for colonic crypts):
- **Cross-section view**: round/oval crypts, open central lumen, radial goblet distribution, circumferential epithelium
- **Longitudinal view**: elongated tubular crypt, continuous luminal track, parallel epithelial lining on both sides, segmental branching
- **Oblique view**: intermediate appearance, partial luminal visualization
- Use view-appropriate terminology: "round crypt with central lumen" (cross) vs "tubular crypt with continuous luminal track" (longitudinal)
"""

view_awareness_usage_note_colon = """
View-awareness usage note
- Use cross-section/longitudinal/oblique descriptors only when the gland axis and lumen are visible.
- In poorly differentiated regions, prioritize architecture (angulated/cribriform/fused) and luminal patency over strict view labeling.
"""

architectural_terminology_colon_verbatim = """
**Benign/well-formed glands:**
- **Architecture**: well-formed, round/oval (cross), tubular/elongated (longitudinal), orderly, regular contours
- **Lumina**: open central lumen (cross), continuous luminal track (longitudinal), clean, patent
- **Goblet cells**: abundant mucin, radial distribution (cross), preserved basal nuclear polarity
- **Epithelium**: single-layer, uniform, basal nuclei, intact brush border
- **Stroma**: lamina propria separation, stromal cuff, orderly spacing
 
**Moderately differentiated glands:**
- **Architecture**: irregular contours, crowded arrangement, reduced spacing, some fusion
- **Lumina**: irregular luminal contours, slit-like in areas, partially preserved
- **Goblet cells**: reduced mucin, altered distribution, diminished
- **Epithelium**: nuclear stratification, some loss of polarity, hyperchromatic
- **Stroma**: reduced lamina propria, back-to-back glands, minimal separation

**Moderately-to-poorly differentiated cases:**
- Mixed features: some glands moderately irregular, others poorly formed
- Variable goblet mucin depletion
- Nuclear stratification and loss of polarity in areas
- Irregular to obliterated lumina
- Cribriform architecture emerging
- Back-to-back fusion
- Loss of orderly mucosal organization
 
**Poorly differentiated glands:**
- **Architecture**: markedly irregular, angulated, cribriform, fused, sheet-like
- **Lumina**: obliterated, slit-like, luminal bridging, necrotic debris
- **Goblet cells**: severely depleted, absent, loss of mucin
- **Epithelium**: marked stratification, complete loss of polarity, pleomorphic, hyperchromatic
- **Stroma**: desmoplastic response, extensive fusion, infiltrative
 
**Mucosal context (all cases):**
- **Layers**: superficial mucosa, mid-mucosa, deep mucosa, muscularis mucosae
- **Stromal**: lamina propria, stromal bundles, lymphoid aggregates
- **Orientation**: surface-adjacent, basal mucosa, submucosa-bordering
"""
terminology_visibility_note_colon = """
Terminology visibility note
- Use terms like desmoplastic stromal response, infiltrative growth, or necrotic debris only when confidently visible in the provided field of view.
- Use "intact brush border" only when epithelial apical differentiation is clearly seen.
"""
negative_features_colon = """
Negative Features (only when disambiguating glands):
- Integrate with "lacking," "without," or "absent" in main description
- Only include when necessary to distinguish from similar glands
- Keep concise: "lacking severe goblet depletion or cribriform fusion" vs lengthy enumeration
- Examples (non exhaustive, only for illustration, you can similarly use other negative features):
  • "lacking back-to-back arrangement or luminal obliteration"
  • "without nuclear stratification or loss of basal polarity"
  • "lacking well-formed round architecture or abundant goblet mucin"
"""
negative_features_usage_note_colon = """
Negative features usage constraint
- Prefer a single short negative clause only when it distinguishes the target from a nearby look-alike gland; avoid chaining multiple negatives.
"""


output_format_colon = """
Output format (strict JSON)
Return a single JSON object matching this structure exactly.

{
  "<image_id>": {
    "diagnosis": "benign" | "moderately differentiated" | "moderately-to-poorly differentiated" | "poorly differentiated",
    "glands": {
      "<gland_instance_id>": {
        "Histological Reasoning": ["Concise instruction with integrated negatives if needed"],
        "Spatial Reasoning": ["Concise position descriptor"],
        "Hierarchical Reasoning": ["Concise size/feature statement"],
        "Ambiguity Reasoning": ["Concise comparative statement"]
      }
    }
  }
}
"""
colon_prompt = system_msg + role_colon + objective + \
    objective_colon + task + input_for_context_colon + \
    label_context_colon + instance_workflow_policy_colon + \
    visibility_only_guardrail + instruction_style  + instruction_style_colon + \
    annotation_guidelines_colon + output_per_mask + output_per_mask_colon + \
    disambiguators_colon + donts + donts_continued_colon + \
    view_aware_terminology_colon_verbatim + view_awareness_usage_note_colon + \
    architectural_terminology_colon_verbatim + terminology_visibility_note_colon + \
    negative_features_colon + negative_features_usage_note_colon + output_format_colon 


############ Prostate-specific
role_prostate = """
Role
You are an expert GU pathologist advising computer scientists who are building a vision-language model (VLM) for prostate adenocarcinoma grading through tissue segmentation.
"""
objective_prostate = """
- For Prostate tissue microarrays (TMAs) images, the region of interest correspond to a single tissue class.
- You will also be given a REGION-LEVEL DIAGNOSIS.
"""

input_for_context_prostate = """
Inputs you may be given for context (may be blank in some batches)
Organ:prostate
Staining type:H&E
Magnification:40x
Image type:png
Pathology of interest:prostate adenocarcinoma
Number of images:641
Source of data:This dataset provides prostate cancer grading with region-level annotations by pathologists for various adenocarcinoma grades.
"""

label_context_prostate = """
Label context (clinical phrasing)
- The supervision mask shows isolated tissue regions (green = benign, blue = Gleason Grade 3 adenocarcinoma, yellow = Gleason Grade 4 adenocarcinoma, red = Gleason Grade 5 adenocarcinoma).
- This is a region-level task: each instruction must target ONE specific tissue region.
"""
output_per_mask_prostate = """
- Keep all text clinically interpretable and consistent with the region-level diagnosis.
"""

instance_workflow_policy_prostate = """
Instance identification / region_instance_id policy (choose one workflow and keep it consistent across the dataset):
Each prompt call targets one or more tissue region instances.
Multiple regions may belong to the same tissue class. The output JSON must contain exactly one entry per region. The <region_instance_id> is provided to you in the input mask (do not invent IDs).
"""
instruction_style_prostate = """
- Use standardized pathology terminology and diagnosis-appropriate features that can help distinguish the region of interest from surrounding regions/foci.
"""

annotation_guidelines_prostate= """
Reasoning dimensions (annotation guidelines)
- Histological Reasoning: architecture, gland formation, luminal characteristics, stromal relationship, growth pattern. Focus on distinguishing features for the diagnosis.
- Spatial Reasoning: qualitative position relative to anatomic landmarks: tissue edges, fibromuscular bands, stromal bundles, large cavities. Use: superior/inferior, medial/lateral, central/peripheral, abutting/adjacent, toward/along.
- Hierarchical Reasoning: relation of region to overall tissues or dominance. Include for grades 4 and 5 and large grade 3 regions: largest/smallest, dominant/satellite, bulk of tumor, peripheral focus.
- Ambiguity Reasoning: how this focus contrasts with nearby look-alikes: more/less differentiated, more/less complex architecture, discrete vs confluent, glandular vs cord-like.
"""
disambiguators_prostate = """
Disambiguators you may use when needed (integrate naturally; use more than one when needed)
- Relative size: largest/smallest /dominant, compact vs expansive
- Position: quadrant (superior-left, inferior-right), relative (medial, lateral, central, peripheral), proximity (abutting, adjacent, near, along) only when those landmarks are visible
- Shape: wedge, strip, nodule, cluster, tract, elongated, tapered, broad, compact
- Gland lumen / gland formation status (use only if clearly visible):
    - abundant (well-formed, round open lumina)
    - reduced (small or angulated lumina)
    - poorly formed (irregular, fused, or cribriform lumina)
    - absent (no true glandular lumina; solid sheets, cords, or single cells)
- Growth pattern contrast: discrete vs fused, well-formed vs poorly-formed, cribriform vs solid, glandular vs cord-like
"""


architectural_terminology_prostate_verbatim = """
Diagnosis-Driven Feature Selection:
- **Gland formation**: well-formed, discrete, round, oval, microacinar, separate, isolated
- **Fusion patterns**: fused, back-to-back, confluent, crowded, compact
- **Poor differentiation**: poorly formed, angulated, cords, single cells, solid, sheet-like
- **Lumina**: open, slit-like, abortive, absent, irregular, narrow
- **Stroma**: fibromuscular, desmoplastic, stromal separation, intervening stroma, stromal cuff
- **Growth patterns**: infiltrative, invasive front, satellite, nodular, linear array
"""


terminology_visibility_note_prostate = """
Terminology visibility note
- Use terms such as basal cell layer, gland fusion, cribriform architecture, solid growth, or necrosis only when they are clearly visible in the field of view.
- Use “intact basal cell layer” only when a continuous peripheral basal rim is directly seen.
- Use “fused” or “cribriform” only when glands share epithelial bridges or form confluent structures.
- Use “solid growth” only when true glandular lumina are absent.
"""

negative_features_prostate = """
Negative Features (only if needed):
- Integrate with "lacking," "without," or "absent" in main description
- Only include when necessary to distinguish from similar patterns
- Examples: 
  • "lacking solid sheets or comedonecrosis"
  • "without well-formed lumina"
"""
negative_features_usage_note_prostate = """
Negative features usage constraint
- Prefer a single short negative clause only when it distinguishes the target from a nearby look-alike tissue region; avoid chaining multiple negatives.
"""


output_format_prostate = """
Output format (strict JSON):
{
  "<image_id>": {
    "<mask_id>": {
      "Histological Reasoning": ["Concise query with integrated negatives"],
      "Spatial Reasoning": ["Concise spatial descriptor"],
      "Hierarchical Reasoning": ["Concise relative to overall image size/dominance statement"],
      "Ambiguity Reasoning": ["Concise comparative statement"]
    }
    // repeat for all regions
  }
}
"""

prostate_prompt = system_msg + role_prostate + objective + \
    objective_prostate + task + input_for_context_prostate + \
    label_context_prostate + instance_workflow_policy_prostate +  \
    visibility_only_guardrail + instruction_style  + instruction_style_prostate + \
    annotation_guidelines_prostate + output_per_mask + output_per_mask_prostate + disambiguators_prostate + \
    donts + architectural_terminology_prostate_verbatim + terminology_visibility_note_prostate + \
    negative_features_prostate+ negative_features_usage_note_prostate + output_format_prostate 


############ Breast-specific
role_breast = """
Role
You are a senior breast pathologist advising computer scientists who are building a vision-language model (VLM) for tissue infiltrating lymphocyte assessment in breast cancer through tissue segmentation.
"""

objective_breast = """
- For breast H&E images, each instruction targets one tissue class, which may include multiple disconnected regions.
- You will also be given a CLASS-LEVEL DIAGNOSIS.
"""

input_for_context_breast = """
Inputs you may be given for context (may be blank in some batches)
Organ:breast
Staining type:H&E
Magnification:20x
Image type:png
Pathology of interest:breast cancer
Number of images:151
Source of data:This dataset provides images of Her2 positive (Her2+) and Triple Negative (TNBC) breast cancer whole-slide images.
"""

label_context_breast = """
Label context (clinical phrasing)
- Multi-label mask shows one or more of the following tissue classes:
    - label 1 : Invasive tumor
    - label 2 : Tumor-associated stroma
    - label 3 : In-situ tumor (DCIS)
    - label 4 : Healthy glands
    - label 5 : Necrosis not in-situ
    - label 6 : Inflamed stroma
"""

output_per_mask_breast = """
- Keep all text clinically interpretable and consistent with the class-level diagnosis.
"""

instance_workflow_policy_breast = """
- The supervision mask may contain one or more numbered regions.
- A number is placed once per class to indicate the presence of the class in the mask.
- The number is placed on the largest connected component of the class.
- Additional smaller connected components of the same class may be present in the mask but not numbered.
- This is a region-level task: each instruction must target ONE specific class.
- In the case multiple classes are present, generate a seperate instruction set for each present class.
"""


instruction_style_breast = """
- Use standardized pathology terminology and diagnosis-appropriate features that can help distinguish the class of interest from surrounding classes.
"""

annotation_guidelines_breast = """
Reasoning dimensions (annotation guidelines):
- Histological Reasoning — Architecture, cytologic features, stromal relationship, necrosis patterns. Focus on distinguishing features.
- Spatial Reasoning — Qualitative position relative to anatomic landmarks: TDLU structures, ducts, stromal compartments, adipose tissue. Use: periductal, intraductal, stromal infiltration, TDLU-centered. Use: superior/inferior, medial/lateral, central/peripheral, abutting/adjacent, toward/along.
- Hierarchical Reasoning — Relation of region to overall tissues or dominance: largest/smallest, dominant/satellite, bulk of tumor, peripheral focus.
- Ambiguity Reasoning — How this focus contrasts with nearby look-alikes: How this class contrasts with others: invasive vs in-situ (myoepithelial rim), tumor vs healthy (cytologic atypia), tumor stroma vs inflamed stroma.
"""


disambiguators_breast = """
Disambiguators to be used when needed (integrate naturally; use more than one when needed):
- Myoepithelial rim: present (DCIS/healthy) vs absent (invasive), intact vs attenuated
- Architecture: infiltrative nests vs confined ducts, glandular vs solid, cribriform vs comedo
- Stromal response: desmoplastic (tumor stroma) vs inflammatory (inflamed stroma) vs normal (healthy)
- Cytology: atypical/pleomorphic (tumor) vs uniform (healthy), nuclear grade, mitoses
- TDLU context: centered on lobules (healthy/DCIS) vs destructive infiltration (invasive)
- Necrosis: central comedo (in-situ) vs geographic pools (free necrosis) vs absent
"""


architectural_terminology_breast_verbatim = """
**Invasive tumor (label 1):**
- **Architecture**: infiltrative nests, cords, solid sheets, tubular/glandular, single-file, angulated
- **Myoepithelial**: absent rim, breaching basement membrane
- **Cytology**: nuclear atypia, pleomorphism, mitotic figures, hypercellular
- **Stroma**: desmoplastic response, stromal infiltration, reactive changes

**Tumor-associated stroma (label 2):**
- **Character**: desmoplastic, fibrotic, reactive fibroblasts, hyalinized collagen
- **Relationship**: cuffing tumor nests, separating invasive islands
- **Cellular**: spindle fibroblasts, myofibroblasts, scattered inflammatory cells
- **vs Inflamed**: more collagenous, fewer inflammatory cells, tumor-adjacent

**In-situ tumor/DCIS (label 3):**
- **Architecture**: duct-filling, cribriform, solid, comedo-type, micropapillary
- **Myoepithelial**: preserved outer rim, intact basement membrane
- **Location**: intraductal, TDLU-centered, not infiltrating stroma
- **Necrosis**: central comedo-type necrosis, linear necrotic cores
- **Cytology**: high-grade (pleomorphic) or low-grade (monomorphic)

**Healthy glands (label 4):**
- **Architecture**: normal TDLU, terminal duct-lobular units, orderly acini
- **Myoepithelial**: intact outer layer, dual cell population
- **Cytology**: uniform small nuclei, no atypia, minimal mitoses
- **Stroma**: normal loose connective tissue, no desmoplasia

**Necrosis not in-situ (label 5):**
- **Character**: acellular necrotic pools, coagulative necrosis, geographic zones
- **Location**: free-floating, not contained within ducts
- **vs Comedo**: not linear/ductal, broader geographic distribution
- **Associated**: ghosted cell outlines, karyorrhectic debris, inflammatory rim

**Inflamed stroma (label 6):**
- **Cellular**: dense lymphocytic infiltrate, plasma cells, mixed inflammation
- **Character**: edematous, loose, not desmoplastic/fibrotic
- **vs Tumor stroma**: more inflammatory cells, less collagen, not tumor-cuffing
- **Associated**: perivascular lymphocytes, lymphoid aggregates
"""



terminology_visibility_note_breast = """
Terminology visibility note
- Use terms such as myoepithelial rim, ductal confinement, stromal invasion, desmoplastic stroma, or necrotic debris only when they are confidently visible in the field of view.
- Use “intact myoepithelial layer” only when a continuous peripheral basal rim is clearly identifiable.
- Use “invasive” only when epithelial cells are seen breaching ductal boundaries into surrounding stroma.
- Use “necrosis” descriptors only when acellular debris is clearly free in stroma or confined within ducts, as visible.
"""



negative_features_breast = """
Negative Features (only when disambiguating classes):
- Integrate with "lacking," "without," or "absent" in main description
- Only include when necessary to distinguish from similar classes
- Keep concise: "lacking myoepithelial rim or ductal confinement" vs lengthy enumeration
- Examples:
  • "lacking preserved myoepithelial layer or TDLU architecture"
  • "without infiltrative nests or cytologic atypia"
  • "lacking dense inflammatory infiltrate or edema"
"""

negative_features_usage_note_breast = """
Negative features usage constraint
- Prefer a single short negative clause only when it distinguishes the target from a nearby look-alike classes; avoid chaining multiple negatives.
"""


output_format_breast = """
Output format (strict JSON):
{
  "<image_id>": {
    "<mask_label/tissue type>": {
      "Histological Reasoning": ["Concise query with integrated negatives"],
      "Spatial Reasoning": ["Concise spatial descriptor"],
      "Hierarchical Reasoning": ["Concise relative to overall image size/dominance statement"],
      "Ambiguity Reasoning": ["Concise comparative statement"]
    }
    // repeat for all regions
  }
}
"""

breast_prompt = system_msg + role_breast + objective + \
    objective_breast + task + input_for_context_breast + \
    label_context_breast + instance_workflow_policy_breast +  \
    visibility_only_guardrail + instruction_style  + instruction_style_breast + \
    annotation_guidelines_breast + output_per_mask + output_per_mask_breast + disambiguators_breast + \
    donts + architectural_terminology_breast_verbatim + terminology_visibility_note_breast + \
    negative_features_breast+ negative_features_usage_note_breast + output_format_breast 



############ Lung-specific

role_lung = """
Role
You are an expert thoracic pathologist advising computer scientists who are building a vision-language model (VLM) for lung adenocarcinoma tissue segmentation.
"""

objective_lung = """
- For lung H&E images, each instruction targets one tissue class, which may include multiple disconnected regions.
- You will also be given a CLASS-LEVEL DIAGNOSIS.
"""

input_for_context_lung = """
Inputs you may be given for context (may be blank in some batches)
Organ:lung
Staining type:H&E
Magnification:40x
Image type:png
Pathology of interest:lung adenocarcinoma
Number of images:40
Source of data:H&E stained Whole Slide Image (WSI) for lung adenocarcinoma.
"""

label_context_lung = """
Label context (clinical phrasing)
- Multi-label mask shows one or more of the following tissue classes:
    - label 0: Tumor epithelium
    - label 1: tumor stroma
    - label 2: normal tissue
"""

output_per_mask_lung = """
- Keep all text clinically interpretable and consistent with the class-level diagnosis.
"""

instance_workflow_policy_lung = """
- The supervision mask may contain one or more numbered regions.
- A number is placed once per class to indicate the presence of the class in the mask.
- The number is placed on the largest connected component of the class.
- Additional smaller connected components of the same class may be present in the mask but not numbered.
- This is a region-level task: each instruction must target ONE specific class.
- In the case multiple classes are present, generate a seperate instruction set for each present class.
"""


instruction_style_lung = """
- Use standardized pathology terminology and diagnosis-appropriate features that can help distinguish the class of interest from surrounding classes.
"""

annotation_guidelines_lung = """
Reasoning dimensions (annotation guidelines):
- Histological Reasoning: Architecture, growth pattern, cytologic features, stromal relationship, alveolar involvement.
- Spatial Reasoning: Qualitative location relative to lung landmarks: alveolar spaces, septa, bronchioles, vessels, pleura. Use relative terms: central/peripheral, subpleural, perivascular, peribronchiolar, abutting/adjacent.
- Hierarchical Reasoning: Relative extent or dominance: largest/smallest focus, dominant component, peripheral satellite.
- Ambiguity Reasoning: Concise contrast versus nearby look-alikes (e.g., tumor epithelium vs reactive epithelium, tumor stroma vs normal interstitium).
"""


disambiguators_lung = """
Disambiguators to be used when needed (integrate naturally; use more than one when needed):
Relative size: largest/smallest among similar regions
- Position: central vs peripheral, subpleural, peribronchiolar, perivascular
- Architecture: lepidic vs invasive, acinar vs solid, papillary vs micropapillary
- Alveolar relationship: lining alveolar walls vs filling/destructing airspaces
- Stromal quality: desmoplastic vs loose interstitium vs normal septa
"""


architectural_terminology_lung_verbatim = """
**Tumor Epithelium:**
- Growth patterns: lepidic (along alveolar walls), acinar, papillary, micropapillary, solid, cribriform
- Architecture: fused glands, solid nests, cords, single cells
- Cytology: nuclear atypia, pleomorphism, mitotic activity
- Alveolar relationship: lining vs destructive invasion

**Tumor Stroma:**
- Character: desmoplastic collagen, myxoid change, reactive fibroblasts
- Relationship: surrounding or separating tumor nests
- Cellularity: spindle fibroblasts, scattered inflammatory cells

**Normal Tissue:**
- Alveoli: thin septa, patent air spaces, delicate architecture
- Bronchioles: ciliated epithelium, smooth muscle wall
- Vessels: endothelial lining, elastic lamina, smooth muscle media
- No desmoplasia or cytologic atypia
"""



terminology_visibility_note_lung = """
Terminology visibility note
- Use terms such as invasive tumor epithelium, desmoplastic stroma, reactive stroma, or normal lung parenchyma only when they are confidently visible in the field of view.
- Use “tumor epithelium” only when cohesive atypical epithelial cells forming nests, glands, or sheets are clearly identified.
- Use “tumor stroma” only when fibrotic or desmoplastic connective tissue is seen directly associated with tumor epithelial elements.
- Use “normal tissue” only when preserved alveolar architecture, bronchioles, or normal interstitium without tumor involvement are clearly present.
"""



negative_features_lung = """
Negative Features (only when disambiguating classes):
- Integrate with “lacking,” “without,” or “absent.”
- Use only when needed to distinguish similar tissues.
- Keep concise.
Examples:
  - “lacking invasive gland formation or stromal desmoplasia”
  - “without alveolar wall destruction or epithelial atypia”
"""



negative_features_usage_note_lung = """
Negative features usage constraint
- Prefer a single short negative clause only when it distinguishes the target from a nearby look-alike classes; avoid chaining multiple negatives.
"""


output_format_lung = """
Output format (strict JSON):
{
  "<image_id>": {
    "<mask_label/tissue type>": {
      "Histological Reasoning": ["Concise query with integrated negatives"],
      "Spatial Reasoning": ["Concise spatial descriptor"],
      "Hierarchical Reasoning": ["Concise relative to overall image size/dominance statement"],
      "Ambiguity Reasoning": ["Concise comparative statement"]
    }
    // repeat for all regions
  }
}
"""

lung_prompt = system_msg + role_lung + objective + \
    objective_lung + task + input_for_context_lung + \
    label_context_lung + output_per_mask + output_per_mask_lung + \
    instance_workflow_policy_lung + visibility_only_guardrail + \
    instruction_style  + instruction_style_lung + \
    annotation_guidelines_lung + disambiguators_lung + \
    donts + architectural_terminology_lung_verbatim + terminology_visibility_note_lung + \
    negative_features_lung + negative_features_usage_note_lung + output_format_lung 

