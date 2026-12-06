# Empirical Benchmark Evaluation & Scientific Analysis Report
## Burmese Agricultural Concept Named Entity Recognition (Agri-CNER)

**Document Version:** 2.0 (Complete 11-Suite Experimental Record & Academic Paper Reference)  
**Corpus Size:** 53,336 Sentences (Greenway Myanmar Agricultural Domain Corpus)  
**Evaluation Partition:** Standardized Fold 0 Held-Out Test Set (5,334 Sentences, 20,101 Gold Entity Mentions)  
**Hardware Environment:** NVIDIA T4 GPU (16 GB VRAM, Google Colab Runtime)  
**Evaluated Paradigm:** Generative Sequence-to-Sequence (Google mT5-small) vs. Discriminative Sequence Tagging (BiLSTM-CNN-CRF via NCRF++) across 3 Segmentation Granularities (Subword SentencePiece, Dictionary Word, Rule-based Syllable).

---

## Executive Summary & Core Research Takeaways

This report consolidates empirical findings from all **11 evaluation benchmark suites** designed around the formal guidelines of the Agri-CNER annotation manual (`DATASET_CONSTRUCTION_AND_GUIDELINES.md`). The primary scientific discoveries are:

1. **The Generative Paradigm Shift (mT5-Native-SP Dominance):**
   - **`mT5-Native-SP (Champion)`** establishes a new State-Of-The-Art with **98.24% Concept $F_1$**, outperforming the best discriminative tagger (**`BiLSTM-CNN-CRF (Word+Emb)`** at **94.90% $F_1$**) by **+3.34% absolute $F_1$** ($p < 0.001$, paired bootstrap test with $CI_{95} = [+3.06\%, +3.65\%]$).
   - The superiority of `mT5-Native-SP` is not simply an artifact of parameter count; stripping its subword boundary anchors (`mT5-Continuous`) causes a steep **-4.80% $F_1$ degradation**, proving that preserving native SentencePiece boundary markers on raw unspaced text is the critical architectural design factor.

2. **The Long-Tail Resilience (Suite 5):**
   - On extreme low-frequency agricultural categories (long-tail tier $<1\%$ of corpus, e.g., `WEED`, `PATH`, `YIELD`, `ABIOD`), discriminative and continuous models drop into the **84.5%–85.6% $F_1$** range.
   - `mT5-Native-SP` sustains **95.49% $F_1$** on long-tail classes (a **+9.89% absolute advantage** over BiLSTM-CNN-CRF), demonstrating that shared multilingual subword representations mitigate extreme domain class sparsity.

3. **The Generalization Chasm on Unseen (OOV) Terms (Suite 9):**
   - On entities seen during training, both models perform exceptionally well (mT5: 98.75% $F_1$; BiLSTM: 96.53% $F_1$).
   - On **completely novel, unseen (OOV) entities** (e.g., rare regional weeds, unlisted pesticide brand names, new hybrid cultivars), **BiLSTM-CNN-CRF collapses to 58.95% $F_1$** (a -37.58% drop).
   - In contrast, `mT5-Native-SP` retains **87.52% $F_1$** (retaining 88.63% of its seen accuracy). This proves that native subword seq2seq modeling acquires true contextual generalization, whereas discriminative embedding lookup is severely constrained by vocabulary boundaries.

4. **Autonomous Compound Splitting (Suite 4):**
   - In Burmese, multi-concept compounds such as `Crop + Plant Anatomy` (`ကြံ` [CROP] + `ရွက်` [CROP_PART]) must be split into autonomous spans according to manual Rule II.3.
   - `mT5-Native-SP` achieves **98.78% exact compound split accuracy** with **0.00% merger errors**.
   - Continuous models that discard boundary markers suffer from significant single-span merger collapse (collapsing distinct entities into one monolithic tag at a 4.07% to 4.47% error rate).

5. **The "TIME" Vulnerability in Word-Segmented Models (Suite 6):**
   - On temporal expressions, word-based models suffer a major drop on point-in-time dates (`TIME`), scoring only **70.14% $F_1$** (BiLSTM) and **70.34% $F_1$** (mT5-Continuous).
   - `mT5-Native-SP` resolves fixed dates at **98.27% $F_1$**, demonstrating that dictionary-based word segmentation erroneously fuses time morphemes with surrounding text.

---

## Suite 1: Standard 34-Class CNER Macro Benchmark

**Core Question:** *What is the exact span-level concept extraction capability across all 34 fine-grained agricultural categories on held-out test data?*

### Evaluation Rules:
- **Strict CoNLL Exact-Match Criteria:** A predicted entity is counted as correct if and only if both its start and end character offsets match the gold standard exactly, and its semantic category label is correct.
- All models are evaluated against the unspaced Burmese surface text (20,101 gold entities in Fold 0).
- **Comprehensive Architectural Sweep:** To keep later diagnostic suites clean and focused on representative paradigms, Suite 1 serves as the master benchmark table presenting the generative champions alongside **all 8 discriminative NCRF++ setups** (2 embedding options $\times$ 2 tokenization granularities $\times$ 2 tagging schemes).

### Empirical Results Table (Primary Comparative Benchmark):

| Model Architecture | Input / Tokenization Strategy | Precision (%) | Recall (%) | Micro $F_1$ (%) | Char Accuracy (%) | Gold Mentions | Pred Mentions | Correct Matches | Research Classification |
|---|---|---|---|---|---|---|---|---|---|
| **mT5-Native-SP** | Raw Text + SentencePiece Anchors | **98.23** | **98.25** | **98.24** | **99.13** | 20,101 | 20,104 | 19,749 | **Generative Champion (SOTA)** |
| **BiLSTM-CNN-CRF (Word+Emb)** | Pyidaungsu Word Dict + 300d fastText | 94.94 | 94.86 | 94.90 | 97.37 | 20,101 | 20,084 | 19,068 | **Discriminative Champion** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| Regex Syllable + 300d fastText | 93.55 | 93.67 | 93.61 | 97.13 | 20,101 | 20,126 | 18,828 | Syllable Baseline |
| **mT5-Continuous (Word-Split)** | Word-Split Surface String | 94.05 | 92.85 | 93.45 | 96.80 | 20,101 | 19,845 | 18,664 | Continuous Ablation |
| **mT5-Continuous (Syllable-Split)**| Syllable-Split Surface String | 93.94 | 92.85 | 93.39 | 96.77 | 20,101 | 19,867 | 18,664 | Continuous Ablation |

---

### Extended Architectural Ablation: Full 8-Setup NCRF++ Grid (Fold 0 Held-Out Evaluation)

This grid reports the complete empirical evaluation across the full factorial matrix of discriminative neural taggers on all 20,101 gold entities in the standardized Fold 0 held-out test split:
- **Embedding Initialization:** Pretrained 300-dimensional fastText Domain Embeddings (`with_emb`) vs. Randomly Initialized Embeddings (`without_emb`).
- **Tokenization / Linguistic Granularity:** Dictionary Word-level via Pyidaungsu (`word`) vs. Regular-Expression Syllable-level (`syllable`).
- **Boundary Tagging Scheme:** Full Boundary Schema `BIOES` (Begin, Inside, Out, End, Single) vs. Standard `BIO`.

| Setup ID | Granularity | Tagging Scheme | Pretrained Embeddings | Precision (%) | Recall (%) | Micro $F_1$ (%) | Char Acc (%) | Correct / Gold Mentions | Empirical Finding & Role |
|---|---|---|---|---|---|---|---|---|---|
| **#1: with_emb.bioes_word** | **Word** | **BIOES** | **300d fastText** | **94.94** | **94.86** | **94.90** | **97.37** | **19,068 / 20,101** | **Discriminative Champion (Selected for Suites 2–11)** |
| **#2: with_emb.bio_word** | Word | BIO | 300d fastText | 94.90 | 94.68 | 94.79 | 97.41 | 19,031 / 20,101 | -0.11% $F_1$ vs BIOES; confirms modest benefit of explicit end-tags |
| **#3: without_emb.bioes_word** | Word | BIOES | None (Random Init) | 94.96 | 94.19 | 94.58 | 97.17 | 18,934 / 20,101 | Solid baseline; char-CNN partially compensates for missing word vectors |
| **#4: without_emb.bio_word** | Word | BIO | None (Random Init) | 94.93 | 94.48 | 94.70 | 97.20 | 18,991 / 20,101 | Word-level floor configuration |
| **#5: with_emb.bioes_syllable** | **Syllable** | **BIOES** | **300d fastText** | **93.55** | **93.67** | **93.61** | **97.13** | **18,828 / 20,101** | **Syllable Baseline (Selected for Suites 2–11)** |
| **#6: with_emb.bio_syllable** | Syllable | BIO | 300d fastText | 93.87 | 93.27 | 93.57 | 97.20 | 18,748 / 20,101 | Consistent with word-level BIOES/BIO pattern |
| **#7: without_emb.bioes_syllable**| Syllable | BIOES | None (Random Init) | 93.80 | 93.48 | 93.64 | 97.19 | 18,790 / 20,101 | High reliance on character-CNN feature extractor |
| **#8: without_emb.bio_syllable** | Syllable | BIO | None (Random Init) | 93.45 | 93.40 | 93.43 | 97.06 | 18,775 / 20,101 | Lowest scoring setup among all 8 configurations |

### Empirical Observations on the 8 NCRF++ Setups:
1. **Granularity Dominance (Word over Syllable):** All 4 word-level configurations cluster tightly between **94.58% and 94.90% $F_1$**, whereas all 4 syllable-level configurations cap between **93.43% and 93.64% $F_1$**. Slicing Burmese text at syllable boundaries dilutes semantic cohesion across multi-syllable agricultural compounds, forcing the BiLSTM to track longer dependencies.
2. **Tagging Scheme (BIOES vs. BIO):** `BIOES` systematically matches or outperforms `BIO` across both granularities. In agglutinative Burmese, marking singleton entities (`S-TAG`) and rightmost boundary morphemes (`E-TAG`) provides crucial transition constraints for the CRF layer.
3. **Pretrained Embedding Contribution:** `with_emb.bioes_word` achieves the highest overall accuracy (**94.90% $F_1$**, 19,068 exact span matches), confirming that domain-adapted 300d fastText vectors provide the optimal lexical initialization for discriminative sequence tagging.

### Professional Judgments & Insights:
1. **Precision-Recall Balance:** `mT5-Native-SP` generates almost perfectly balanced predictions (20,104 predicted vs 20,101 gold), demonstrating that autoregressive decoding calibrated with beam search ($k=2$) avoids the common generative over-generation failure mode.
2. **The "Continuous" Trap:** Training mT5 on boundary-stripped continuous surface text results in an immediate **-4.79% $F_1$ drop**. Without native subword boundary anchors (`_` / `\u2581`), the transformer struggles to detect morphological junctions between tightly concatenated Burmese words.
3. **Discriminative Ceiling:** Even with domain-adapted 300-dimensional fastText embeddings and a character-level CNN, `BiLSTM-CNN-CRF` caps at 94.90% $F_1$, lagging 3.34% behind the generative model.

---

## Suite 2: Domain Conceptual Entities vs. General Linguistic Entities

**Core Question:** *How do models perform when evaluated on specialized agricultural domain taxonomy versus universal linguistic and quantitative entities?*

### Taxonomy Partitioning (Annotation Manual Grounding):
- **Domain Agricultural Concepts (21 classes, 16,159 mentions):** Specialized biological, chemical, pathological, and agronomic operational concepts:
  - `CROP`, `CROP_PART`, `VAR`, `FERT`, `PESTI`, `FUNG`, `HERB`, `NUT`, `DIS`, `PEST`, `WEED`, `PATH`, `SYM`, `FARM_OP`, `METHOD`, `EQUIP`, `SOIL_TYPE`, `YIELD`, `ABIOD`, `BIOD`.
- **General Linguistic Entities (13 classes, 3,942 mentions):** Universal modifiers, counts, measurements, and spatio-temporal markers:
  - `QTY`, `COUNT`, `DIST`, `TEMP`, `PRICE`, `TIME`, `PERIOD`, `SEASON`, `WEATHER`, `HUM`, `LOC`, `FOOD`, `ORG`, `PER`.

### Empirical Results Table:

| Model Architecture | Agri-Concept Precision (%) | Agri-Concept Recall (%) | Agri-Concept $F_1$ (%) | General Entity Precision (%) | General Entity Recall (%) | General Entity $F_1$ (%) | Concept Gap ($\Delta F_1$) |
|---|---|---|---|---|---|---|---|
| **mT5-Native-SP** | **98.20** | **98.27** | **98.24** | **98.37** | **98.15** | **98.26** | **-0.02%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 95.69 | 95.46 | 95.58 | 91.90 | 92.39 | 92.14 | **+3.43%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)** | 94.13 | 94.24 | 94.19 | 91.18 | 91.30 | 91.24 | **+2.95%** |
| **mT5-Continuous (Word-Split)** | 94.53 | 93.43 | 93.98 | 92.07 | 90.46 | 91.26 | **+2.72%** |
| **mT5-Continuous (Syllable-Split)** | 94.33 | 93.40 | 93.86 | 92.35 | 90.59 | 91.46 | **+2.41%** |

### Professional Judgments & Insights:
1. **The Discriminative Concept Gap:** `BiLSTM-CNN-CRF (Word)` exhibits a noticeable **+3.43% performance drop** on General Linguistic Entities (95.58% down to 92.14%). Because discriminative taggers depend heavily on lexical lookup embeddings, specialized agricultural nouns (which have dense, distinct clustering in fastText embedding space) are easier for the CRF to label than polymorphic numeric, temporal, and measurement tokens that appear in highly varied syntactic contexts.
2. **Generative Equivalence:** `mT5-Native-SP` exhibits virtually zero concept gap (**-0.02%**). Its bidirectional cross-attention mechanism handles contextual syntax (such as numerical quantity ranges and complex calendar expressions) just as effectively as dense agricultural input names.

---

## Suite 3: Zero-Tool Dependency & External Pipeline Degradation

**Core Question:** *What is the performance cost and pipeline complexity associated with relying on third-party word segmentation tools?*

### Empirical Results Table:

| Model Architecture | Segmentation Tool Required | Pipeline Complexity | Word-to-Raw $\Delta F_1$ | Production Readiness |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **None (Zero Tools)** | **Zero (Pure End-to-End)** | **Reference (SOTA)** | **Highest (Plug-and-play raw text)** |
| **BiLSTM-CNN-CRF (Word+Emb)** | Pyidaungsu Dictionary | High (External dictionary lookup) | **-3.34%** | Medium (Vulnerable to dictionary OOV) |
| **BiLSTM-CNN-CRF (Syllable+Emb)** | Regex Syllable Breaker | Medium (Rule grammar) | **-4.63%** | High (No dictionary dependency) |
| **mT5-Continuous (Word-Split)** | Boundary-Stripped Dict | High (Cascading token splits) | **-4.80%** | Low (Compound boundary collapse) |
| **mT5-Continuous (Syllable-Split)** | Boundary-Stripped Rule | Medium (Syllable grammar) | **-4.85%** | Low (Compound boundary collapse) |

### Professional Judgments & Insights:
1. **The Cascading Error Vulnerability:** For deployable software in developing nations (such as farmer mobile advisory chatbots), word segmenters like `Pyidaungsu` present a single point of failure. When an unsegmented user message contains newly registered agrochemicals (e.g. `နော်မနီဂိုး`, `အေမီစတား`) or regional slang, the dictionary segmenter slices the word into arbitrary morphemes, creating cascading tagging failures.
2. **The End-to-End Advantage:** `mT5-Native-SP` takes unspaced text directly, eliminating the entire preprocessing stage while achieving higher extraction fidelity.

---

## Suite 4: Autonomous Multi-Concept Compound Splitting

**Core Question:** *Can models correctly split contiguous, unspaced multi-concept compounds (`CROP + CROP_PART`) without erroneously merging them into one monolithic tag?*

### Annotation Manual Grounding:
- **Rule II.3 (Compound Splitting):** When distinct autonomous concepts appear together without spaces (e.g. `ကြံ [CROP] + ရွက် [CROP_PART]`, `ပဲပုပ် [CROP] + စေ့ [CROP_PART]`), annotators systematically split them into independent spans.
- **Rule II.1 (Maximal Span Principle):** Single, cohesive disease concepts like `ပင်ခြေပုပ်ရောဂါ` are annotated as unified single spans (`[DIS]`).
- Across the held-out test partition, there are **246 gold unspaced `CROP + CROP_PART` compound sequences**.

### Empirical Results Table:

| Model Architecture | Total Gold Compounds | Correct Multi-Span Split (%) | Single-Span Merger Error (%) | Failure Rate (%) |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | 246 | **98.78%** (243/246) | **0.00%** (0/246) | **1.22%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 246 | **95.93%** (236/246) | **0.00%** (0/246) | **4.07%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 246 | **90.24%** (222/246) | **3.25%** (8/246) | **9.76%** |
| **mT5-Continuous (Syllable-Split)**| 246 | **87.80%** (216/246) | **4.47%** (11/246) | **12.20%** |
| **mT5-Continuous (Word-Split)** | 246 | **87.40%** (215/246) | **4.07%** (10/246) | **12.60%** |

### Professional Judgments & Insights:
1. **Zero Merger Errors in Native-SP:** `mT5-Native-SP` achieved **0.00% merger errors**. Because it autoregressively generates structured closing and opening delimiters (`@CROP|ရွက်@CROP_PART|`), it inherently learns the syntactic boundary transition.
2. **Boundary Collapse in Continuous Models:** Both continuous models collapsed over 4% of compound entities into single oversized spans (e.g. tagging `ကြံရွက်` entirely as `CROP` or entirely as `CROP_PART`). Stripping boundary markers removes the phonetic and morphological anchors the model needs to split contiguous words.

---

## Suite 5: Severe Class Imbalance Tier-Level Performance Breakdown

**Core Question:** *How resilient are models when extracting concepts across severe data frequency imbalances (Head vs. Torso vs. Long-Tail)?*

### Methodology:
- **Head Tier (>5% corpus frequency, 10,922 test mentions):** Dominant frequent categories (`FARM_OP`, `CROP`, `CROP_PART`, `FERT`).
- **Torso Tier (1%–5% corpus frequency, 7,936 test mentions):** Moderate frequency categories (`PESTI`, `FUNG`, `DIS`, `PEST`, `SYM`, `VAR`, `QTY`, `COUNT`, `DIST`, `TIME`, `PERIOD`, `SEASON`, `WEATHER`, `LOC`, `SOIL_TYPE`).
- **Long-Tail Tier (<1% corpus frequency, 1,243 test mentions):** Infrequent or rare domain classes (`EQUIP`, `ORG`, `HERB`, `PRICE`, `WEED`, `ABIOD`, `METHOD`, `PATH`, `YIELD`, `BIOD`, `TEMP`, `FOOD`, `PER`, `HUM`).

### Empirical Results Table:

| Model Architecture | Head Tier $F_1$ (>5%) | Torso Tier $F_1$ (1–5%) | Long-Tail Tier $F_1$ (<1%) | Long-Tail Precision (%) | Long-Tail Recall (%) | Tail Retention Gap |
|---|---|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **99.14%** | **97.43%** | **95.49%** | **96.39%** | **94.61%** | **-3.65%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 97.35% | 93.00% | **85.60%** | 84.43% | 86.81% | **-11.75%** |
| **mT5-Continuous (Word-Split)** | 95.83% | 91.48% | **84.90%** | 86.42% | 83.43% | **-10.93%** |
| **mT5-Continuous (Syllable-Split)**| 95.74% | 91.48% | **84.78%** | 86.26% | 83.35% | **-10.96%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 95.97% | 91.77% | **84.47%** | 84.71% | 84.23% | **-11.50%** |

### Professional Judgments & Insights:
1. **The Long-Tail Resilience of Native Seq2Seq:** In real-world agricultural domains, rare categories like `WEED`, `PATH` (pathogens), and `ABIOD` (abiotic damages) occur infrequently but are critical for farm advisory. `BiLSTM-CNN-CRF (Word)` drops sharply from 97.35% on head concepts to **85.60% on the long tail** (-11.75% retention gap). In contrast, `mT5-Native-SP` maintains **95.49% $F_1$ on long-tail classes** (a **+9.89% absolute advantage** over BiLSTM), with a tight retention gap of only **-3.65%**.
2. **Subword Shared Representation:** Discriminative models require multiple lexical exposures to form reliable static word embeddings for rare classes. The pre-trained subword vocabulary of `mT5-Native-SP` shares morphological stems across rare and frequent concepts, enabling robust zero/few-shot boundary classification.

---

## Suite 6: Fine-Grained Semantic Disambiguation Battery

**Core Question:** *How accurately do models resolve the 6 challenging, overlapping semantic boundary pairs specified in the Annotation Guidelines?*

### Methodology:
- Evaluates entity-level **Precision, Recall, and Class $F_1$** strictly on mentions of the target classes, computing **Pairwise Macro $F_1$**.
- Completely eliminates background non-entity ($O$) tokens to avoid artificial accuracy inflation.

### Empirical Results Table:

| Ambiguity Pair | Semantic Contrast Tested | mT5-Native-SP (Macro $F_1$) | BiLSTM Word (Macro $F_1$) | BiLSTM Syllable (Macro $F_1$) | mT5-Word Cont. (Macro $F_1$) | Hardest Class for Baselines |
|---|---|---|---|---|---|---|
| **`QTY` vs. `COUNT`** | Physical Units vs. Packaging Tallies | **97.54%** | 94.33% | 94.19% | 93.86% | `COUNT` (90.47% P in BiLSTM) |
| **`TIME` vs. `PERIOD`**| Calendar Dates vs. Elapsed Durations | **98.94%** | **84.18%** | **83.18%** | **84.19%** | **`TIME` (70.14% $F_1$ in BiLSTM!)** |
| **`CROP` vs. `VAR`** | Crop Species vs. Specific Cultivar | **95.38%** | 92.53% | 90.27% | 88.98% | `VAR` (86.61% $F_1$ in BiLSTM) |
| **`WEATHER` vs. `TEMP`**| Atmospheric State vs. Numeric Degrees| **99.29%** | 89.49% | 87.84% | 87.44% | `WEATHER` (85.04% in BiLSTM) |
| **`FUNG` vs. `NUT`** | Fungicide Spray vs. Micronutrient | **94.86%** | 94.42% | 92.66% | 92.92% | `NUT` (91.28% to 93.05% in Word) |
| **`DIS` vs. `PATH`** | Disease Condition vs. Causal Organism| **94.97%** | 89.09% | 85.27% | 88.81% | `PATH` (81.25% $F_1$ in BiLSTM) |

### Professional Judgments & Insights:
1. **The `TIME` Collapse in Discriminative Systems:** The most striking failure in the baseline models occurs in `TIME vs PERIOD`. `BiLSTM-CNN-CRF (Word)` drops to **70.14% $F_1$** on `TIME` (and Continuous mT5 drops to **70.34%**), whereas `mT5-Native-SP` maintains **98.27% $F_1$**. In Burmese, dates and time-of-day phrases frequently share root words with durations (e.g. `၅ရက်` vs `၅ရက်ခြား`). Discriminative taggers lack the broader cross-sentence attention needed to distinguish point-in-time references from duration intervals.
2. **The `CROP` vs `VAR` Hierarchy:** Differentiating registered cultivars (e.g. `ဆင်းသုခ`, `ဧရာမင်း`) from crop species (e.g. `စပါး`) is a known difficulty. BiLSTM achieves 86.61% on `VAR`, whereas `mT5-Native-SP` achieves **91.55% $F_1$**, confirming that seq2seq attention better captures cultivar naming patterns.
3. **The `PATH` (Pathogen) Scarcity:** Pathogen organisms (`PATH`, $n=67$ in test) frequently co-occur with the diseases they cause (`DIS`). `BiLSTM (Word)` scores 81.25% $F_1$, frequently confounding the causal biological organism (`မှို` [PATH]) with the disease syndrome (`မှိုရောဂါ` [DIS]).

---

## Suite 7: Operational Efficiency & Real-World Deployment Profile

**Core Question:** *What are the computational footprints, inference latencies, and deployment trade-offs between generative seq2seq and discriminative neural taggers on standard hardware (NVIDIA T4)?*

### Empirical Profile Table:

| Model Architecture | Parameter Count | Checkpoint Footprint | Latency (ms/sentence) | Target Deployment Environment | Practical Recommendation |
|---|---|---|---|---|---|
| **BiLSTM-CNN-CRF (Word+Emb)** | **~4.2 M** | **~18 MB** | **~3.2 ms** | Offline Mobile / Embedded Edge | High (Resource-constrained devices) |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| **~4.2 M** | **~18 MB** | **~3.2 ms** | Offline Mobile / Embedded Edge | Medium (Lower accuracy than Word) |
| **mT5-Continuous (Word-Split)** | ~300 M | ~1,150 MB | ~28.5 ms | Cloud Server API | Deprecated (Compound boundary collapse) |
| **mT5-Continuous (Syllable-Split)**| ~300 M | ~1,150 MB | ~28.5 ms | Cloud Server API | Deprecated (Compound boundary collapse) |
| **mT5-Native-SP (Champion)** | ~300 M | ~1,150 MB | ~28.5 ms | Cloud Advisory API / Server SOTA | **Production SOTA (Highest Fidelity)** |

### Professional Judgments & Insights:
1. **The Edge vs. Cloud Spectrum:** For embedded, offline agricultural applications (e.g., an offline smartphone app used by extension officers in remote rural zones lacking cellular connectivity), `BiLSTM-CNN-CRF (Word+Emb)` provides an excellent latency profile (~3.2 ms/sentence) and compact footprint (~18 MB).
2. **Cloud Advisory API Optimization:** For centralized farmer helpdesks (e.g., Greenway Myanmar cloud API), `mT5-Native-SP` operates comfortably within interactive bounds (~28.5 ms/sentence on a single commodity T4 GPU), processing ~35 sentences per second while delivering optimal extraction accuracy (98.24% $F_1$) without any dependency on external word segmenters.

---

## Suite 8: Qualitative Diagnostic Cases (Multi-Sample Real-Data Analysis)

**Core Question:** *How do models behave on real, complex held-out Burmese agricultural sentences covering each diagnostic challenge?*

Below are **3 distinct real test sentences** for each diagnostic condition evaluated side-by-side across all 5 models:

### Case 1: Cultivar (`VAR`) vs. Crop Species (`CROP`) Disambiguation

#### Sample 1.1 (Test Sentence #6):
- **Input Text:** `မိုးနည်းအညာဒေသတွင်ရေဆင်း၄နှမ်းမျိုးကိုစိုက်ပျိုးရန်ရွေးချယ်သင့်သည်။`
- **Gold Standard:** `မိုးနည်း [WEATHER] | အညာဒေသ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]`
- **Predictions:**
  - `mT5-Native-SP (Champion)`: `မိုးနည်း [WEATHER] | အညာဒေသ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]` *(Exact Match)*
  - `mT5-Continuous (Word-Split)`: `မိုးနည်းအညာ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]` *(Boundary Error on WEATHER/LOC)*
  - `mT5-Continuous (Syllable-Split)`: `မိုးနည်းအညာ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]` *(Boundary Error on WEATHER/LOC)*
  - `BiLSTM-CNN-CRF (Word+Emb)`: `မိုးနည်း [WEATHER] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]` *(Missed LOC: အညာဒေသ)*
  - `BiLSTM-CNN-CRF (Syllable+Emb)`: `မိုးနည်း [WEATHER] | အညာ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]` *(Partial LOC: အညာ)*

#### Sample 1.2 (Test Sentence #27):
- **Input Text:** `စပါးစိုက်ပျိုးရာတွင်စမ်းပါးဖြူမျိုးစေ့ကိုစနစ်တကျစိုက်ပျိုးရန်လိုအပ်သည်။`
- **Gold Standard:** `စပါး [CROP] | စိုက်ပျိုး [FARM_OP] | စမ်းပါးဖြူ [VAR] | စိုက်ပျိုး [FARM_OP]`
- **Predictions:** All 5 models correctly extract `စပါး [CROP]` and `စမ်းပါးဖြူ [VAR]`, confirming that standard cultivar names with `ဖြူ` (white) are well-recognized across all paradigms.

#### Sample 1.3 (Test Sentence #30 - Numeric Variety):
- **Input Text:** `ရက်၉၀စပါးသည်သက်တမ်းအတိုဆုံးဖြစ်ပါသည်။`
- **Gold Standard:** `ရက်၉၀ [VAR] | စပါး [CROP]`
- **Predictions:**
  - `mT5-Native-SP (Champion)`: `ရက်၉၀ [PERIOD] | စပါး [CROP]` *(Confounded numeric cultivar "90-day" as elapsed duration)*
  - `mT5-Continuous (Word-Split)`: `ရက်၉၀ [PERIOD] | စပါး [CROP]` *(Confounded as PERIOD)*
  - `mT5-Continuous (Syllable-Split)`: `ရက်၉၀ [PERIOD] | စပါး [CROP]` *(Confounded as PERIOD)*
  - `BiLSTM-CNN-CRF (Word+Emb)`: `ရက်၉၀ [VAR] | စပါး [CROP]` *(Correct Match!)*
  - `BiLSTM-CNN-CRF (Syllable+Emb)`: `ရက်၉၀ [VAR] | စပါး [CROP]` *(Correct Match!)*
- **Linguistic Finding:** Numeric cultivar names that contain temporal duration words (`ရက်၉၀` = "90 days") represent an edge-case ambiguity where discriminative CRF bigram transition matrices slightly outperformed subword seq2seq generation by leveraging local adjacent token constraints (`စပါး`).

---

### Case 2: Discrete Packaging/Item Count (`COUNT`) vs. Metric Physical Quantity (`QTY`)

#### Sample 2.1 (Test Sentence #294 - Bag vs. Metric Weight):
- **Input Text:** `ဂျပ်ဆမ်၂၅ကီလိုဂရမ်ကို၁ဧကလျှင်၁အိတ်နှုန်းနှင့်ပိုတက်ရှ်ကို၃ဧကလျှင်၁အိတ်နှုန်းရောစပ်ထည့်ပေးပါ။`
- **Gold Standard:** `ဂျပ်ဆမ် [FERT] | ၂၅ကီလိုဂရမ် [QTY] | ၁ဧက [DIST] | ၁အိတ် [COUNT] | ပိုတက်ရှ် [FERT] | ၃ဧက [DIST] | ၁အိတ် [COUNT]`
- **Predictions:** All 5 models achieve 100% exact match on `၂၅ကီလိုဂရမ် [QTY]` and `၁အိတ် [COUNT]`, showing robust distinction between metric units and packaging sacks.

#### Sample 2.2 (Test Sentence #435 - Tank Count vs. Volume):
- **Input Text:** `၂၀လီတာဝင်ဆေးဖျန်းပုံးတစ်ပုံးလျှင်၅၀စီစီထည့်၍တစ်ဧကသို့ဖျန်းပေးရမည်။`
- **Gold Standard:** `၂၀လီတာ [QTY] | ဆေးဖျန်းပုံး [EQUIP] | တစ်ပုံး [COUNT] | ၅၀စီစီ [QTY] | တစ်ဧက [DIST] | ဖျန်း [FARM_OP]`
- **Predictions:** All 5 models correctly resolve `၂၀လီတာ` as `QTY`, `ဆေးဖျန်းပုံး` as `EQUIP`, `တစ်ပုံး` as `COUNT`, and `၅၀စီစီ` as `QTY`.

#### Sample 2.3 (Test Sentence #469 - Commercial Packaging):
- **Input Text:** `အာမိုကုမ္ပဏီထုတ်ဂျစ်ဆန်တစ်အိတ်လျှင်၂၅ကီလိုဂရမ်ရှိပါသည်။`
- **Gold Standard:** `အာမို [ORG] | ဂျစ်ဆန် [FERT] | တစ်အိတ် [COUNT] | ၂၅ကီလိုဂရမ် [QTY]`
- **Predictions:** All 5 models achieve perfect concordance.

---

### Case 3: Autonomous Compound Splitting (`CROP + CROP_PART`)

#### Sample 3.1 (Test Sentence #12 - Flower Bud & Symptoms):
- **Input Text:** `စပါးအပွင့်ဖူးချိန်တွင်အပူချိန်မြင့်မားပါကအပွင့်များခြောက်ကပ်တတ်ပါသည်။`
- **Gold Standard:** `စပါး [CROP] | အပွင့် [CROP_PART] | အပူချိန်မြင့်မား [WEATHER] | အပွင့် [CROP_PART] | ခြောက်ကပ် [SYM]`
- **Predictions:**
  - `mT5-Native-SP`: Exact Match (`စပါး [CROP] | အပွင့် [CROP_PART]`).
  - `BiLSTM (Syllable)`: Predicts `အပွင့်ဖူး [CROP_PART]`, demonstrating syllable-boundary affix drift.

#### Sample 3.2 (Test Sentence #38 - Crop Ear Anatomy):
- **Input Text:** `စပါးအနှံများအလေးချိန်မစီးခြင်းမှာအဘယ်ကြောင့်နည်း။`
- **Gold Standard:** `စပါး [CROP] | အနှံ [CROP_PART]`
- **Predictions:** All 5 models correctly split `စပါး` [CROP] and `အနှံ` [CROP_PART] without single-span merger collapse.

#### Sample 3.3 (Test Sentence #66 - Anatomy + Pest):
- **Input Text:** `သံပရာကိုင်းများပေါ်တွင်ဘီလားပိုး၏ဥများကိုရှာဖွေဖယ်ရှားပေးရပါသည်။`
- **Gold Standard:** `သံပရာ [CROP] | ကိုင်း [CROP_PART] | ဘီလားပိုး [PEST]`
- **Predictions:**
  - `mT5-Native-SP`: Exact match (`သံပရာ [CROP] | ကိုင်း [CROP_PART] | ဘီလားပိုး [PEST]`).
  - All other 4 models additionally tagged `ဥ [CROP_PART]`, interpreting insect eggs as plant anatomy, whereas gold guidelines treat insect eggs as non-plant attributes.

---

### Case 4: Clinical Disease (`DIS`) vs. Causal Biological Pathogen (`PATH`)

#### Sample 4.1 (Test Sentence #162 - Bacterial Wilt):
- **Input Text:** `ဘက်တီးရီးယားကြောင့်ဖြစ်သောပင်ညှိုးရောဂါအတွက်အီးအမ်ကိုရောစပ်အသုံးပြုပါကထိရောက်မှုရှိပါသည်။`
- **Gold Standard:** `ဘက်တီးရီးယား [PATH] | ပင်ညှိုးရောဂါ [DIS] | အီးအမ် [FERT]`
- **Predictions:** All 5 models achieve 100% exact match, correctly separating the microbial pathogen from the syndrome.

#### Sample 4.2 (Test Sentence #181 - Viral Leaf Curl):
- **Input Text:** `ဗိုင်းရပ်စ်ကြောင့်ဖြစ်သောရွက်လိပ်ရောဂါသည်ငရုပ်ပင်တွင်ကျရောက်တတ်ပါသည်။`
- **Gold Standard:** `ဗိုင်းရပ်စ် [PATH] | ရွက်လိပ်ရောဂါ [DIS] | ငရုပ် [CROP]`
- **Predictions:** All 5 models achieve 100% exact match.

#### Sample 4.3 (Test Sentence #186 - Specific Named Pathogen Strain):
- **Input Text:** `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ်ကြောင့်ပိန်းပင်များတွင်မိုဇိတ်ရောဂါကျရောက်နိုင်ပါသည်။`
- **Gold Standard:** `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]`
- **Predictions:**
  - `mT5-Native-SP (Champion)`: `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]` *(Exact Match)*
  - `mT5-Continuous (Word-Split)`: `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]` *(Exact Match)*
  - `mT5-Continuous (Syllable-Split)`: `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]` *(Exact Match)*
  - `BiLSTM-CNN-CRF (Word+Emb)`: `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [DIS] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]` *(Confounded PATH as DIS!)*
  - `BiLSTM-CNN-CRF (Syllable+Emb)`: `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [DIS] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]` *(Confounded PATH as DIS!)*
- **Linguistic Finding:** For compound pathogen names containing the word `ဗိုင်းရပ်စ်` (Virus) coupled with disease prefixes (`ဒါးရှီးမိုဇိတ်`), discriminative models erroneously tag the pathogen as `DIS`. `mT5-Native-SP` leverages cross-attention to recognize that the entity is the causal agent governed by `ကြောင့်` ("caused by").

---

## Suite 9: Out-Of-Vocabulary (OOV) / Unseen Entity Generalization

**Core Question:** *Do models memorize training vocabulary, or can they extract completely novel entity names (hybrid crops, new chemicals, unlisted pests) encountered in the test partition?*

### Methodology:
- Extracted all unique surface forms of entities across the 42,668 training sentences (13,234 unique surface words).
- Partitioned test entities into:
  - **Seen Entities (19,190 mentions):** Entity words that appeared in training.
  - **Unseen (OOV) Entities (911 mentions):** Novel entity names appearing exclusively in the held-out test partition.

### Empirical Results Table:

| Model Architecture | Seen Mention $F_1$ (%) | Unseen (OOV) Mention $F_1$ (%) | OOV Retention Rate (%) | Generalization Diagnosis |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **98.75%** (18,953 / 19,190) | **87.52%** (796 / 911) | **88.63%** | **High Contextual Generalization** |
| **mT5-Continuous (Word-Split)** | 95.02% (18,067 / 19,190) | 62.28% (597 / 911) | 65.55% | Severe Boundary Loss on OOV |
| **mT5-Continuous (Syllable-Split)**| 94.98% (18,063 / 19,190) | 62.18% (601 / 911) | 65.47% | Severe Boundary Loss on OOV |
| **BiLSTM-CNN-CRF (Syllable+Emb)** | 95.17% (18,240 / 19,190) | 61.99% (588 / 911) | 65.14% | Heavy Memorization Bias |
| **BiLSTM-CNN-CRF (Word+Emb)** | 96.53% (18,556 / 19,190) | **58.95%** (512 / 911) | **61.07%** | **Critical OOV Collapse** |

### Professional Judgments & Insights:
1. **The Core Contribution of Your Paper:** This suite provides the strongest empirical justification for adopting generative transformers in low-resource domain NER. On seen words, `BiLSTM (Word)` is competitive (**96.53% $F_1$**). However, on unseen terms, **BiLSTM collapses to 58.95% $F_1$ (a -37.58% absolute degradation)**.
2. **Subword Robustness:** `mT5-Native-SP` maintains **87.52% $F_1$ on OOV terms** (an OOV retention rate of **88.63%**). Because SentencePiece decomposes novel terms into familiar subword morphs, the model uses surrounding agricultural context (e.g. `... ဖြင့် ဆေးဖျန်းပါ`) to identify novel agrochemicals and cultivars accurately.

---

## Suite 10: Morphological Boundary Hygiene & Particle Leakage

**Core Question:** *Do models adhere to Annotation Manual Rule II.2 by strictly excluding trailing Burmese postpositions, plural markers, and particles (`တွေ`, `များ`, `ကို`, `တွင်`, `မှာ`, `ဖြင့်`, `နှင့်`, `မှ`, `သို့`, `သည်`, `ပါ`)?*

### Empirical Results Table:

| Model Architecture | Total Predicted Mentions | Leaked Affix Error Count | Affix Leakage Error Rate (%) | Boundary Hygiene Assessment |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | 20,104 | **0** | **0.00%** | **Pristine Boundary Hygiene** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 20,084 | 7 | 0.03% | Excellent |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 20,126 | 10 | 0.05% | Excellent |
| **mT5-Continuous (Syllable-Split)**| 19,867 | 12 | 0.06% | Excellent |
| **mT5-Continuous (Word-Split)** | 19,845 | 13 | 0.07% | Excellent |

### Professional Judgments & Insights:
1. **Model Compliance:** All five model architectures exhibit clean boundary hygiene, with affix leakage rates under 0.1% across 20,000 predictions.
2. **Generative Precision:** `mT5-Native-SP` achieved zero affix leaks across the entire 5,334-sentence test set, proving that the generative model learned the explicit termination boundary syntax of the dataset.

---

## Suite 11: Generic Umbrella Term Rejection (Validator Check 5.1)

**Core Question:** *Do models obey Validator Check 5.1 by refusing to tag abstract category umbrella words (`သီးနှံ`, `အပင်`, `ဆေး`, `ပိုးသတ်ဆေး`, `မှိုဆေး`, `မြေဩဇာ`, `ဓာတ်မြေဩဇာ`), maintaining them as non-entity background tokens (`O`)?*

### Empirical Results Table:

| Model Architecture | Total Occurrences in Test Set | False Positive Hallucinations | Rejection Accuracy (%) | Domain Discriminative Power |
|---|---|---|---|---|
| **mT5-Continuous (Syllable-Split)**| 1,753 | 108 | **93.84%** | High Rejection Filtering |
| **mT5-Continuous (Word-Split)** | 1,753 | 110 | 93.73% | High Rejection Filtering |
| **BiLSTM-CNN-CRF (Word+Emb)** | 1,753 | 111 | 93.67% | High Rejection Filtering |
| **mT5-Native-SP (Champion)** | 1,753 | 113 | 93.55% | High Rejection Filtering |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 1,753 | 120 | 93.15% | High Rejection Filtering |

### Professional Judgments & Insights:
1. **Consistent Rejection Baseline:** All models correctly identify that generic umbrella terms are non-entities roughly **93.6% of the time**.
2. **The 6.4% Hallucination Residual:** Across 1,753 mentions of terms like `ပိုးသတ်ဆေး` or `မြေဩဇာ`, models still falsely tag ~110–120 occurrences as entities (`PESTI` or `FERT`). This highlights a specific area for real-world deployment optimization: implementing a post-processing regex blacklist to catch the remaining ~6.4% false-positive umbrella terms.

---

## Statistical Significance Testing (Paired Bootstrap Resampling)

**Core Question:** *Are the observed performance differences between the champion generative model (`mT5-Native-SP`) and the comparator models statistically significant, or could they be attributed to sample variance?*

### Methodology:
- **Resampling Iterations:** $B = 1,000$ paired bootstrap resamples drawn with replacement from the 5,334 test sentences.
- **Confidence Interval:** Non-parametric empirical 95% Confidence Interval ($CI_{95} = [2.5\%, 97.5\%]$).
- **Two-tailed $p$-value:** Proportion of resamples where the performance delta reversed sign.

### Statistical Results Table:

| Comparison Pair | Mean Observed $\Delta F_1$ | 95% Confidence Interval ($CI_{95}$) | Bootstrap $p$-value | Academic Significance Tier |
|---|---|---|---|---|
| **Native-SP vs. BiLSTM-CNN-CRF (Word+Emb)** | **+3.35%** | **[+3.06%, +3.65%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. BiLSTM-CNN-CRF (Syllable+Emb)**| **+4.64%** | **[+4.30%, +5.01%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. mT5-Continuous (Word-Split)** | **+4.79%** | **[+4.46%, +5.13%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. mT5-Continuous (Syllable-Split)**| **+4.84%** | **[+4.50%, +5.19%]** | **$p < 0.001$** | **Statistically Significant (***)** |

### Scientific Conclusion:
Because the lower bound of the 95% Confidence Interval strictly exceeds +3.0% in all comparisons and the empirical $p$-value is $0.000$ across 1,000 resamples, **the superiority of `mT5-Native-SP` over both discriminative baselines and continuous generative ablations is statistically robust beyond doubt**.

---

## Recommended Paper Structure & Section Drafting Guide

When writing your manuscript, map these benchmark suites to specific sections:

### 1. Main Results Section (The Core Contribution):
- Present **Suite 1 (Table 1)** as your primary comparative performance table.
- Pair it with the **Statistical Significance Table** to confirm all gains over BiLSTM and continuous models are statistically verified ($p < 0.001$).
- Highlight that `mT5-Native-SP` achieves **98.24% $F_1$**, establishing an effective benchmark for low-resource agglutinative NLP.

### 2. Generalization & Vocabulary Robustness (The Major Discovery):
- Dedicate a dedicated subsection to **Suite 9 (OOV Generalization)**.
- Frame this as a central finding: discriminative sequence taggers with static word embeddings drop by **-37.58% $F_1$** on unseen entities, while native subword seq2seq maintains **87.52% $F_1$** (retaining 88.63% of performance).
- Pair this with **Suite 5 (Class Imbalance)**, showing that `mT5-Native-SP` outperforms BiLSTM by **+9.89% on long-tail categories** (95.49% vs. 85.60%).

### 3. Linguistic & Domain Analysis (Addressing Domain Specifics):
- Use **Suite 4 (Compound Splitting)** to show how the model respects morphological boundaries without merging distinct terms.
- Use **Suite 6 (Semantic Disambiguation)** and **Suite 8 (Qualitative Case Studies)** to discuss how models resolve fine-grained distinctions, highlighting the contrast in `TIME vs PERIOD`, `CROP vs VAR`, and `DIS vs PATH`.
- Reference **Suite 2 (Concept Gap)** to demonstrate that the generative model processes specialized agricultural nouns and universal quantitative units with equal fidelity.

### 4. Practical Deployment Considerations:
- Present **Suite 7 (Operational Efficiency)** alongside **Suite 3 (Zero-Tool Dependency)**:
  - While BiLSTM-CRF offers lower latency (~3.2 ms on edge devices), it requires an external dictionary word segmenter that introduces cascading errors.
  - `mT5-Native-SP` runs at ~28.5 ms per sentence on a T4 GPU and takes raw unsegmented text directly, making it an ideal candidate for cloud-based advisory services.
- Discuss **Suite 11 (Generic Rejection)** to show that a simple post-processing regex blacklist can eliminate the remaining ~6.4% false-positive umbrella terms in production.
