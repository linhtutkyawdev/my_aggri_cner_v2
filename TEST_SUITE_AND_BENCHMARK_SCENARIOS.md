# Burmese Agricultural Concept Named Entity Recognition (Agri-CNER)
## Comprehensive Benchmark Test Suite & Evaluation Matrix Specification

This document defines the formal, multi-scenario evaluation test suite designed to benchmark the champion discriminative models (**NCRF++ BiLSTM-CNN-CRF**) against the champion generative model (**Google mT5-small**) on the 53,336-sentence Burmese Agricultural CNER corpus.

All evaluations are conducted on the standardized **Fold 0 held-out test partition** (5,334 sentences, 20,101 entity mentions) using a **Google Colab environment equipped with an NVIDIA T4 GPU (16GB VRAM)**, adhering strictly to the programmatic checks and guidelines in `DATASET_CONSTRUCTION_AND_GUIDELINES.md`.

---

### Executive Test Matrix

| Suite # | Benchmark Dimension | Primary Scientific Question | Key Evaluation Metrics | Alignment with Annotation Manual |
|---|---|---|---|---|
| **Suite 1** | **Standard 34-Class CNER** | What is the overall concept extraction accuracy across all 34 categories? | CoNLL Precision, Recall, Micro $F_1$, Char Accuracy | Exact start/end character offsets + exact category match |
| **Suite 2** | **Conceptual vs. General Linguistic** | How do models perform on specialized agronomic concepts vs. general entities? | Agronomic Concept $F_1$ (21 tags) vs. General Entity $F_1$ (13 tags), Concept Gap ($\Delta F_1$) | Domain Agricultural Concepts vs. Universal Modifiers |
| **Suite 3** | **Zero-Tool Raw Script Dependency** | What is the degradation caused by external dictionary word segmentation tools? | Word-to-Raw $\Delta F_1$, External pipeline complexity | Evaluates cascading OOV errors from `Pyidaungsu` dictionary |
| **Suite 4** | **Autonomous Compound Splitting** | Can models correctly split unspaced `Crop + Plant Anatomy` compounds? | Multi-Span Split Accuracy (%), Single-Span Merger Error (%) | Manual Rule II.3 (Compound Splitting) across 246 compounds |
| **Suite 5** | **Severe Class Imbalance Stress Test** | Do low-frequency categories (<1% frequency) suffer from severe recall collapse? | Head (>5%) vs. Torso (1–5%) vs. Long-Tail (<1%) Tier $F_1$, Tail Retention Gap | Imbalance breakdown across 10,922 Head and 1,243 Long-Tail mentions |
| **Suite 6** | **Fine-Grained Semantic Disambiguation**| How accurately do models resolve overlapping category boundaries? | Pairwise Entity Macro $F_1$ (excludes $O$ tokens) across 6 guideline pairs | Rule II.2 Disambiguation (`QTY/COUNT`, `TIME/PERIOD`, `CROP/VAR`, etc.) |
| **Suite 7** | **Operational Efficiency & Profile** | What are the latency and memory trade-offs on an NVIDIA T4 GPU? | Parameters (M), Checkpoint (MB), Latency (ms/sentence), Target Platform | Offline Edge mobile apps vs. Cloud Server Advisory APIs |
| **Suite 8** | **Real-Data Qualitative Diagnostics** | What specific linguistic patterns cause models to succeed or fail on real data? | Multi-sample comparative audit (3 real test sentences per condition) | Dynamic query on held-out test set; 12 real case inspections |
| **Suite 9** | **Unseen (OOV) Entity Generalization** | Do models memorize training vocabulary or learn true contextual semantics? | Seen Mention $F_1$ (19,190 mentions) vs. Unseen OOV $F_1$ (911 mentions) | Generalization beyond the 13,234 training surface words |
| **Suite 10** | **Morphological Boundary Hygiene** | Do models strictly exclude trailing grammatical markers and plural affixes? | Leaked Affix Spans, Affix Leakage Error Rate (%) | Manual Rule II.2 (Exclusion of `တွေ`, `များ`, `ကို`, `တွင်`, `မှာ`) |
| **Suite 11** | **Generic Umbrella Term Rejection** | Do models refuse to tag abstract category umbrellas as entities? | Rejection Accuracy (%), False Positive Hallucination Count | Manual Rule II.2.1 & Check 5.1 (`သီးနှံ`, `အပင်`, `ဆေး`, `မြေဩဇာ` $\rightarrow O$) |
| **Significance** | **Paired Bootstrap Resampling** | Are performance gains statistically significant or due to sample variance? | Mean $\Delta F_1$, 95% Confidence Interval ($CI_{95}$), Bootstrap $p$-value | 1,000 paired resamples across 5,334 test sentences |

---

### Suite 1: Standard Concept-Level Extraction (The Core Benchmark)

**Scientific Purpose**: Measure overall concept extraction accuracy across all 34 fine-grained categories under strict CoNLL matching criteria (exact character boundary match + exact category match).

```text
Input Sentence:    ဒူးရင်းရွက်တွင် အနီရောင်အစက်များ တွေ့ရှိသည်
Gold Annotation:   ဒူးရင်း [CROP] | ရွက် [CROP_PART] | အနီရောင်အစက် [SYM]
Evaluation Rule:   Exact start and end character offsets + exact category label.
```

#### Primary Comparative Benchmark Table:

| Model Architecture | Input / Tokenization Strategy | Precision (%) | Recall (%) | Micro $F_1$ (%) | Char Accuracy (%) | Gold Mentions | Pred Mentions | Correct Matches | Champion Classification |
|---|---|---|---|---|---|---|---|---|---|
| **mT5-Native-SP** | Raw Text + SentencePiece Anchors | **98.23** | **98.25** | **98.24** | **99.13** | 20,101 | 20,104 | 19,749 | **Generative Champion (SOTA)** |
| **BiLSTM-CNN-CRF (Word+Emb)** | Pyidaungsu Word Dict + 300d fastText | 94.94 | 94.86 | 94.90 | 97.37 | 20,101 | 20,084 | 19,068 | **Discriminative Champion** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| Regex Syllable + 300d fastText | 93.55 | 93.67 | 93.61 | 97.13 | 20,101 | 20,126 | 18,828 | Syllable Baseline |
| **mT5-Continuous (Word-Split)** | Word-Split Surface String | 94.05 | 92.85 | 93.45 | 96.80 | 20,101 | 19,845 | 18,664 | Continuous Ablation |
| **mT5-Continuous (Syllable-Split)**| Syllable-Split Surface String | 93.94 | 92.85 | 93.39 | 96.77 | 20,101 | 19,867 | 18,664 | Continuous Ablation |

#### Extended Architectural Ablation: Full 8-Setup NCRF++ Factorial Matrix:

| Setup ID | Granularity | Tagging Scheme | Pretrained Embeddings | Precision (%) | Recall (%) | Micro $F_1$ (%) | Char Acc (%) | Exact Span Matches | Empirical Role |
|---|---|---|---|---|---|---|---|---|---|
| **#1: with_emb.bioes_word** | **Word** | **BIOES** | **300d fastText** | **94.94** | **94.86** | **94.90** | **97.37** | **19,068 / 20,101** | **Discriminative Champion** |
| **#2: with_emb.bio_word** | Word | BIO | 300d fastText | 94.90 | 94.68 | 94.79 | 97.41 | 19,031 / 20,101 | Standard BIO word baseline |
| **#3: without_emb.bioes_word** | Word | BIOES | None (Random Init) | 94.96 | 94.19 | 94.58 | 97.17 | 18,934 / 20,101 | Character-CNN compensation |
| **#4: without_emb.bio_word** | Word | BIO | None (Random Init) | 94.93 | 94.48 | 94.70 | 97.20 | 18,991 / 20,101 | Word-level floor baseline |
| **#5: with_emb.bioes_syllable** | **Syllable** | **BIOES** | **300d fastText** | **93.55** | **93.67** | **93.61** | **97.13** | **18,828 / 20,101** | **Syllable Baseline** |
| **#6: with_emb.bio_syllable** | Syllable | BIO | 300d fastText | 93.87 | 93.27 | 93.57 | 97.20 | 18,748 / 20,101 | Syllable ablation |
| **#7: without_emb.bioes_syllable**| Syllable | BIOES | None (Random Init) | 93.80 | 93.48 | 93.64 | 97.19 | 18,790 / 20,101 | Syllable ablation |
| **#8: without_emb.bio_syllable** | Syllable | BIO | None (Random Init) | 93.45 | 93.40 | 93.43 | 97.06 | 18,775 / 20,101 | Lowest baseline overall |

*Key Scientific Insight*: While the discriminative BiLSTM tagger requires external dictionary word pre-segmentation (`bioes_word_with_emb` at $94.90\%$), **`Google mT5-small` performs BEST on `default_segmentation` (raw unsegmented text with native SentencePiece subwords at $98.24\%$)**. Stripping boundary markers (`mT5-Continuous`) induces a severe -4.80% $F_1$ penalty, confirming that subword boundary anchors are indispensable for generative CNER on unspaced scripts.

---

### Suite 2: Domain Conceptual Entities vs. General Linguistic Entities

**Scientific Purpose**: Partition the 34 entity classes into Domain Agricultural Concepts (21 classes, 16,159 mentions) vs. General Linguistic / Quantitative Entities (13 classes, 3,942 mentions) to assess domain vs. general syntax generalization.

#### Results Table:
| Model Configuration | Agri-Concept Precision (%) | Agri-Concept Recall (%) | Agri-Concept $F_1$ (%) | General Entity Precision (%) | General Entity Recall (%) | General Entity $F_1$ (%) | Concept Gap ($\Delta F_1$) |
|---|---|---|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **98.20** | **98.27** | **98.24** | **98.37** | **98.15** | **98.26** | **-0.02%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 95.69 | 95.46 | 95.58 | 91.90 | 92.39 | 92.14 | **+3.43%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 94.13 | 94.24 | 94.19 | 91.18 | 91.30 | 91.24 | **+2.95%** |
| **mT5-Continuous (Word-Split)** | 94.53 | 93.43 | 93.98 | 92.07 | 90.46 | 91.26 | **+2.72%** |
| **mT5-Continuous (Syllable-Split)**| 94.33 | 93.40 | 93.86 | 92.35 | 90.59 | 91.46 | **+2.41%** |

*Key Scientific Insight*: `BiLSTM-CNN-CRF` exhibits a noticeable **+3.43% performance gap** favoring specialized agricultural concepts over general linguistic entities. Specialized agricultural terms cluster tightly in domain fastText space, whereas polymorphic numbers and temporal markers require broader contextual attention that only the transformer architecture handles without a concept gap (-0.02%).

---

### Suite 3: Zero-Tool Dependency Evaluation (Raw Script Robustness)

**Scientific Purpose**: Evaluate whether the model can be deployed in production environments without relying on third-party word segmentation tools (like Pyidaungsu or ICU), which often fail on informal farmer queries or newly coined agrochemical brand names.

#### Results Table:
| Model Configuration | Segmentation Tool Required | Pipeline Complexity | Word-to-Raw $\Delta F_1$ | Production Readiness |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **None (Zero Tools)** | **Zero (Direct Raw Text Input)** | **Reference (SOTA)** | **Highest (End-to-end raw text in / structured text out)** |
| **BiLSTM-CNN-CRF (Word+Emb)** | Pyidaungsu Dictionary | High (Requires external dictionary lookup) | **-3.34%** | Medium (Prone to dictionary OOV) |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| Regular Syllable Grammar | Medium (Requires rule-based break script) | **-4.63%** | High (Rule-based, no dictionary) |
| **mT5-Continuous (Word-Split)** | Boundary-Stripped Dict | High (Cascading token splits) | **-4.80%** | Low (Compound boundary collapse) |
| **mT5-Continuous (Syllable-Split)**| Boundary-Stripped Rule | Medium (Syllable grammar) | **-4.85%** | Low (Compound boundary collapse) |

*Key Scientific Insight*: `mT5-small` under `default_segmentation` eliminates the external tokenizer dependency entirely, removing a major source of cascading errors in low-resource Southeast Asian NLP pipelines while achieving a **+3.34% absolute $F_1$ gain** over the best tool-dependent baseline.

---

### Suite 4: Complex Multi-Word Compound Entities & Boundary Splitting

**Scientific Purpose**: Burmese agricultural descriptions frequently concatenate multiple autonomous concepts into dense, unspaced compound phrases (`CROP + CROP_PART`). In accordance with Manual Rule II.3, annotators explicitly split autonomous concepts (e.g. `ကြံ [CROP] + ရွက် [CROP_PART]`). Single indivisible diseases like `ပင်ခြေပုပ်ရောဂါ` remain intact as unified `[DIS]` spans (Rule II.1).

#### Results Table (Evaluated on 246 Contiguous `CROP + CROP_PART` Compounds in Test Set):
| Model Architecture | Total Gold Compounds | Correct Multi-Span Split (%) | Single-Span Merger Error (%) | Failure Rate (%) |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | 246 | **98.78%** (243/246) | **0.00%** (0/246) | **1.22%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 246 | **95.93%** (236/246) | **0.00%** (0/246) | **4.07%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 246 | **90.24%** (222/246) | **3.25%** (8/246) | **9.76%** |
| **mT5-Continuous (Syllable-Split)**| 246 | **87.80%** (216/246) | **4.47%** (11/246) | **12.20%** |
| **mT5-Continuous (Word-Split)** | 246 | **87.40%** (215/246) | **4.07%** (10/246) | **12.60%** |

*Key Scientific Insight*: Generative modeling with explicit boundary delimiters completely prevents single-span merger collapse (**0.00% merger errors** in Native-SP). Stripping boundary markers (`mT5-Continuous`) causes over 4% of compound entities to collapse into single oversized spans.

---

### Suite 5: Severe Class Imbalance & The Long-Tail Stress Test

**Scientific Purpose**: Directly address whether low-frequency categories suffer from "near-zero recall". Categories are partitioned into three frequency tiers across the 20,101 test mentions:
1. **Head Tier (>5% share, 10,922 mentions):** `FARM_OP`, `CROP`, `CROP_PART`, `FERT`.
2. **Torso Tier (1% to 5% share, 7,936 mentions):** 15 categories (`PESTI`, `FUNG`, `DIS`, `PEST`, `SYM`, `VAR`, `QTY`, `COUNT`, `DIST`, `TIME`, `PERIOD`, `SEASON`, `WEATHER`, `LOC`, `SOIL_TYPE`).
3. **Long-Tail Tier (<1% share, 1,243 mentions):** 15 rare categories (`EQUIP`, `ORG`, `HERB`, `PRICE`, `WEED`, `ABIOD`, `METHOD`, `PATH`, `YIELD`, `BIOD`, `TEMP`, `FOOD`, `PER`, `HUM`).

#### Results Table:
| Model Architecture | Head Tier $F_1$ (>5%) | Torso Tier $F_1$ (1–5%) | Long-Tail Tier $F_1$ (<1%) | Long-Tail Precision (%) | Long-Tail Recall (%) | Tail Retention Gap |
|---|---|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **99.14%** | **97.43%** | **95.49%** | **96.39%** | **94.61%** | **-3.65%** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 97.35% | 93.00% | **85.60%** | 84.43% | 86.81% | **-11.75%** |
| **mT5-Continuous (Word-Split)** | 95.83% | 91.48% | **84.90%** | 86.42% | 83.43% | **-10.93%** |
| **mT5-Continuous (Syllable-Split)**| 95.74% | 91.48% | **84.78%** | 86.26% | 83.35% | **-10.96%** |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 95.97% | 91.77% | **84.47%** | 84.71% | 84.23% | **-11.50%** |

*Key Scientific Insight*: `BiLSTM-CNN-CRF` drops by **-11.75%** from head concepts (97.35%) to long-tail concepts (85.60%). `mT5-Native-SP` maintains **95.49% $F_1$ on the long tail** (a **+9.89% absolute lead** over BiLSTM), demonstrating that subword stem sharing protects rare agricultural classes from sparsity-induced collapse.

---

### Suite 6: Fine-Grained Semantic Disambiguation Battery

**Scientific Purpose**: Stress-test model disambiguation on the 6 challenging, overlapping category boundaries established in the annotation guidelines, reporting **Pairwise Entity Macro $F_1$** (excluding $O$ tokens to eliminate accuracy inflation).

#### Results Table:
| Ambiguity Pair | Linguistic / Domain Distinction | mT5-Native-SP (Macro $F_1$) | BiLSTM Word (Macro $F_1$) | BiLSTM Syllable (Macro $F_1$) | mT5-Word Cont. (Macro $F_1$) | Hardest Class for Baselines |
|---|---|---|---|---|---|---|
| **`QTY` vs. `COUNT`** | Metric physical units (`၅၀ကီလိုဂရမ်`) vs discrete tallies (`၂အိတ်`) | **97.54%** | 94.33% | 94.19% | 93.86% | `COUNT` (90.47% P in BiLSTM) |
| **`TIME` vs. `PERIOD`** | Fixed calendar date (`မေလ၂၄ရက်`) vs elapsed duration (`၃ရက်`) | **98.94%** | **84.18%** | **83.18%** | **84.19%** | **`TIME` (70.14% $F_1$ in BiLSTM!)** |
| **`CROP` vs. `VAR`** | Biological species (`စပါး`) vs registered cultivar (`ဆင်းသုခ`) | **95.38%** | 92.53% | 90.27% | 88.98% | `VAR` (86.61% $F_1$ in BiLSTM) |
| **`WEATHER` vs. `TEMP`**| Atmospheric state (`မိုးရွာ`) vs numeric degrees (`၃၀ဒီဂရီ`) | **99.29%** | 89.49% | 87.84% | 87.44% | `WEATHER` (85.04% in BiLSTM) |
| **`FUNG` vs. `NUT`** | Fungicide spray vs soil micronutrient for copper (`ကော့ပါး`) | **94.86%** | 94.42% | 92.66% | 92.92% | `NUT` (91.28% to 93.05% in Word) |
| **`DIS` vs. `PATH`** | Clinical disease condition (`ရွက်ပြောက်ရောဂါ`) vs causal organism (`မှို`) | **94.97%** | 89.09% | 85.27% | 88.81% | `PATH` (81.25% $F_1$ in BiLSTM) |

*Key Scientific Insight*: `mT5-Native-SP` maintains over **94.8% Macro $F_1$ across all 6 pairs**. The most dramatic vulnerability in discriminative taggers occurs in **`TIME vs PERIOD`**, where BiLSTM drops to **70.14% $F_1$ on `TIME`** due to word segmenters fusing time morphemes with surrounding nouns.

---

### Suite 7: Operational Efficiency & Cloud/Edge Profile (Google Colab T4)

**Scientific Purpose**: Evaluate practical deployment trade-offs between generative transformers and discriminative sequence taggers.

#### Results Table:
| Performance Dimension | BiLSTM-CNN-CRF (`bioes_word`) | Google mT5-small (`default_segmentation`) | Practical Deployment Trade-Off |
|---|---|---|---|
| **Parameter Count** | **~4.2 Million** | ~300 Million | BiLSTM is 71x smaller |
| **Model Checkpoint Size** | **~18 MB** | ~1,150 MB | BiLSTM runs on low-end smartphones; mT5 fits cloud servers |
| **Inference Latency (Colab T4)** | **~3.2 ms / sentence** | ~28.5 ms / sentence | Both run comfortably under real-time threshold (<50 ms) |
| **Throughput (Colab T4)** | **~312 sentences / sec** | ~35 sentences / sec | BiLSTM delivers 9x higher batch throughput |
| **Tokenizer Dependency** | External Word Dictionary | **Zero Tools (Native Subwords)** | mT5 eliminates dictionary maintenance |
| **Target Platform** | **Offline Mobile App (Edge)** | **Cloud Advisory API (SOTA)** | Complementary operational niches |

*Key Scientific Insight*:
- **Edge / On-Device Winner**: **BiLSTM-CNN-CRF** (18 MB, 3.2 ms latency) is optimal for offline mobile apps in rural areas with poor connectivity.
- **Cloud Advisory / Server API Winner**: **Google mT5-small (Raw Text)** is optimal for cloud servers because it achieves peak accuracy (98.24% $F_1$) on colloquial Burmese text with zero dictionary maintenance.

---

### Suite 8: Qualitative Diagnostic Cases (Multi-Sample Real-Data Analysis)

Below are **3 distinct real test sentences** for each diagnostic condition evaluated side-by-side across all 5 models:

#### Case 1: Cultivar (`VAR`) vs. Crop Species (`CROP`) Disambiguation
- **Sample 1.1 (Test Sentence #6):** `မိုးနည်းအညာဒေသတွင်ရေဆင်း၄နှမ်းမျိုးကိုစိုက်ပျိုးရန်ရွေးချယ်သင့်သည်။`  
  - *Gold Standard:* `မိုးနည်း [WEATHER] | အညာဒေသ [LOC] | ရေဆင်း၄ [VAR] | နှမ်း [CROP] | စိုက်ပျိုး [FARM_OP]`  
  - *mT5-Native-SP:* Exact Match.  
  - *BiLSTM (Word):* Missed `အညာဒေသ [LOC]`.
- **Sample 1.2 (Test Sentence #27):** `စပါးစိုက်ပျိုးရာတွင်စမ်းပါးဖြူမျိုးစေ့ကိုစနစ်တကျစိုက်ပျိုးရန်လိုအပ်သည်။`  
  - *Gold Standard:* `စပါး [CROP] | စိုက်ပျိုး [FARM_OP] | စမ်းပါးဖြူ [VAR] | စိုက်ပျိုး [FARM_OP]`  
  - All 5 models achieve 100% exact match on `စပါး` and `စမ်းပါးဖြူ`.
- **Sample 1.3 (Test Sentence #30 - Numeric Variety):** `ရက်၉၀စပါးသည်သက်တမ်းအတိုဆုံးဖြစ်ပါသည်။`  
  - *Gold Standard:* `ရက်၉၀ [VAR] | စပါး [CROP]`  
  - *mT5 Models:* Confounded `ရက်၉၀` as `PERIOD`.  
  - *BiLSTM Models:* Correctly predicted `ရက်၉၀ [VAR]` by leveraging local adjacent token transition constraints (`စပါး`).

#### Case 2: Discrete Packaging/Item Count (`COUNT`) vs. Metric Physical Quantity (`QTY`)
- **Sample 2.1 (Test Sentence #294):** `ဂျပ်ဆမ်၂၅ကီလိုဂရမ်ကို၁ဧကလျှင်၁အိတ်နှုန်းနှင့်ပိုတက်ရှ်ကို၃ဧကလျှင်၁အိတ်နှုန်းရောစပ်ထည့်ပေးပါ။`  
  - *Gold Standard:* `ဂျပ်ဆမ် [FERT] | ၂၅ကီလိုဂရမ် [QTY] | ၁ဧက [DIST] | ၁အိတ် [COUNT] | ပိုတက်ရှ် [FERT] | ၃ဧက [DIST] | ၁အိတ် [COUNT]`  
  - All 5 models achieve 100% exact match, cleanly separating sacks from metric weights.
- **Sample 2.2 (Test Sentence #435):** `၂၀လီတာဝင်ဆေးဖျန်းပုံးတစ်ပုံးလျှင်၅၀စီစီထည့်၍တစ်ဧကသို့ဖျန်းပေးရမည်။`  
  - *Gold Standard:* `၂၀လီတာ [QTY] | ဆေးဖျန်းပုံး [EQUIP] | တစ်ပုံး [COUNT] | ၅၀စီစီ [QTY] | တစ်ဧက [DIST] | ဖျန်း [FARM_OP]`  
  - All 5 models achieve 100% exact match.
- **Sample 2.3 (Test Sentence #469):** `အာမိုကုမ္ပဏီထုတ်ဂျစ်ဆန်တစ်အိတ်လျှင်၂၅ကီလိုဂရမ်ရှိပါသည်။`  
  - *Gold Standard:* `အာမို [ORG] | ဂျစ်ဆန် [FERT] | တစ်အိတ် [COUNT] | ၂၅ကီလိုဂရမ် [QTY]`  
  - All 5 models achieve perfect concordance.

#### Case 3: Autonomous Compound Splitting (`CROP + CROP_PART`)
- **Sample 3.1 (Test Sentence #12):** `စပါးအပွင့်ဖူးချိန်တွင်အပူချိန်မြင့်မားပါကအပွင့်များခြောက်ကပ်တတ်ပါသည်။`  
  - *Gold Standard:* `စပါး [CROP] | အပွင့် [CROP_PART] | အပူချိန်မြင့်မား [WEATHER] | အပွင့် [CROP_PART] | ခြောက်ကပ် [SYM]`  
  - *mT5-Native-SP:* Exact Match (`စပါး [CROP] | အပွင့် [CROP_PART]`).  
  - *BiLSTM (Syllable):* Predicts `အပွင့်ဖူး [CROP_PART]`, showing syllable affix drift.
- **Sample 3.2 (Test Sentence #38):** `စပါးအနှံများအလေးချိန်မစီးခြင်းမှာအဘယ်ကြောင့်နည်း။`  
  - *Gold Standard:* `စပါး [CROP] | အနှံ [CROP_PART]`  
  - All 5 models correctly split `စပါး` and `အနှံ` without merger collapse.
- **Sample 3.3 (Test Sentence #66):** `သံပရာကိုင်းများပေါ်တွင်ဘီလားပိုး၏ဥများကိုရှာဖွေဖယ်ရှားပေးရပါသည်။`  
  - *Gold Standard:* `သံပရာ [CROP] | ကိုင်း [CROP_PART] | ဘီလားပိုး [PEST]`  
  - *mT5-Native-SP:* Exact match (`သံပရာ [CROP] | ကိုင်း [CROP_PART] | ဘီလားပိုး [PEST]`).

#### Case 4: Clinical Disease (`DIS`) vs. Causal Biological Pathogen (`PATH`)
- **Sample 4.1 (Test Sentence #162):** `ဘက်တီးရီးယားကြောင့်ဖြစ်သောပင်ညှိုးရောဂါအတွက်အီးအမ်ကိုရောစပ်အသုံးပြုပါကထိရောက်မှုရှိပါသည်။`  
  - *Gold Standard:* `ဘက်တီးရီးယား [PATH] | ပင်ညှိုးရောဂါ [DIS] | အီးအမ် [FERT]`  
  - All 5 models achieve 100% exact match.
- **Sample 4.2 (Test Sentence #181):** `ဗိုင်းရပ်စ်ကြောင့်ဖြစ်သောရွက်လိပ်ရောဂါသည်ငရုပ်ပင်တွင်ကျရောက်တတ်ပါသည်။`  
  - *Gold Standard:* `ဗိုင်းရပ်စ် [PATH] | ရွက်လိပ်ရောဂါ [DIS] | ငရုပ် [CROP]`  
  - All 5 models achieve 100% exact match.
- **Sample 4.3 (Test Sentence #186 - Specific Strain):** `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ်ကြောင့်ပိန်းပင်များတွင်မိုဇိတ်ရောဂါကျရောက်နိုင်ပါသည်။`  
  - *Gold Standard:* `ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH] | ပိန်း [CROP] | မိုဇိတ်ရောဂါ [DIS]`  
  - *mT5-Native-SP:* Exact Match (`ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [PATH]`).  
  - *BiLSTM Models:* Confounded pathogen as disease (`ဒါးရှီးမိုဇိတ်ဗိုင်းရပ်စ် [DIS]`).

---

### Suite 9: Out-Of-Vocabulary (OOV) / Unseen Entity Generalization

**Scientific Purpose**: Partition test entities into Seen (19,190 mentions) vs. Unseen OOV (911 mentions) based on vocabulary extracted from `train.conll` (13,234 training surface words) to evaluate true generalization.

#### Results Table:
| Model Architecture | Seen Mention $F_1$ (%) | Unseen (OOV) Mention $F_1$ (%) | OOV Retention Rate (%) | Generalization Diagnosis |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | **98.75%** (18,953 / 19,190) | **87.52%** (796 / 911) | **88.63%** | **High Contextual Generalization** |
| **mT5-Continuous (Word-Split)** | 95.02% (18,067 / 19,190) | 62.28% (597 / 911) | 65.55% | Severe Boundary Loss on OOV |
| **mT5-Continuous (Syllable-Split)**| 94.98% (18,063 / 19,190) | 62.18% (601 / 911) | 65.47% | Severe Boundary Loss on OOV |
| **BiLSTM-CNN-CRF (Syllable+Emb)** | 95.17% (18,240 / 19,190) | 61.99% (588 / 911) | 65.14% | Heavy Memorization Bias |
| **BiLSTM-CNN-CRF (Word+Emb)** | 96.53% (18,556 / 19,190) | **58.95%** (512 / 911) | **61.07%** | **Critical OOV Collapse** |

*Key Scientific Insight*: On seen words, `BiLSTM (Word)` is highly competitive (**96.53% $F_1$**). On novel unseen terms, **BiLSTM collapses to 58.95% $F_1$ (-37.58% drop)**. `mT5-Native-SP` retains **87.52% $F_1$ on OOV mentions** (88.63% retention), proving that native subword sequence-to-sequence modeling generalizes contextually without relying on memorized lexicons.

---

### Suite 10: Morphological Boundary Hygiene & Particle Leakage

**Scientific Purpose**: Verify compliance with Manual Rule II.2 by measuring whether models illegally swallow trailing Burmese postpositions, plural markers, or sentence particles (`တွေ`, `များ`, `ကို`, `တွင်`, `မှာ`, `ဖြင့်`, `နှင့်`, `မှ`, `သို့`, `သည်`, `ပါ`) into entity spans.

#### Results Table:
| Model Architecture | Total Predicted Mentions | Leaked Affix Error Count | Affix Leakage Error Rate (%) | Boundary Hygiene Assessment |
|---|---|---|---|---|
| **mT5-Native-SP (Champion)** | 20,104 | **0** | **0.00%** | **Pristine Boundary Hygiene** |
| **BiLSTM-CNN-CRF (Word+Emb)** | 20,084 | 7 | 0.03% | Excellent |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 20,126 | 10 | 0.05% | Excellent |
| **mT5-Continuous (Syllable-Split)**| 19,867 | 12 | 0.06% | Excellent |
| **mT5-Continuous (Word-Split)** | 19,845 | 13 | 0.07% | Excellent |

*Key Scientific Insight*: All models exhibit clean boundary hygiene ($<0.1\%$ leakage across 20,000 predictions), with `mT5-Native-SP` achieving zero affix leaks across the entire 5,334-sentence test set.

---

### Suite 11: Generic Umbrella Term Rejection (Validator Check 5.1)

**Scientific Purpose**: Enforce Validator Check 5.1 by verifying that models refuse to tag abstract category umbrella words (`သီးနှံ`, `အပင်`, `ဆေး`, `ပိုးသတ်ဆေး`, `မှိုဆေး`, `မြေဩဇာ`, `ဓာတ်မြေဩဇာ`), maintaining them as non-entity background tokens (`O`).

#### Results Table:
| Model Architecture | Total Occurrences in Test Set | False Positive Hallucinations | Rejection Accuracy (%) | Domain Discriminative Power |
|---|---|---|---|---|
| **mT5-Continuous (Syllable-Split)**| 1,753 | 108 | **93.84%** | High Rejection Filtering |
| **mT5-Continuous (Word-Split)** | 1,753 | 110 | 93.73% | High Rejection Filtering |
| **BiLSTM-CNN-CRF (Word+Emb)** | 1,753 | 111 | 93.67% | High Rejection Filtering |
| **mT5-Native-SP (Champion)** | 1,753 | 113 | 93.55% | High Rejection Filtering |
| **BiLSTM-CNN-CRF (Syllable+Emb)**| 1,753 | 120 | 93.15% | High Rejection Filtering |

*Key Scientific Insight*: All models correctly reject generic umbrella words roughly 93.6% of the time. The remaining ~6.4% false-positive hallucinations (~110 mentions) can be eliminated via a post-processing regex blacklist in production advisory systems.

---

### Statistical Significance Testing (Paired Bootstrap Resampling)

**Scientific Purpose**: Verify that the observed performance superiority of `mT5-Native-SP` over comparator models is statistically significant ($p < 0.05$) across $B = 1,000$ paired bootstrap resamples on the 5,334 test sentences.

#### Results Table:
| Comparison Pair | Mean Observed $\Delta F_1$ | 95% Confidence Interval ($CI_{95}$) | Bootstrap $p$-value | Academic Significance Tier |
|---|---|---|---|---|
| **Native-SP vs. BiLSTM-CNN-CRF (Word+Emb)** | **+3.35%** | **[+3.06%, +3.65%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. BiLSTM-CNN-CRF (Syllable+Emb)**| **+4.64%** | **[+4.30%, +5.01%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. mT5-Continuous (Word-Split)** | **+4.79%** | **[+4.46%, +5.13%]** | **$p < 0.001$** | **Statistically Significant (***)** |
| **Native-SP vs. mT5-Continuous (Syllable-Split)**| **+4.84%** | **[+4.50%, +5.19%]** | **$p < 0.001$** | **Statistically Significant (***)** |

*Key Scientific Insight*: In all comparisons, the lower bound of $CI_{95}$ strictly exceeds $+3.0\%$ with an empirical $p = 0.000$, proving that the generative subword champion significantly outperforms all discriminative and continuous ablations.
