# Burmese Agricultural Concept Named Entity Recognition (Agri-CNER)
## Dataset Construction Methodology, Annotation Manual, and Automated Quality Control Specification

This document records the end-to-end dataset construction lifecycle, annotator operational guidelines, and programmatic validation rules used to produce the gold-standard corpus of 53,336 sentences across 34 agricultural concept categories from Greenway Myanmar.

---

### Part I: The Human-in-the-Loop Curation Lifecycle

A dataset of 53,336 sentences cannot be created purely by hand without human fatigue introducing silent syntax errors, nor can it be created purely by static regex scripts without losing subtle Burmese agricultural semantics. The curation architecture paired **human linguistic expertise** with **custom command-line validation machinery (`agri-ner`)**.

```
[193k Raw Greenway Crawl]
          │
          ▼
1. Pre-Clean & De-Duplication
   - Strip duplicate forum threads & syndicated articles
   - Remove conversational fluff ("မင်္ဂလာပါဆရာ", "သိချင်လို့ပါ") & emojis
   - Repair broken font encoding & split syllables ("ဖေဖော် ဝါ ရီ" -> "ဖေဖော်ဝါရီ")
   - Correct frequent typos ("ဆေးဖြန်" -> "ဆေးဖျန်း")
   - Reconstruct incomplete fragments into grammatical sentences
          │
          ▼
2. Primary Annotation Floor
   - Delimiter syntax: `text@TAG|`
   - Non-entity background tokens: `text@O|`
   - Expert disambiguation (e.g., "ပြောင်း" as verb @O vs. maize @CROP)
   - Technical context resolution (e.g., "ကော့ပါး" as fungicide @FUNG vs. micronutrient @NUT)
          │
          ▼
3. Deterministic Batch Harmonization
   - CLI batch execution: `uv run agri-ner fix-term`
   - Canonical concept overrides (e.g., "အစိုဓာတ်" normalized to WEATHER)
   - Compound splitting ("ကြက်သွန်@CROP|ဥ@CROP_PART|")
   - Automatic fusion of adjacent non-entity segments (`@O|...@O|` -> unified `@O|`)
          │
          ▼
4. Programmatic Quality Gate (Automated Validation)
   - CLI validator: `uv run agri-ner validate <chunk.txt>`
   - Syntactic checks (pipe termination, whitespace absence, no `@@`, valid token format)
   - Viability filters (reject all-O, reject pure measurement lines, reject fragments <35 chars)
   - Morphological checks (strip plural markers "တွေ" / "များ" from entity spans)
   - Lexical heuristic checks (reject generic category umbrellas like "သီးနှံ", "ဆေး")
   - Numerical checks (TEMP requires digits; PERIOD requires time unit)
          │
     ┌────┴──────────────────────────┐
     ▼                               ▼
[>95% Passed Clean]          [<5% Quarantined: *.invalid.txt]
     │                               │
     │                       5. Surgical Repair Workshop
     │                          - Strip leaked affixes
     │                          - Resolve ambiguous boundaries
     │                          - Re-validate until 0 errors
     │                               │
     └───────────────┬───────────────┘
                     ▼
          [53,336 Gold Sentences]
```

---

### Part II: Annotator's Operational Rule Book

#### 1. Span Boundary & Morphological Rules
1. **Maximal Span Principle (Longest Meaningful Entity Wins)**:
   - Capture the complete, cohesive concept as a single span. Do not prematurely dissect compound concepts.
   - `YES`: `ပဲတီစိမ်း@CROP|` (Mung bean) | `NO`: `ပဲ@CROP|တီစိမ်း@O|`
   - `YES`: `ငမြှောင်တောင်@PEST|` (Armyworm) | `NO`: `ငမြှောင်@PEST|တောင်@O|`
   - `YES`: `ဆေးဖျန်းပုံး@EQUIP|` (Sprayer bucket) | `NO`: `ဆေးဖျန်း@FARM_OP|ပုံး@EQUIP|`

2. **Strict Exclusion of Particles, Plurals, and Affixes**:
   - Grammatical markers, plural affixes (`တွေ`, `များ`), postpositions (`တွင်`, `မှာ`, `ကို`), and sentence-ending particles (`ပါ`, `သည်`) must NEVER remain inside an entity span.
   - `YES`: `အရွက်@CROP_PART|တွေ@O|` | `NO`: `အရွက်တွေ@CROP_PART|`
   - `YES`: `စပါးဆစ်ပိုး@PEST|များ@O|` | `NO`: `စပါးဆစ်ပိုးများ@PEST|`
   - `YES`: `မြေဆွေး@FERT|ကို@O|` | `NO`: `မြေဆွေးကို@FERT|`

3. **Compound Splitting (Multi-Concept Expressions)**:
   - When a compound contains distinct, autonomous agricultural concepts, split them:
   - Crop + Plant Anatomical Part:
     - `ကြက်သွန်@CROP|ဥ@CROP_PART|` (Onion + Bulb)
     - `ပြောင်း@CROP|ဖူး@CROP_PART|` (Corn + Cob)
     - `ပဲ@CROP|ရွက်@CROP_PART|` (Bean + Leaf)
     - `စပါး@CROP|နှံ@CROP_PART|` (Paddy + Panicle)

4. **Substring & False Morpheme Traps**:
   - Do not break an indivisible semantic term just because part of it resembles an entity:
   - `ဆန်ခါ@EQUIP|` (Sieve) $\rightarrow$ DO NOT split into `ဆန်@FOOD|ခါ@O|`
   - `ဆောင်းပါး@O|` (Article) $\rightarrow$ DO NOT split into `ဆောင်း@SEASON|ပါး@O|`
   - `ဇွန်း@QTY|` (Spoonful) $\rightarrow$ DO NOT split into `ဇွန်@TIME|း@O|`

5. **Unit Integrity in Quantities**:
   - In `QTY` spans, the numeric value, range, and measurement unit must remain together. Approximations like `ခန့်` remain in `O`.
   - `YES`: `၂၀-၄၀ကီလိုဂရမ်@QTY|` | `NO`: `၂၀-၄၀ကီလို@QTY|ဂရမ်@O|`
   - `YES`: `၄၅-၆၅ကီလိုဂရမ်@QTY|ခန့်@O|` | `NO`: `၄၅-၆၅ကီလိုဂရမ်ခန့်@QTY|`

#### 2. Semantic Disambiguation & Conflict Resolution
1. **Generic Terms vs. Specific Concrete Inputs**:
   - Broad, abstract umbrella terms are tagged as `O`:
     - `သီးနှံ` (crop), `အပင်` (plant), `ဆေး` (chemical), `ပိုးဆေး` (pesticide), `မှိုဆေး` (fungicide), `မြေဩဇာ` (fertilizer).
   - Tag ONLY when a concrete, specific product or input is named:
     - Specific Fertilizer: `ယူရီးယား@FERT|`, `ပုလဲ@FERT|`, `ဒီအေပီ@FERT|`, `နွားချေး@FERT|`
     - Specific Insecticide: `ဆိုက်ပါမီသရင်@PESTI|`, `အဗာမက်တင်@PESTI|`, `တမာဆီ@PESTI|`
     - Specific Fungicide: `မန်ကိုဇက်@FUNG|`, `ဟက်ဇာကိုနာဇိုး@FUNG|`, `ကာဘင်ဒါဇင်@FUNG|`
     - Specific Herbicide: `ဂလိုင်ဖိုဆိတ်@HERB|`, `ပါရာကွက်@HERB|`, `ပင်ဒီမီသလင်@HERB|`

2. **The Copper (`ကော့ပါး`) Rule**:
   - Used in disease control or spray context $\rightarrow$ Tag as `FUNG` (Copper fungicide).
   - Used in micronutrient / plant nutrition context $\rightarrow$ Tag as `NUT` (Copper element).

3. **Pathogen (`PATH`) vs. Disease (`DIS`)**:
   - Causal biological organism (fungus, bacterium, virus) $\rightarrow$ `PATH` (`မှို@PATH|`, `ဘက်တီးရီးယား@PATH|`)
   - Clinical disease condition $\rightarrow$ `DIS` (`မှိုရောဂါ@DIS|`, `ရွက်ပြောက်ရောဂါ@DIS|`, `ပင်ညှိုးရောဂါ@DIS|`)

4. **Activity (`FARM_OP`) vs. Implement (`EQUIP`)**:
   - Farming operation or task $\rightarrow$ `FARM_OP` (`ဆေးဖျန်း@FARM_OP|`, `ရေသွင်း@FARM_OP|`)
   - Physical machine, receptacle, or tool $\rightarrow$ `EQUIP` (`ဆေးဖျန်းပုံး@EQUIP|`, `ထွန်စက်@EQUIP|`)

5. **Point in Time (`TIME`) vs. Duration (`PERIOD`)**:
   - Fixed point on calendar or clock $\rightarrow$ `TIME` (`ဇန်နဝါရီ@TIME|`, `မနက်@TIME|`)
   - Elapsed duration, interval, or crop age $\rightarrow$ `PERIOD` (`၅ရက်ခြား@PERIOD|`, `၂၅ရက်သား@PERIOD|`)

6. **Weather (`WEATHER`) vs. Abiotic Crop Stress (`ABIOD`)**:
   - Atmospheric climate state $\rightarrow$ `WEATHER` (`မိုးရွာ@WEATHER|`, `အစိုဓာတ်@WEATHER|`)
   - Crop physiological stress or natural hazard $\rightarrow$ `ABIOD` (`မိုးခေါင်@ABIOD|`, `ရေဝပ်@ABIOD|`)

---

### Part III: Programmatic Quality Gate Specification (`agri-ner validate`)

#### 1. Syntactic & Structural Contract Checks
- `[CHECK 1.1] EMPTY_LINE`: Immediate rejection. No blank lines permitted.
- `[CHECK 1.2] SPACE_FOUND`: Line contains any whitespace (`\u0020`, `\t`, `\u200B`). Tagged tokens must be delimited strictly by `@` and `|`.
- `[CHECK 1.3] DOUBLED_AT`: Rejects lines containing `@@` (catches search-and-replace corruptions).
- `[CHECK 1.4] MISSING_FINAL_PIPE`: Every line must terminate with a closing `|`.
- `[CHECK 1.5] PARSE_ERROR`: Rejects malformed token structures (missing `@`, empty text, empty tag).

#### 2. Dataset Viability & Quality Thresholds
- `[CHECK 2.1] ALL_O_LINE`: Rejects lines where every span is `O` (prevents entity dilution).
- `[CHECK 2.2] NOT_VIABLE: PURE MEASUREMENT FRAGMENT`: Rejects lines containing only `QTY`, `COUNT`, or `DIST` without any agricultural subject.
- `[CHECK 2.3] NOT_VIABLE: SHORT FRAGMENT THRESHOLD`: Rejects lines with text length $<35$ characters and fewer than 3 non-O entities.

#### 3. Tag & Span Normalization Checks
- `[CHECK 3.1] UNKNOWN_TAG`: Validates tag against approved 36-tag taxonomy. Rejects typos (e.g. `PESTT`, `FERTI`).
- `[CHECK 3.2] CONSECUTIVE_O`: Adjacent `O` spans must be merged into a single segment (`စား@O|သည်@O|` $\rightarrow$ `စားသည်@O|`).

#### 4. Morphological Integrity & Leakage Checks
- `[CHECK 4.1] POSSIBLE_SUFFIX_IN_ENTITY`: Rejects non-O spans ending in plural affixes `တွေ` or `များ`.
- `[CHECK 4.2] CROP_PART_PREFIX_IN_ENTITY`: Rejects `CROP_PART` spans beginning with past-action prefixes (e.g., `ပြီး`).

#### 5. Vocabulary & Domain Heuristic Checks
- `[CHECK 5.1] GENERIC_CATEGORY_TAGGED`: Rejects generic umbrella terms (`မြေဩဇာ`, `ဓာတ်မြေဩဇာ`, `ပိုးသတ်ဆေး`, `မှိုဆေး`, `ဆေး`, `စိုက်ခင်း`, `တောင်သူ`) tagged as entities; enforces `O`.
- `[CHECK 5.2] GENERIC_CROP_CATEGORY_TAGGED`: Rejects abstract crop umbrellas (`သီးနှံ`, `အပင်`) tagged as `CROP`; enforces `O`.
- `[CHECK 5.3] FALSE_CROP_PART_TAGGED`: Rejects whole plants or stubble residue (`ပင်ကြွင်းပင်ကျန်`, `ရိုးပြတ်`) tagged as `CROP_PART`; enforces `O`.
- `[CHECK 5.4] GENERIC_FARM_OP_TAGGED`: Rejects generic helper verbs (`ပြုလုပ်`, `အသုံးပြု`, `ဆောင်ရွက်`) tagged as `FARM_OP`.
- `[CHECK 5.5] GENERIC_LOC_TAGGED`: Rejects generic agricultural land descriptors (`စိုက်ခင်း`, `လယ်ကွင်း`) tagged as `LOC`.

#### 6. Measurement & Numerical Integrity Checks
- `[CHECK 6.1] TEMP_WITHOUT_NUMBER`: Rejects `TEMP` spans lacking digits or unquantified `အပူချိန်` (enforces `WEATHER` for generic temp; `TEMP` requires numeric degrees).
- `[CHECK 6.2] PERIOD_WITHOUT_QUANTIFIER`: Rejects `PERIOD` spans lacking quantified duration units (`ရက်`, `လ`, `ပတ်`).
- `[CHECK 6.3] ACRE_WRONG_TAG / ACRE_IN_O`: Enforces land area in acres (`ဧက`) to be tagged as `DIST`.

#### 7. Adjacency & Override Checks
- `[CHECK 7.1] SPLIT_METHOD_ENTITY`: Unifies split irrigation methods (`ရေသွင်းစနစ်@METHOD|`).
- `[CHECK 7.2] SPLIT_CROP_ENTITY`: Unifies split crop varieties (e.g., `ရွှေဖရုံ@CROP|`).
- `[CHECK 7.3] KNOWN_TERM_WRONG_TAG`: Enforces corpus-wide canonical overrides:
  - `အစိုဓာတ်` $\rightarrow$ `WEATHER`
  - `စိုထိုင်းဆ` $\rightarrow$ `HUM`
  - `မိုးခေါင်` $\rightarrow$ `ABIOD`
  - `ရေဝပ်` $\rightarrow$ `ABIOD`
