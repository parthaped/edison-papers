# Error Analysis Report

## Outlier Documents

The following documents are excluded from aggregate metrics due to
ground truth / image content mismatch:

- **fp0512** (doctr): CER=14.7715, GT=267 chars, Pred=4212 chars
- **PM890910B-1** (doctr): CER=3.427, GT=267 chars, Pred=1177 chars

**Root cause**: fp0512 and PM890910B-1 images contain French newspaper
text surrounding a short English note. VLMs correctly transcribe the full
visible text, but ground truth only covers the English portion.

## Failed Transcriptions

## High-Error Documents (CER > 0.8)

**doctr** (3 docs):
  - D8959ADX: CER=0.986 [typed, long_document]
  - et0976: CER=0.898 [handwriting, marginal_note, crossout, insertion]
  - eq0460: CER=0.880 [handwriting, typed, crossout]

**mistral-small-3.2** (2 docs):
  - D8959ADX: CER=6.111 [typed, long_document]
  - ej0561: CER=1.089 [handwriting, marginal_note, crossout]

## Best Performing Documents (CER < 0.1)

**qwen3.6-27b** (9 docs):
  - D8818AAJ: CER=0.027 [typed, faded, insertion, long_document]
  - D8959ADX: CER=0.031 [typed, long_document]
  - ew0305: CER=0.035 [handwriting, typed, marginal_note]
  - LB029076: CER=0.037 [typed, faded]
  - xx0093: CER=0.057 [handwriting, marginal_note, long_document]
  - LB028810: CER=0.072 [handwriting, long_document]
  - ej0428: CER=0.073 [handwriting, marginal_note, crossout]
  - es0321: CER=0.081 [handwriting, typed, marginal_note, long_document]
  - D8818ACE: CER=0.085 [typed, marginal_note]

**qwen3.6-flash** (9 docs):
  - D8818AAJ: CER=0.022 [typed, faded, insertion, long_document]
  - LB029076: CER=0.035 [typed, faded]
  - ew0305: CER=0.036 [handwriting, typed, marginal_note]
  - ej0428: CER=0.057 [handwriting, marginal_note, crossout]
  - LB028810: CER=0.072 [handwriting, long_document]
  - D8959ADX: CER=0.076 [typed, long_document]
  - es0321: CER=0.077 [handwriting, typed, marginal_note, long_document]
  - LB025117: CER=0.080 [handwriting, long_document]
  - D8818ACE: CER=0.087 [typed, marginal_note]

**llama-4-scout** (6 docs):
  - ew0305: CER=0.054 [handwriting, typed, marginal_note]
  - LB029076: CER=0.060 [typed, faded]
  - xx0093: CER=0.075 [handwriting, marginal_note, long_document]
  - D8818ACE: CER=0.090 [typed, marginal_note]
  - D8959ADX: CER=0.092 [typed, long_document]
  - es0321: CER=0.097 [handwriting, typed, marginal_note, long_document]

**mistral-small-3.2** (8 docs):
  - LB029076: CER=0.036 [typed, faded]
  - ej0428: CER=0.038 [handwriting, marginal_note, crossout]
  - ew0305: CER=0.042 [handwriting, typed, marginal_note]
  - D8818AAJ: CER=0.051 [typed, faded, insertion, long_document]
  - xx0093: CER=0.057 [handwriting, marginal_note, long_document]
  - es0321: CER=0.067 [handwriting, typed, marginal_note, long_document]
  - LB028810: CER=0.072 [handwriting, long_document]
  - D8818ACE: CER=0.079 [typed, marginal_note]

**paddleocr-vl** (5 docs):
  - ew0305: CER=0.035 [handwriting, typed, marginal_note]
  - es0321: CER=0.066 [handwriting, typed, marginal_note, long_document]
  - D8907AAX: CER=0.071 [handwriting, typed, marginal_note]
  - xx0093: CER=0.091 [handwriting, marginal_note, long_document]
  - D8818AAJ: CER=0.097 [typed, faded, insertion, long_document]

**hybrid-doctr-qwen** (10 docs):
  - D8818AAJ: CER=0.017 [typed, faded, insertion, long_document]
  - D8959ADX: CER=0.032 [typed, long_document]
  - ew0305: CER=0.034 [handwriting, typed, marginal_note]
  - LB029076: CER=0.036 [typed, faded]
  - ej0428: CER=0.072 [handwriting, marginal_note, crossout]
  - LB028810: CER=0.076 [handwriting, long_document]
  - es0321: CER=0.083 [handwriting, typed, marginal_note, long_document]
  - LB025117: CER=0.086 [handwriting, long_document]
  - xx0093: CER=0.086 [handwriting, marginal_note, long_document]
  - D8818ACE: CER=0.088 [typed, marginal_note]

**hybrid-paddle-qwen** (11 docs):
  - ew0305: CER=0.024 [handwriting, typed, marginal_note]
  - D8818AAJ: CER=0.029 [typed, faded, insertion, long_document]
  - LB029076: CER=0.031 [typed, faded]
  - D8959ADX: CER=0.033 [typed, long_document]
  - D8907AAX: CER=0.050 [handwriting, typed, marginal_note]
  - ej0428: CER=0.052 [handwriting, marginal_note, crossout]
  - xx0093: CER=0.058 [handwriting, marginal_note, long_document]
  - es0321: CER=0.064 [handwriting, typed, marginal_note, long_document]
  - LB028810: CER=0.069 [handwriting, long_document]
  - LB025117: CER=0.080 [handwriting, long_document]
  - D8818ACE: CER=0.090 [typed, marginal_note]

## Challenge-Specific Observations

### Handwriting

- doctr: avg CER=0.526 (n=22)
- qwen3.6-27b: avg CER=0.249 (n=22)
- qwen3.6-flash: avg CER=0.268 (n=22)
- llama-4-scout: avg CER=0.258 (n=22)
- mistral-small-3.2: avg CER=0.248 (n=22)
- paddleocr-vl: avg CER=0.269 (n=22)
- hybrid-doctr-qwen: avg CER=0.253 (n=22)
- hybrid-paddle-qwen: avg CER=0.226 (n=22)

### Typed

- doctr: avg CER=0.431 (n=17)
- qwen3.6-27b: avg CER=0.186 (n=17)
- qwen3.6-flash: avg CER=0.207 (n=17)
- llama-4-scout: avg CER=0.199 (n=17)
- mistral-small-3.2: avg CER=0.516 (n=17)
- paddleocr-vl: avg CER=0.211 (n=17)
- hybrid-doctr-qwen: avg CER=0.190 (n=17)
- hybrid-paddle-qwen: avg CER=0.162 (n=17)

### Marginal Note

- doctr: avg CER=0.490 (n=12)
- qwen3.6-27b: avg CER=0.238 (n=12)
- qwen3.6-flash: avg CER=0.248 (n=12)
- llama-4-scout: avg CER=0.206 (n=12)
- mistral-small-3.2: avg CER=0.256 (n=12)
- paddleocr-vl: avg CER=0.237 (n=12)
- hybrid-doctr-qwen: avg CER=0.238 (n=12)
- hybrid-paddle-qwen: avg CER=0.202 (n=12)

### Faded

- doctr: avg CER=0.371 (n=5)
- qwen3.6-27b: avg CER=0.113 (n=5)
- qwen3.6-flash: avg CER=0.120 (n=5)
- llama-4-scout: avg CER=0.190 (n=5)
- mistral-small-3.2: avg CER=0.132 (n=5)
- paddleocr-vl: avg CER=0.190 (n=5)
- hybrid-doctr-qwen: avg CER=0.110 (n=5)
- hybrid-paddle-qwen: avg CER=0.118 (n=5)

### Crossout

- doctr: avg CER=0.688 (n=6)
- qwen3.6-27b: avg CER=0.321 (n=6)
- qwen3.6-flash: avg CER=0.340 (n=6)
- llama-4-scout: avg CER=0.332 (n=6)
- mistral-small-3.2: avg CER=0.362 (n=6)
- paddleocr-vl: avg CER=0.300 (n=6)
- hybrid-doctr-qwen: avg CER=0.332 (n=6)
- hybrid-paddle-qwen: avg CER=0.305 (n=6)

### Insertion

- doctr: avg CER=0.543 (n=5)
- qwen3.6-27b: avg CER=0.269 (n=5)
- qwen3.6-flash: avg CER=0.295 (n=5)
- llama-4-scout: avg CER=0.225 (n=5)
- mistral-small-3.2: avg CER=0.217 (n=5)
- paddleocr-vl: avg CER=0.279 (n=5)
- hybrid-doctr-qwen: avg CER=0.249 (n=5)
- hybrid-paddle-qwen: avg CER=0.197 (n=5)

### Long Document

- doctr: avg CER=0.609 (n=6)
- qwen3.6-27b: avg CER=0.062 (n=6)
- qwen3.6-flash: avg CER=0.082 (n=6)
- llama-4-scout: avg CER=0.141 (n=6)
- mistral-small-3.2: avg CER=1.079 (n=6)
- paddleocr-vl: avg CER=0.113 (n=6)
- hybrid-doctr-qwen: avg CER=0.063 (n=6)
- hybrid-paddle-qwen: avg CER=0.055 (n=6)
