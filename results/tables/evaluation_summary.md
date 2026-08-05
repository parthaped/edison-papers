# Benchmark Evaluation Summary

*Outlier documents (fp0512, PM890910B-1) excluded from all averages.*

## Overall Results

| Method | Type | Docs | Avg CER | Avg WER | Best (CER) | Worst (CER) | Total Cost | Prompt Tokens | Completion Tokens |
|--------|------|------|---------|---------|------------|-------------|------------|---------------|-------------------|
| doctr | OCR | 26 | 0.5162 | 0.8233 | ew0305 (0.121) | D8959ADX (0.986) | local | - | - |
| qwen3.6-27b | VLM | 26 | 0.2179 | 0.2757 | D8818AAJ (0.027) | eq0449 (0.668) | $0.5791 | 47,923 | 207,565 |
| qwen3.6-flash | VLM | 26 | 0.2349 | 0.2988 | D8818AAJ (0.022) | eq0449 (0.701) | $0.1792 | 47,898 | 151,330 |
| llama-4-scout | VLM | 26 | 0.2335 | 0.3236 | ew0305 (0.054) | eq0449 (0.692) | $0.0141 | 86,205 | 9,639 |
| mistral-small-3.2 | VLM | 26 | 0.4516 | 0.5031 | LB029076 (0.036) | D8959ADX (6.111) | $0.0089 | 61,389 | 13,789 |
| paddleocr-vl | OCR-VL | 26 | 0.2440 | 0.3196 | ew0305 (0.035) | eq0449 (0.716) | local | - | - |
| hybrid-doctr-qwen | Hybrid | 26 | 0.2203 | 0.2784 | D8818AAJ (0.017) | eq0449 (0.704) | $0.2331 | 57,065 | 80,702 |
| hybrid-paddle-qwen | Hybrid | 26 | 0.1980 | 0.2607 | ew0305 (0.024) | eq0449 (0.695) | $0.1984 | 51,354 | 66,640 |

## Results by Challenge Type

| Challenge | doctr CER | qwen3.6-27b CER | qwen3.6-flash CER | llama-4-scout CER | mistral-small-3.2 CER | paddleocr-vl CER | hybrid-doctr-qwen CER | hybrid-paddle-qwen CER |
|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| handwriting | 0.526 (n=22) | 0.249 (n=22) | 0.268 (n=22) | 0.258 (n=22) | 0.248 (n=22) | 0.269 (n=22) | 0.253 (n=22) | 0.226 (n=22) |
| typed | 0.431 (n=17) | 0.186 (n=17) | 0.207 (n=17) | 0.199 (n=17) | 0.516 (n=17) | 0.210 (n=17) | 0.190 (n=17) | 0.162 (n=17) |
| marginal_note | 0.490 (n=12) | 0.238 (n=12) | 0.248 (n=12) | 0.206 (n=12) | 0.256 (n=12) | 0.237 (n=12) | 0.238 (n=12) | 0.202 (n=12) |
| faded | 0.371 (n=5) | 0.113 (n=5) | 0.120 (n=5) | 0.190 (n=5) | 0.132 (n=5) | 0.190 (n=5) | 0.110 (n=5) | 0.118 (n=5) |
| crossout | 0.688 (n=6) | 0.321 (n=6) | 0.340 (n=6) | 0.332 (n=6) | 0.362 (n=6) | 0.300 (n=6) | 0.332 (n=6) | 0.305 (n=6) |
| insertion | 0.543 (n=5) | 0.269 (n=5) | 0.295 (n=5) | 0.225 (n=5) | 0.217 (n=5) | 0.279 (n=5) | 0.249 (n=5) | 0.197 (n=5) |
| long_document | 0.609 (n=6) | 0.061 (n=6) | 0.082 (n=6) | 0.141 (n=6) | 1.079 (n=6) | 0.114 (n=6) | 0.063 (n=6) | 0.055 (n=6) |

## Key Findings

1. **Best overall method**: hybrid-paddle-qwen (CER=0.1980)
2. **Best for handwriting**: hybrid-paddle-qwen (CER=0.2258)
3. **Best for typed text**: hybrid-paddle-qwen (CER=0.1616)
4. **Best for faded documents**: hybrid-doctr-qwen (CER=0.1100)
5. **docTR (local OCR)** is fast but struggles with handwriting and layout
6. **Hybrid (docTR + VLM)** does not consistently outperform standalone VLM
