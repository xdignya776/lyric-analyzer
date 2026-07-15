# Lyric Sentiment Analyzer

Analyze song lyrics for emotional impact using three academic-grade sentiment lexicons. Answers: *is this song nourishing or toxic for your mind?*

## How it works

Fetches lyrics from Genius, then scores them across **three independent tools** (per PLOS One recommendation to avoid single-lexicon bias):

| Tool | What it measures |
|---|---|
| **VADER** (nltk) | Context-aware sentiment — handles slang, negation, intensity |
| **AFINN** | Intensity-weighted scoring (-5 to +5 per word) |
| **NRC Emotion Lexicon** | 8 emotion dimensions: anger, fear, sadness, disgust, joy, trust, anticipation, surprise |

Plus structural metrics: self-reference ratio, temporal focus, vocabulary uniqueness, dark/light word ratio.

The final verdict (GOOD / BAD / MIXED) comes with a **confidence level**:
- **HIGH** — all 3 lexicons agree
- **MEDIUM** — 2 of 3 agree
- **LOW** — disagreement flagged (likely mixed emotions or non-English lyrics)

## Files

| File | Description |
|---|---|
| `analyzer_v2.py` | Scientific version with multi-lexicon fusion (recommended) |
| `analyzer.py` | Simple VADER-only version |
| `debug_analyzer.py` | Per-line breakdown for deep inspection |

## Usage

```bash
pip install nltk requests beautifulsoup4 lxml afinn nrclex
python analyzer_v2.py "Song Title" "Artist"
```

### Examples

```bash
python analyzer_v2.py "Not Like Us" "Kendrick Lamar"
# BAD (HIGH confidence) — anger 15, fear 8, disgust 6

python analyzer_v2.py "End of the World" "Miley Cyrus"
# GOOD (HIGH confidence) — anticipation 4, joy 2, trust 2

python analyzer_v2.py "luther" "Kendrick Lamar"
# MIXED (LOW confidence) — VADER says good, NRC says bad (dark imagery)
```

## Requirements

- Python 3.8+
- `nltk`, `requests`, `beautifulsoup4`, `lxml`, `afinn`, `nrclex`

## Why this exists

Quoting the 2025 meta-analysis: song lyrics have **medium effects on cognition/behavior** and **high effects on emotion**. What you hear shapes your internal state. This tool is a consciousness check — not censorship, but awareness.
