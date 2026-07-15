import re
import sys
import time
import requests
from bs4 import BeautifulSoup
from nltk.sentiment.vader import SentimentIntensityAnalyzer

DARK_WORDS = {
    "kill", "death", "hate", "blood", "fear", "pain", "destroy", "evil",
    "hell", "demon", "dark", "suffer", "cry", "rage", "vengeance",
    "die", "dead", "murder", "gun", "violence", "toxic", "poison", "hateful",
    "despair", "hopeless", "broken", "damage", "curse", "sin", "lies", "liar",
    "selfish", "greed", "lust", "wrath", "envy", "betray", "abuse", "drown",
    "bleed", "burn", "grave", "monster", "devil", "satan",
    "damn", "stupid", "ugly", "worthless", "useless", "nothing",
    "suicide", "waste", "empty", "hollow",
    "cold", "shadow", "nightmare", "scream", "revenge",
    "prey", "war", "enemy", "trap", "slavery", "oppress",
    "depression", "anxiety", "trauma", "abuse", "addict"
}

LIGHT_WORDS = {
    "love", "hope", "peace", "joy", "light", "dream", "free", "rise",
    "strong", "faith", "together", "forgive", "grow", "grace", "smile",
    "happy", "bless", "kind", "gentle", "brave", "courage", "shine",
    "bright", "beautiful", "wonder", "amazing", "grateful", "thankful",
    "believe", "trust", "honest", "truth", "pure", "sacred", "divine",
    "heaven", "angel", "paradise", "bliss", "harmony", "unite", "embrace",
    "cherish", "treasure", "golden", "dance", "sing", "laugh", "celebrate",
    "victory", "triumph", "power", "passion", "fire", "heart", "soul",
    "forever", "eternal", "infinity", "protect", "shelter", "warm", "safe",
    "heal", "mend", "rise", "inspire", "lift", "elevate", "glow"
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
}

def fetch_lyrics_genius(song, artist):
    query = f"{artist} {song}" if artist else song
    search_url = f"https://genius.com/api/search/multi?per_page=1&q={requests.utils.quote(query)}"
    try:
        resp = requests.get(search_url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        hits = data.get("response", {}).get("sections", [])
        for section in hits:
            for hit in section.get("hits", []):
                result = hit.get("result", {})
                url = result.get("url")
                if url:
                    lyrics = scrape_lyrics_page(url)
                    if lyrics:
                        return lyrics
    except Exception as e:
        print(f"[!] Genius search failed: {e}")
    return None

def scrape_lyrics_page(url):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        for div in soup.select('[class*="Lyrics__Container"]'):
            text = div.get_text("\n")
            if text.strip():
                return clean_lyrics(text)
        for div in soup.select('[class*="lyrics"]'):
            text = div.get_text("\n")
            if text.strip():
                return clean_lyrics(text)
    except Exception as e:
        print(f"[!] Lyrics scrape failed: {e}")
    return None

def clean_lyrics(text):
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"[^\w\s\']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def analyze_sentiment(text):
    sia = SentimentIntensityAnalyzer()
    scores = sia.polarity_scores(text)
    words = text.lower().split()
    dark_count = sum(1 for w in words if w in DARK_WORDS)
    light_count = sum(1 for w in words if w in LIGHT_WORDS)
    return scores, dark_count, light_count

def get_verdict(compound, dark_count, light_count):
    total = dark_count + light_count
    dark_ratio = dark_count / total if total > 0 else 0.5
    light_ratio = light_count / total if total > 0 else 0.5
    if compound >= 0.3:
        if total >= 5 and dark_ratio > 0.7:
            label = "MIXED"
            reason = "Positive tone but heavy dark imagery - mixed impact"
        else:
            label = "GOOD"
            reason = "Positive sentiment - lifts the mind and spirit"
    elif compound <= -0.2:
        if total >= 5 and light_ratio > 0.7:
            label = "MIXED"
            reason = "Negative tone but with some redeeming light elements"
        else:
            label = "BAD"
            reason = "Negative sentiment - feeds despair, anger, or fear"
    else:
        if total >= 5 and dark_ratio > 0.7:
            label = "BAD"
            reason = "Neutral tone but heavily dark word choice - subtly toxic"
        elif total >= 5 and light_ratio > 0.7:
            label = "GOOD"
            reason = "Neutral tone but positive word choices - subtly uplifting"
        else:
            label = "MIXED"
            reason = "Neutral or balanced - neither harmful nor nourishing"
    return label, reason

def main(song, artist=None):
    print(f"\nSearching: {artist + ' - ' if artist else ''}{song}")
    lyrics = fetch_lyrics_genius(song, artist)
    if not lyrics:
        print("[!] Could not fetch lyrics.")
        return

    lyrics_clean = re.sub(r'[^\x00-\x7F]+', ' ', lyrics)
    print(f"\n--- Lyrics ({len(lyrics.split())} words) ---\n")
    print(lyrics_clean[:600] + ("..." if len(lyrics) > 600 else ""))
    print("\n" + "-" * 40)

    scores, dark_count, light_count = analyze_sentiment(lyrics)
    verdict_label, verdict_reason = get_verdict(scores["compound"], dark_count, light_count)

    print(f"\nVADER scores: neg={scores['neg']:.2f}  neu={scores['neu']:.2f}  pos={scores['pos']:.2f}")
    print(f"Compound: {scores['compound']:.2f}")
    print(f"Dark word hits: {dark_count}   Light word hits: {light_count}")
    print(f"\n=== VERDICT: {verdict_label} ===")
    print(f">> {verdict_reason}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyzer.py \"Song Title\" [\"Artist Name\"]")
        sys.exit(1)
    song = sys.argv[1]
    artist = sys.argv[2] if len(sys.argv) > 2 else None
    main(song, artist)
