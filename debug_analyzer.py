import re, requests
from bs4 import BeautifulSoup
from nltk.sentiment.vader import SentimentIntensityAnalyzer

DARK = {'kill','death','hate','blood','fear','pain','destroy','evil','hell','demon','dark','suffer','cry','rage','vengeance','die','dead','murder','gun','violence','toxic','poison','hateful','despair','hopeless','broken','damage','curse','sin','lies','liar','selfish','greed','lust','wrath','envy','betray','abuse','drown','bleed','burn','grave','monster','devil','satan','damn','stupid','ugly','worthless','useless','nothing','suicide','waste','empty','hollow','cold','shadow','nightmare','scream','revenge','prey','war','enemy','trap','slavery','oppress','depression','anxiety','trauma','addict'}
LIGHT = {'love','hope','peace','joy','light','dream','free','rise','strong','faith','together','forgive','grow','grace','smile','happy','bless','kind','gentle','brave','courage','shine','bright','beautiful','wonder','amazing','grateful','thankful','believe','trust','honest','truth','pure','sacred','divine','heaven','angel','paradise','bliss','harmony','unite','embrace','cherish','treasure','golden','dance','sing','laugh','celebrate','victory','triumph','power','passion','fire','heart','soul','forever','eternal','infinity','protect','shelter','warm','safe','heal','mend','rise','inspire','lift','elevate','glow'}
H = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

r = requests.get('https://genius.com/api/search/multi?per_page=1&q=Kendrick+Lamar+Not+Like+Us', headers=H)
url = r.json()['response']['sections'][0]['hits'][0]['result']['url']
soup = BeautifulSoup(requests.get(url, headers=H).text, 'lxml')
full = ''
for d in soup.select('[class*="Lyrics__Container"]'):
    t = d.get_text('\n')
    if t.strip(): full = t; break

sia = SentimentIntensityAnalyzer()
print("=== PER-LINE BREAKDOWN ===")
print(f"{'Line':<60} {'Comp':<7} {'Dark':<6} {'Light'}")
print("-" * 85)
for line in full.split('\n'):
    raw = re.sub(r'[^\x20-\x7E]', '', line).strip()
    if not raw or raw.startswith('['): continue
    clean = re.sub(r'\[.*?\]', '', raw).strip()
    if len(clean.split()) < 2: continue
    s = sia.polarity_scores(clean)
    w = clean.lower().split()
    dk = sum(1 for x in w if x in DARK)
    lt = sum(1 for x in w if x in LIGHT)
    print(f'{clean[:57]:<60} {s["compound"]:<7.2f} {dk:<6} {lt}')

lyrics = re.sub(r'\[.*?\]', '', full)
lyrics = re.sub(r'[^\w\s\']', ' ', lyrics)
lyrics = re.sub(r'\s+', ' ', lyrics).strip()
words = lyrics.lower().split()

print("\n=== DARK WORDS FOUND ===")
for w, c in sorted([(w, words.count(w)) for w in set(words) if w in DARK], key=lambda x: -x[1]):
    print(f'  "{w}" x{c}')
print("\n=== LIGHT WORDS FOUND ===")
for w, c in sorted([(w, words.count(w)) for w in set(words) if w in LIGHT], key=lambda x: -x[1]):
    print(f'  "{w}" x{c}')

s = sia.polarity_scores(lyrics)
print(f"\n=== FINAL ===")
print(f"VADER: neg={s['neg']:.2f} neu={s['neu']:.2f} pos={s['pos']:.2f} compound={s['compound']:.2f}")
print(f"Dark hits: {sum(1 for w in words if w in DARK)}  Light hits: {sum(1 for w in words if w in LIGHT)}")
