import re, sys, requests
from bs4 import BeautifulSoup
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from afinn import Afinn
from nrclex import NRCLex

HEADERS = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
SELF_WORDS = {'i','me','my','mine','myself'}
WE_WORDS = {'we','us','our','ours','ourselves'}
PAST_WORDS = {'was','were','had','did','been','used','went','got','made','took','said','told','saw','felt','knew','thought','remember','forgot','lost','left','came','gave','put','ran','sat','stood','began','broke','built','caught','chose','drove','ate','fell','grew','hid','held','kept','led','met','paid','quit','read','rode','rang','rose','sang','sank','slept','spoke','spent','struck','swore','swam','tore','threw','woke','wore','won','wound','wrote'}
FUTURE_WORDS = {'will','gonna','going','shall',"won't","ain't",'gotta','wanna','gimme',"let's",'future','soon','tomorrow','someday','ahead','coming','next','eventually','ultimately','plan','expect','hope','wish'}
DARK_SET = {'kill','death','hate','blood','fear','pain','destroy','evil','hell','demon','dark','suffer','cry','rage','vengeance','die','dead','murder','gun','violence','toxic','poison','despair','hopeless','broken','damage','curse','sin','lies','liar','selfish','greed','lust','wrath','envy','betray','abuse','drown','bleed','burn','grave','monster','devil','satan','damn','stupid','ugly','worthless','useless','nothing','suicide','waste','empty','hollow','cold','shadow','nightmare','scream','revenge','prey','war','enemy','trap','depression','anxiety','trauma','addict','shoot','prison','chains','slave','oppress'}
LIGHT_SET = {'love','hope','peace','joy','light','dream','free','rise','strong','faith','together','forgive','grow','grace','smile','happy','bless','kind','gentle','brave','courage','shine','bright','beautiful','wonder','amazing','grateful','thankful','believe','trust','honest','truth','pure','sacred','divine','heaven','angel','paradise','bliss','harmony','unite','embrace','cherish','treasure','golden','dance','sing','laugh','celebrate','victory','triumph','power','passion','fire','heart','soul','forever','eternal','infinity','protect','shelter','warm','safe','heal','mend','rise','inspire','lift','elevate','glow'}

def fetch_lyrics(song, artist):
    query = f"{artist} {song}" if artist else song
    url = f"https://genius.com/api/search/multi?per_page=1&q={requests.utils.quote(query)}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=10)
        for hit in r.json()['response']['sections'][0]['hits']:
            url2 = hit['result']['url']
            r2 = requests.get(url2, headers=HEADERS, timeout=10)
            soup = BeautifulSoup(r2.text, 'lxml')
            for div in soup.select('[class*="Lyrics__Container"]'):
                t = div.get_text('\n').strip()
                if t: return t
    except: pass
    return None

def clean_lyrics(text):
    t = re.sub(r'\[.*?\]', '', text)
    t = re.sub(r'[^\w\s\']', ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

def bar(val, mx=10, w=12):
    fill = min(int((val / mx) * w) if mx else 0, w)
    return '#' * fill + '.' * (w - fill)

def structural_metrics(words):
    lower = [w.lower() for w in words]
    t = len(lower)
    if t == 0: return {}
    sc = sum(1 for w in lower if w in SELF_WORDS)
    wc = sum(1 for w in lower if w in WE_WORDS)
    pc = sum(1 for w in lower if w in PAST_WORDS)
    fc = sum(1 for w in lower if w in FUTURE_WORDS)
    return {'self_ref': round(sc / (wc + 1), 2), 'self_ct': sc, 'we_ct': wc, 'past_ct': pc, 'future_ct': fc, 'temporal': 'past' if pc > fc else 'future' if fc > pc else 'balanced', 'unique_ratio': round(len(set(lower)) / t, 2), 'total': t}

def main(song, artist=None):
    out = []
    def o(s=""): out.append(str(s) if isinstance(s, str) else str(s))
    o("\n=== LYRIC SENTIMENT ANALYSIS v2 ===")
    o(f"{artist + ' - ' if artist else ''}{song}")
    o("=" * 50)

    lyrics = fetch_lyrics(song, artist)
    if not lyrics:
        o("[!] Could not fetch lyrics.")
        print("\n".join(out))
        return
    cleaned = clean_lyrics(lyrics)
    words = cleaned.split()
    o(f"\n--- Lyrics ({len(words)} words) ---")
    o(cleaned[:500].encode('ascii',errors='replace').decode('ascii') + ("..." if len(cleaned) > 500 else ""))

    sia = SentimentIntensityAnalyzer()
    vader = sia.polarity_scores(cleaned)
    vc = vader['compound']

    afinn = Afinn()
    af_raw = afinn.score(cleaned)
    af_norm = round(af_raw / max(len(words),1) * 100, 2)

    nrc = NRCLex()
    nrc.load_raw_text(cleaned)
    emotions = nrc.raw_emotion_scores
    emo_pos = sum(emotions.get(e,0) for e in ['joy','trust','anticipation','surprise'])
    emo_neg = sum(emotions.get(e,0) for e in ['anger','fear','sadness','disgust'])
    emo_net = emo_pos - emo_neg

    struct = structural_metrics(words)

    vv = 'good' if vc >= 0.2 else 'bad' if vc <= -0.2 else 'mixed'
    av = 'good' if af_norm >= 3 else 'bad' if af_norm <= -3 else 'mixed'
    nv = 'good' if emo_net >= 2 else 'bad' if emo_net <= -2 else 'mixed'
    verdicts = [vv, av, nv]
    gd = verdicts.count('good')
    bd = verdicts.count('bad')

    if gd >= 2:
        label = 'GOOD'; conf = 'high' if gd == 3 else 'medium'
    elif bd >= 2:
        label = 'BAD'; conf = 'high' if bd == 3 else 'medium'
    else:
        label = 'MIXED'; conf = 'low'

    o("\n" + "-" * 50)
    o("\n--- Sentiment ---")
    o(f"  VADER compound:  {vc:>+7.2f}  ({vv})")
    o(f"  AFINN raw:       {af_raw:>+7}  norm: {af_norm:>+7.2f}  ({av})")
    o(f"  Net emotion:     {emo_net:>+7}  ({nv})")

    o("\n--- Emotion Profile (NRC) ---")
    for e in ['anger','fear','sadness','disgust','joy','trust','anticipation','surprise']:
        v = emotions.get(e,0)
        o(f"  {e:>12}: {bar(v, max(list(emotions.values())+[0])*1.2, 12)} {v}")

    o("\n--- Structural Metrics ---")
    o(f"  Self-reference:  {struct['self_ct']}x I/me/my vs {struct['we_ct']}x we/us  (ratio: {struct['self_ref']})")
    o(f"  Temporal focus:  past={struct['past_ct']}  future={struct['future_ct']}  ({struct['temporal']})")
    o(f"  Vocabulary:      {struct['unique_ratio']:.0%} unique words ({struct['total']} total)")

    lower_set = set(w.lower() for w in words)
    dk = sum(1 for w in lower_set if w in DARK_SET)
    lt = sum(1 for w in lower_set if w in LIGHT_SET)
    o(f"  Dark/light words: {dk} dark vs {lt} light")

    o("\n--- Anomaly Detection ---")
    if vv != av and vv != nv and av != nv:
        o("  [CAUTION] All three lexicons disagree - verdict unreliable")
    elif vv != nv:
        o("  [NOTE] VADER and NRC disagree - likely sarcasm or mixed emotions")
    if label == 'GOOD' and dk > lt * 2 and dk >= 3:
        o("  [NOTE] Positive verdict but unusually high dark word count")
    elif label == 'BAD' and lt > dk * 2 and lt >= 3:
        o("  [NOTE] Negative verdict but unusually high light word count")
    if sum(emotions.values()) == 0:
        o("  [NOTE] NRC found no emotion words - lyrics may not be in English")
    dominant = sorted(emotions.items(), key=lambda x: -x[1])[:3]
    o(f"  Dominant emotions: {', '.join(f'{e} ({v})' for e,v in dominant if v > 0)}")

    o("\n" + "=" * 50)
    o(f"  VERDICT: {label}")
    o(f"  CONFIDENCE: {conf.upper()} ({gd}/3 good, {bd}/3 bad)")
    if label == 'GOOD':    o("  >> This song nourishes the mind - positive emotional profile")
    elif label == 'BAD':   o("  >> This song feeds negativity - may reinforce hostility, despair, or fear")
    else:                  o("  >> Mixed content - neither clearly nourishing nor harmful")
    o("=" * 50)

    print("\n".join(out))

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python analyzer_v2.py \"Song Title\" [\"Artist\"]")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
