import asyncio, json, os, sys, wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rawpipe.evals.metrics import cer
from rawpipe.services.speech_emotion import Emotion2VecModel
from rawpipe.services.stt import SherpaOfflineSTT

OUT = Path(sys.argv[1])
MODELS = Path('/root/autodl-tmp/voice-agent-models')

def read16(path):
    with wave.open(str(path), 'rb') as w:
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if rate != 16000:
        x = np.round(resample_poly(x.astype(np.float32), 16000, rate)).astype(np.int16)
    return x.tobytes()

def main():
    manifest = json.loads((OUT / 'manifest_raw.json').read_text(encoding='utf-8'))
    print('loading emotion2vec...', flush=True)
    emo = Emotion2VecModel(MODELS / 'emotion2vec-plus-base', device=os.environ.get('EMO_DEVICE', 'cpu'))
    print('loaded emotion2vec', flush=True)
    print('loading asr...', flush=True)
    asr = SherpaOfflineSTT(MODELS / 'asr-sensevoice-int8', kind='sensevoice', lang='zh', threads=4)
    print('loaded asr', flush=True)
    for row in manifest:
        pcm = read16(OUT / row['file'])
        e = emo.classify(pcm)
        hyp = asyncio.run(asr.recognize(pcm))
        row['asr'] = hyp
        row['cer'] = round(cer(row['text'], hyp), 4)
        row['emotion_label'] = e.label
        row['emotion_conf'] = e.confidence
        row['emotion_scores'] = {k: v for k, v in e.scores.items() if v >= 0.01}
        print('row', row['file'], 'cer', row['cer'], 'emo', e.label, e.confidence, flush=True)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    for row in manifest:
        print(row['group'], row['name'], row['mode'], 'ms', row['total_ms'], 'first', row['first_chunk_ms'],
              'rtf', row['rtf'], 'cer', row['cer'], 'emo', row['emotion_label'], row['emotion_conf'], 'asr', row['asr'])

if __name__ == '__main__':
    main()
