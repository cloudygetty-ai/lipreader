# Lip Reader

Silent English video to text, on your own computer. The video is never uploaded.

## Quick: no install

Open `index.html` in Chrome or Edge on a computer. The first read downloads a 203 MB model.

## Installable app (PWA)

Live at https://lipreader-pink.vercel.app. It is a copy of Quick that installs to a phone or desktop and works offline.

Every push to `main` updates the live site: Vercel builds it from this repo using the settings in `vercel.json`. To build it yourself:

    npm install --no-save sharp@0.34.4
    node icons.mjs
    python build_pwa.py

That creates `pwa/`, ready for any https host. Its generated `vercel.json` lists the headers to copy if you host elsewhere. Library files are checked against pinned checksums, so to upgrade one, change both its URL and its checksum in `build_pwa.py`.

## Deep: more accurate, needs Python 3.10+ and git

    pip install -r requirements.txt
    python lipreader.py

The page opens at http://localhost:8765 with the Deep engine selected. The first run downloads about 6 GB and keeps 2 GB.

For an NVIDIA GPU on Windows, install PyTorch first using the command from https://pytorch.org/get-started/locally/, because plain `pip install torch` there is CPU-only.

From the command line:

    python lipreader.py clip.mp4 --srt clip.srt --json clip.json --from 5 --to 20

## Accuracy

Word error rate on 61 clips (432 words) from the LRS3 test set, using mouth crops only:

| Setup | Errors |
|---|---|
| Quick (Auto-AVSR int8, beam search) | 31.9% |
| Auto-AVSR alone, full size | 24.1% |
| FLARE-Large alone | 22.9% |
| **Deep (both, plus language model)** | **15.0%** |

The model mix and language-model weight were chosen on these same clips, so expect Deep to do somewhat worse on new footage. LRS3 is clear TED-style video. Side angles, small faces, low frame rates and unusual names all raise errors.

## How it works

1. `vision.py` resamples to 25 fps, finds the face (MediaPipe), aligns it to a mean face and cuts 88x88 mouth and face crops. It splits at scene cuts and skips faces whose lips aren't moving.
2. `engine.py` has FLARE and Auto-AVSR propose sentences, then scores every proposal with both models, a mirrored view and a language model.
3. `index.html` shows the text and marks weak words. It also marks pauses, emphasis, smiles and raised brows. These describe visible movement only, not emotion or intent, and their thresholds have not been validated.

`flare.py` is an inference-only port of FLARE. Everything downloads to `~/.lipreader`; set `LIPREADER_HOME` to move it.

## Limits

- Output is a guess. Don't use it as evidence of what someone said.
- Read people who have agreed to it.
- Research and non-commercial use only. The Auto-AVSR weights inherit that from their training data. FLARE is released under MIT but learned from similar datasets, so check before any commercial use.
