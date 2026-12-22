"""Deep lip-reading engine: two open-source models that check each other.

FLARE-Large reads the lips and the whole face; Auto-AVSR reads the lips. Each sees
the clip normally and mirrored. Three searches propose sentences, then all four views
and a small language model score every proposal. The best total wins, and agreement
between proposals becomes the per-word confidence.
"""
import difflib
import hashlib
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import sentencepiece
import torch
import torch.nn as nn
import torch.nn.functional as F

import flare

HOME = Path(os.environ.get("LIPREADER_HOME", Path.home() / ".lipreader"))
AVSR_REV = "182b62837773ab01052d4ac21ef1d2203ea7d267"
FLARE_REV = "7c8f76c788a01f9270a3badfd2eeab45a979c44a"
HF = "https://huggingface.co/"
WEIGHTS = {  # name: (url, sha256)
    "avsr.pth": (HF + "PLB/vsr_trlrs2lrs3vox2avsp_base/resolve/main/vsr_trlrs2lrs3vox2avsp_base.pth",
                 "fbf7cd70ff1c0e694b3030fb779dbb4570f04e4b841d62f9296c229e94878ddb"),
    "lm.pth": (HF + "Amanvir/lm_en_subword/resolve/f4e39b6d0904b2a900c53a2fff0377796c797bdc/model.pth",
               "c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18"),
    "flare_full.pt": (HF + "Anony94/FLARE-checkpoints/resolve/4274a85d71186eda7ac425e13e0de27596b3265a/"
                      "exp_22_2_large/finetuned/checkpoints/checkpoint_last.pt",
                      "ceaaf364ab47cda05dddc05dc109752cede57c989d7f9481b765e29e227cbf25"),
}
W_CTC, W_LM = 0.1, 0.1
CORE, PAD = 350, 25     # frames per window at 25 fps, plus context on each side


def fetch(name):
    """Download once; refuse any file whose checksum differs."""
    url, sha = WEIGHTS[name]
    path = HOME / name
    if path.exists():
        return path
    HOME.mkdir(parents=True, exist_ok=True)
    part, h, n = path.with_suffix(".part"), hashlib.sha256(), 0
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        while chunk := r.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            n += len(chunk)
            print(f"\r{name}: {n / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if h.hexdigest() != sha:
        part.unlink()
        raise RuntimeError(f"{name} failed its checksum, so it was deleted")
    part.replace(path)
    return path


def fetch_code(name, url, rev):
    """Open-source model code and tokenizers, at a pinned commit."""
    repo = HOME / name
    if not (repo / ".git").exists():
        HOME.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", url, str(repo)], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != rev:
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", rev], check=True)
    return repo


def flare_weights():
    """Download FLARE once, keep only the 0.8 GB needed for reading."""
    small = HOME / "flare.pth"
    if not small.exists():
        full = fetch("flare_full.pt")
        flare.convert(full, small.with_suffix(".part"))
        small.with_suffix(".part").replace(small)
        try:
            full.unlink()
        except OSError:  # Windows can hold the file open briefly; it is safe to delete by hand
            print(f"You can delete {full} to free 4.8 GB")
    return torch.load(small, map_location="cpu", weights_only=True)


class _Layer(nn.Module):
    def __init__(self, d=512, h=8, ff=2048):
        super().__init__()
        self.h = h
        self.self_attn = nn.ModuleDict({f"linear_{k}": nn.Linear(d, d) for k in ("q", "k", "v", "out")})
        self.feed_forward = nn.ModuleDict({"w_1": nn.Linear(d, ff), "w_2": nn.Linear(ff, d)})
        self.norm_ff, self.norm_mha = nn.LayerNorm(d, 1e-12), nn.LayerNorm(d, 1e-12)

    def forward(self, x):
        b, t, d = x.shape
        y, a = self.norm_mha(x), self.self_attn
        q, k, v = (a[f"linear_{n}"](y).view(b, t, self.h, -1).transpose(1, 2) for n in "qkv")
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + a["linear_out"](y.transpose(1, 2).reshape(b, t, d))
        return x + self.feed_forward["w_2"](F.relu(self.feed_forward["w_1"](self.norm_ff(x))))


class LanguageModel(nn.Module):
    """The 16-layer subword LM released with Auto-AVSR."""

    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 128)
        self.encoder = nn.Module()
        self.encoder.embed = nn.Sequential(nn.Linear(128, 512), nn.LayerNorm(512, 1e-12), nn.Identity(), nn.ReLU())
        self.encoder.encoders = nn.ModuleList(_Layer() for _ in range(16))
        self.encoder.after_norm = nn.LayerNorm(512, 1e-12)
        self.decoder = nn.Linear(512, vocab)

    def forward(self, ids):
        x = self.encoder.embed(self.embed(ids))
        for layer in self.encoder.encoders:
            x = layer(x)
        return self.decoder(self.encoder.after_norm(x)).log_softmax(-1)


class Vocab:
    """Words <-> token ids for one model family."""

    def __init__(self, model, tokens, upper):
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(model))
        self.tokens, self.upper = tokens, upper
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.unk = self.ids["<unk>"]

    def text(self, ids):
        return " ".join("".join(self.tokens[i] for i in ids).replace("\u2581", " ").lower().split())

    def encode(self, text):
        return [self.ids.get(p, self.unk) for p in self.spm.encode(text.upper() if self.upper else text, out_type=str)]


class Engine:
    def __init__(self, device=None, beam=20, log=print):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.beam = beam
        avsr = fetch_code("auto_avsr", "https://github.com/mpc001/auto_avsr", AVSR_REV)
        repo = fetch_code("flare", "https://github.com/jxzhanggg/FLARE", FLARE_REV) / "flare" / "data_demo"
        sys.path.insert(0, str(avsr))
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
        from espnet.nets.scorers.length_bonus import LengthBonus

        lines = lambda p: [x.split(" ")[0] for x in p.read_text(encoding="utf8").split("\n") if x.strip()]
        uni = avsr / "spm" / "unigram"
        self.v5 = Vocab(uni / "unigram5000.model", ["<blank>"] + lines(uni / "unigram5000_units.txt") + ["<eos>"], True)
        self.v1 = Vocab(repo / "bpe_model" / "spm_unigram1000.model",
                        ["<s>", "<pad>", "</s>", "<unk>"] + lines(repo / "tsv_merge_face_lip_dataset" / "dict.wrd.txt"), False)
        n = len(self.v5.tokens)
        self.eos = n - 1

        self.flare = flare.Flare()
        self.flare.load_state_dict({k: v.float() for k, v in flare_weights().items()})
        self.avsr = E2E(n, "video")
        self.avsr.load_state_dict(torch.load(fetch("avsr.pth"), map_location="cpu", weights_only=True))
        self.lm = LanguageModel(n)
        self.lm.load_state_dict(torch.load(fetch("lm.pth"), map_location="cpu", weights_only=True))
        for m in (self.flare, self.avsr, self.lm):
            m.to(self.device).eval()
        self.search = BatchBeamSearch(
            beam_size=beam, vocab_size=n, sos=self.eos, eos=self.eos, token_list=self.v5.tokens, pre_beam_score_key="decoder",
            weights={"decoder": 1 - W_CTC, "ctc": W_CTC, "length_bonus": 0.0},
            scorers={**self.avsr.scorers(), "length_bonus": LengthBonus(n)}).to(self.device).eval()
        log(f"Deep engine ready on {self.device}")

    def read(self, lip, face=None):
        """uint8 crops [T, 88, 88] at 25 fps -> {"words": [{text, t0, t1, p}], "alts": [str]}, times in frames"""
        words, alts, T, s = [], [], len(lip), 0
        while s < T:  # long takes: overlapping windows, each word kept by the window that owns it
            e = min(T, s + CORE)
            if T - e < PAD * 2:
                e = T
            a, b = max(0, s - PAD), min(T, e + PAD)
            w, al = self._window(lip[a:b], None if face is None else face[a:b])
            words += [{**x, "t0": x["t0"] + a, "t1": x["t1"] + a} for x in w if s <= x["t0"] + a < e]
            alts = al if a == 0 and b == T else []
            s = e
        return {"words": words, "alts": alts}

    @torch.no_grad()
    def _window(self, lip, face):
        both = lambda px: torch.stack([(t := torch.from_numpy(px.copy()).to(self.device)), t.flip(-1)])
        lip = both(lip)
        fe = self.flare.encode(lip, None if face is None else both(face))
        x = flare.Flare.scale(lip).unsqueeze(2)
        ae, _ = self.avsr.encoder(self.avsr.proj_encoder(self.avsr.frontend(x)), None)
        ctc = self.avsr.ctc.log_softmax(ae)

        texts = {}
        for e in fe:
            texts.update(dict.fromkeys(self.v1.text(c) for c in self.flare.beam(e, self.beam)))
        # One Auto-AVSR search is enough: searching the mirrored view too added time but no accuracy
        texts.update(dict.fromkeys(self.v5.text([t for t in h.yseq.tolist() if t != self.eos])
                                   for h in self.search(ae[0])[: self.beam]))
        texts = [t for t in texts if t]
        if not texts:
            return [], []
        c1, c5 = [self.v1.encode(t) for t in texts], [self.v5.encode(t) for t in texts]
        f = torch.stack([self.flare.logp(e, c1) for e in fe]).mean(0).cpu()
        d, c, lm = self._avsr_scores(ae, ctc, c5)
        total = (f + (1 - W_CTC) * d + W_CTC * c) / 2 + W_LM * lm
        order, post = total.argsort(descending=True).tolist(), total.softmax(0)

        best = texts[order[0]].split()
        conf = np.zeros(len(best))
        for t, p in zip(texts, post.tolist()):  # how much of the vote contains this word, in place
            for m in difflib.SequenceMatcher(None, best, t.split(), autojunk=False).get_matching_blocks():
                conf[m.a:m.a + m.size] += p
        ids = c5[order[0]]
        times, words = align(ctc.mean(0).cpu(), ids), []
        for tok, t in zip(ids, times):
            if self.v5.tokens[tok].startswith("\u2581") or not words:
                words.append([t, t])
            words[-1][1] = t
        if len(words) != len(best):  # rare tokenizer split: spread the words evenly instead
            g = np.linspace(times[0], times[-1] + 1, len(best) + 1).astype(int).tolist()
            words = list(zip(g, g[1:]))
        return ([{"text": w, "t0": a, "t1": b, "p": round(float(q), 3)} for w, (a, b), q in zip(best, words, conf)],
                [texts[i] for i in order[1:4]])

    def _avsr_scores(self, enc, ctc, cands):
        n, lens = len(cands), torch.tensor([len(c) for c in cands])
        ys = torch.full((n, int(lens.max()) + 1), self.eos, device=self.device)
        tgt = ys.clone()
        for i, c in enumerate(cands):
            ys[i, 1:len(c) + 1] = tgt[i, :len(c)] = torch.tensor(c)
        L = ys.shape[1]
        keep = (torch.arange(L)[None] <= lens[:, None]).to(self.device)
        causal = torch.ones(L, L, dtype=torch.bool, device=self.device).tril()[None]
        pick = lambda lp: (lp.gather(-1, tgt[..., None])[..., 0] * keep).sum(-1).cpu()
        flat = torch.tensor([t for c in cands for t in c])
        dec = [pick(self.avsr.decoder(ys, causal, e.expand(n, -1, -1), None)[0].log_softmax(-1)) for e in enc]
        cs = [-F.ctc_loss(lp.cpu()[:, None].expand(-1, n, -1), flat, torch.full((n,), len(lp)), lens, reduction="none")
              for lp in ctc]
        return torch.stack(dec).mean(0), torch.stack(cs).mean(0), pick(self.lm(ys))


def align(lp, ids):
    """CTC forced alignment: the frame where each token peaks."""
    S = [0]
    for i in ids:
        S += [i, 0]
    e, T, N = lp[:, S].double().numpy(), len(lp), len(S)
    d, back = np.full(N, -np.inf), np.zeros((T, N), np.int32)
    d[:2] = e[0, :2]
    for t in range(1, T):
        c = np.stack([d, np.r_[-np.inf, d[:-1]], np.r_[-np.inf, -np.inf, d[:-2]]])
        for j in range(2, N):  # skipping a blank is legal only between different tokens
            if S[j] == 0 or S[j] == S[j - 2]:
                c[2, j] = -np.inf
        back[t] = c.argmax(0)
        d = c.max(0) + e[t]
    j = N - 1 if d[N - 1] >= d[N - 2] else N - 2
    peak = {}
    for t in range(T - 1, -1, -1):
        if j % 2 and (j not in peak or e[t, j] > e[peak[j], j]):
            peak[j] = t
        j -= back[t, j]
    out, last = [], 0
    for k in range(len(ids)):
        last = peak.get(2 * k + 1, last)
        out.append(int(last))
    return out
