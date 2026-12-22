"""FLARE-Large, inference only: a dual face + lip visual speech model.

Standalone port of github.com/jxzhanggg/FLARE (MIT), without fairseq. The encoder
is an 18-layer Conformer over a shared ConvNeXt front end; the decoder is a
6-layer Transformer over 1000 subwords.
"""
import math
import pickle
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

D, HEADS, KV, HD, EOS, PAD_ID = 768, 12, 2, 64, 2, 1


class ChanNorm(nn.Module):  # LayerNorm over channels, any number of spatial dims
    def __init__(self, d):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))

    def forward(self, x):
        s = (-1,) + (1,) * (x.dim() - 2)
        u = x.mean(1, keepdim=True)
        x = (x - u) / torch.sqrt((x - u).pow(2).mean(1, keepdim=True) + 1e-6)
        return self.weight.view(s) * x + self.bias.view(s)


class Block(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.dwconv = nn.Conv2d(d, d, k, padding=k // 2, groups=d)
        self.norm = nn.LayerNorm(d, 1e-6)
        self.pwconv1, self.pwconv2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.gamma = nn.Parameter(torch.ones(d))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        return x + (self.gamma * self.pwconv2(F.gelu(self.pwconv1(y)))).permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        dims = [96, 192, 384, 768]
        self.downsample_layers = nn.ModuleList([None] + [
            nn.Sequential(ChanNorm(dims[i]), nn.Conv2d(dims[i], dims[i + 1], 2, 2, padding=int(i == 1))) for i in range(3)])
        self.stages = nn.ModuleList(nn.Sequential(Block(d, k), Block(d, k)) for d, k in zip(dims, (7, 7, 5, 3)))
        self.norm = nn.LayerNorm(768, 1e-6)

    def forward(self, x):
        for i, stage in enumerate(self.stages):
            x = stage(self.downsample_layers[i](x) if i else x)
        return self.norm(x.mean((-2, -1)))


class FrontEnd(nn.Module):
    def __init__(self):
        super().__init__()
        self.frontend3D = nn.Sequential(nn.Conv3d(1, 96, (5, 4, 4), (1, 4, 4), (2, 0, 0), bias=False), ChanNorm(96))
        self.trunk = ConvNeXt()

    def forward(self, x):  # [B, T, 88, 88]
        b, t = x.shape[:2]
        y = self.frontend3D(x.unsqueeze(1)).transpose(1, 2)
        return self.trunk(y.flatten(0, 1)).view(b, t, -1)


class RMSNorm(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj, self.up_proj = nn.Linear(D, 4 * D, bias=False), nn.Linear(D, 4 * D, bias=False)
        self.down_proj = nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class RotaryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj, self.o_proj = nn.Linear(D, D), nn.Linear(D, D, bias=False)
        self.k_proj, self.v_proj = nn.Linear(D, KV * HD), nn.Linear(D, KV * HD)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, HEADS, HD).transpose(1, 2)
        k, v = (p(x).view(b, t, KV, HD).transpose(1, 2) for p in (self.k_proj, self.v_proj))
        inv = 1e6 ** (-torch.arange(0, HD, 2, device=x.device).float() / HD)
        a = torch.outer(torch.arange(t, device=x.device).float(), inv).repeat(1, 2)
        cos, sin = a.cos().to(x.dtype), a.sin().to(x.dtype)
        rot = lambda z: z * cos + torch.cat((-z[..., HD // 2:], z[..., :HD // 2]), -1) * sin
        k, v = (z.repeat_interleave(HEADS // KV, 1) for z in (rot(k), v))
        return self.o_proj(F.scaled_dot_product_attention(rot(q), k, v).transpose(1, 2).reshape(b, t, D))


class DepthConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(D, D, 15, padding=7, groups=D)

    def forward(self, x):
        return self.conv(F.glu(x, -1).transpose(1, 2)).transpose(1, 2)


class ConvModule(nn.Module):
    def __init__(self):
        super().__init__()  # indices match the released checkpoint
        i = nn.Identity
        self.net = nn.Sequential(RMSNorm(), nn.Linear(D, 2 * D), i(), i(), DepthConv(), i(), RMSNorm(), nn.SiLU(), nn.Linear(D, D))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.mlp1, self.mlp2, self.conv = RotaryAttention(), MLP(), MLP(), ConvModule()
        self.input_layernorm1, self.input_layernorm2 = RMSNorm(), RMSNorm()
        self.input_layernorm3, self.post_layernorm = RMSNorm(), RMSNorm()

    def forward(self, x):
        x = x + 0.5 * self.mlp1(self.input_layernorm1(x))
        x = x + self.self_attn(self.input_layernorm2(x))
        x = x + self.conv(x)
        return self.post_layernorm(x + 0.5 * self.mlp2(self.input_layernorm3(x)))


class Attention(nn.Module):
    def __init__(self, heads=4):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(D, D) for _ in range(4))

    def split(self, x):
        return x.view(*x.shape[:2], self.h, -1).transpose(1, 2)

    def forward(self, x, k, v, causal=False):
        y = F.scaled_dot_product_attention(self.split(self.q_proj(x)), k, v, is_causal=causal)
        return self.out_proj(y.transpose(1, 2).reshape(x.shape))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.encoder_attn = Attention(), Attention()
        self.self_attn_layer_norm, self.encoder_attn_layer_norm, self.final_layer_norm = (nn.LayerNorm(D) for _ in range(3))
        self.fc1, self.fc2 = nn.Linear(D, 4 * D), nn.Linear(4 * D, D)

    def forward(self, x, mem, past=None):
        y, a = self.self_attn_layer_norm(x), self.self_attn
        k, v = a.split(a.k_proj(y)), a.split(a.v_proj(y))
        if past is not None:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        x = x + a(y, k, v, causal=past is None and x.shape[1] > 1)
        x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), *mem)
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x)))), (k, v)


class Flare(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = FrontEnd()  # one set of weights serves both streams
        self.face, self.lip = nn.Linear(D, D), nn.Linear(D, D)
        self.norm, self.fuse = nn.LayerNorm(3 * D), nn.Linear(3 * D, D)
        self.encoder = nn.ModuleList(EncoderLayer() for _ in range(18))
        self.embed = nn.Embedding(1000, D)
        self.decoder = nn.ModuleList(DecoderLayer() for _ in range(6))
        self.dec_norm = nn.LayerNorm(D)

    def encode(self, lip, face=None):
        """uint8 [B, T, 88, 88] crops -> [B, T, 768]. The face stream may be missing."""
        z = self.lip(self.front(self.scale(lip)))
        f = torch.zeros_like(z) if face is None else self.face(self.front(self.scale(face)))
        x = self.fuse(self.norm(torch.cat((torch.zeros_like(z), f, z), -1)))
        for layer in self.encoder:
            x = layer(x)
        return x

    @staticmethod
    def scale(px):
        return (px.float() / 255 - 0.421) / 0.165

    def positions(self, start, n, dev):  # fairseq sinusoids, offset by the padding index
        half = D // 2
        inv = torch.exp(torch.arange(half, device=dev).float() * -(math.log(10000) / (half - 1)))
        a = torch.outer(torch.arange(start, start + n, device=dev).float() + PAD_ID + 1, inv)
        return torch.cat((a.sin(), a.cos()), 1)

    def memory(self, enc):
        return [(m.split(m.k_proj(enc)), m.split(m.v_proj(enc))) for m in (l.encoder_attn for l in self.decoder)]

    def step(self, ids, mem, past=None):
        n0 = past[0][0].shape[2] if past else 0
        x, new = self.embed(ids) + self.positions(n0, ids.shape[1], ids.device), []
        for i, layer in enumerate(self.decoder):
            m = tuple(z.expand(len(ids), -1, -1, -1) for z in mem[i])
            x, kv = layer(x, m, past[i] if past else None)
            new.append(kv)
        return (self.dec_norm(x) @ self.embed.weight.T).log_softmax(-1), new

    def beam(self, enc, width=20):
        """enc [T, 768] -> up to `width` finished token lists, best first (length-normalised)."""
        mem, dev = self.memory(enc[None]), enc.device
        ids, score, past = torch.full((1, 1), EOS, device=dev), torch.zeros(1, device=dev), None
        done = []
        for n in range(1, len(enc) + 2):
            lp, past = self.step(ids[:, -1:], mem, past)
            lp = lp[:, -1].clone()
            lp[:, [0, PAD_ID, 3]] = -math.inf
            top, j = (score[:, None] + lp).flatten().topk(2 * width)
            row, tok = j // 1000, j % 1000
            for s, r, t in zip(top[:width].tolist(), row.tolist(), tok.tolist()):
                if t == EOS and s > -math.inf:
                    done.append((s / n, ids[r, 1:].tolist()))
            live = (tok != EOS).nonzero()[:width, 0]
            score, row = top[live], row[live]
            ids = torch.cat((ids[row], tok[live, None]), 1)
            past = [(k[row], v[row]) for k, v in past]
            if len(done) >= width:
                break
        return [d for _, d in sorted(done, key=lambda d: -d[0])[:width]]

    def logp(self, enc, cands):
        """Total decoder log-probability of each token list."""
        n = max(map(len, cands)) + 1
        inp = torch.full((len(cands), n), EOS, device=enc.device)
        tgt, keep = inp.clone(), torch.zeros(len(cands), n, device=enc.device)
        for i, c in enumerate(cands):
            c = torch.tensor(c, device=enc.device, dtype=torch.long)
            inp[i, 1:len(c) + 1], tgt[i, :len(c)], keep[i, :len(c) + 1] = c, c, 1
        lp, _ = self.step(inp, self.memory(enc[None]))
        return (lp.gather(-1, tgt[..., None])[..., 0] * keep).sum(-1)


class _Stub:  # stands in for every non-tensor class, so the checkpoint can't run code
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, s):
        pass

    def __setitem__(self, k, v):
        pass

    def append(self, x):
        pass

    def extend(self, x):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2")} or (
                module == "torch" and name.endswith("Storage")):
            return super().find_class(module, name)
        return type(name, (_Stub,), {})


def convert(src, dst):
    """Reduce the 4.8 GB training checkpoint to 0.7 GB of half-precision weights."""
    safe = types.ModuleType("safe_pickle")
    safe.Unpickler, safe.load = _Unpickler, lambda f, **k: _Unpickler(f, **k).load()
    m = torch.load(src, map_location="cpu", weights_only=False, pickle_module=safe, mmap=True)["model"]
    names = [("encoder.w2v_model.feature_extractor_video_lip.resnet.", "front."),
             ("encoder.w2v_model.feature_extractor_video_lip.proj.", "lip."),
             ("encoder.w2v_model.feature_extractor_video_face.proj.", "face."),
             ("encoder.w2v_model.post_extract_proj.", "fuse."), ("encoder.w2v_model.layer_norm.", "norm."),
             ("encoder.w2v_model.encoder.layers.", "encoder."), ("decoder.embed_tokens.", "embed."),
             ("decoder.layers.", "decoder."), ("decoder.layer_norm.", "dec_norm.")]
    out = {}
    for k, v in m.items():
        for a, b in names:
            if k.startswith(a):
                out[b + k[len(a):]] = v.half().clone()
    torch.save(out, dst)
