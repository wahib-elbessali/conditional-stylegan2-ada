import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _setup():
    import subprocess as _sp, sys as _sys
    _sp.check_call([_sys.executable, "-m", "pip", "install", "-q",
                    "torch", "torchvision", "Pillow", "huggingface_hub"])

    import os, math, copy
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import marimo as mo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Running on: {device}")
    return (os, math, copy, Path, np, Image, torch, nn, F, mo, device)


@app.cell
def _config(os):
    config = {
        "hf_repo_id":   "wahib-elbessali/cgan-stylegan2-ada",
        "hf_token":     os.environ.get("HF_TOKEN", ""),
        "z_dim":        512,
        "w_dim":        512,
        "embed_dim":    512,
        "resolution":   128,
        "img_channels": 1,
        "n_per_class":  1000,
        "batch_size":   64,
        "out_dir":      os.path.join(os.getcwd(), "generated"),
    }

    MODELS = [
        {
            "name":        "brain-mri",
            "ckpt_path":   "checkpoints/checkpoint.pt",
            "num_classes": 4,
            "class_names": ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"],
        },
        {
            "name":        "chestx-ray14-4",
            "ckpt_path":   "checkpoints/chestx-ray14-4/checkpoint.pt",
            "num_classes": 4,
            "class_names": ["No Finding", "Effusion", "Atelectasis", "Pneumonia"],
        },
        {
            "name":        "oasis",
            "ckpt_path":   "checkpoints/oasis/checkpoint.pt",
            "num_classes": 4,
            "class_names": ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"],
        },
    ]
    return (config, MODELS)


@app.cell
def _architecture(math, torch, nn, F):

    class EqualLinear(nn.Module):
        def __init__(self, in_dim, out_dim, bias=True, bias_init=0.0, lr_mul=1.0):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
            self.bias   = nn.Parameter(torch.full([out_dim], float(bias_init))) if bias else None
            self.scale  = (1 / math.sqrt(in_dim)) * lr_mul
            self.lr_mul = lr_mul

        def forward(self, x):
            b = self.bias * self.lr_mul if self.bias is not None else None
            return F.linear(x, self.weight * self.scale, b)

    class EqualConv2d(nn.Module):
        def __init__(self, in_ch, out_ch, ks, stride=1, padding=0, bias=True):
            super().__init__()
            self.weight  = nn.Parameter(torch.randn(out_ch, in_ch, ks, ks))
            self.bias    = nn.Parameter(torch.zeros(out_ch)) if bias else None
            self.scale   = 1 / math.sqrt(in_ch * ks ** 2)
            self.stride  = stride; self.padding = padding

        def forward(self, x):
            return F.conv2d(x, self.weight * self.scale, self.bias,
                            stride=self.stride, padding=self.padding)

    class ModulatedConv2d(nn.Module):
        def __init__(self, in_ch, out_ch, ks, w_dim,
                     demodulate=True, upsample=False):
            super().__init__()
            self.in_ch = in_ch; self.out_ch = out_ch
            self.ks = ks; self.demodulate = demodulate
            self.upsample = upsample; self.padding = ks // 2
            self.affine = EqualLinear(w_dim, in_ch, bias_init=1.0)
            self.weight = nn.Parameter(torch.randn(out_ch, in_ch, ks, ks))
            self.scale  = 1 / math.sqrt(in_ch * ks ** 2)

        def forward(self, x, w):
            B, C, H, W = x.shape
            s = self.affine(w)
            weight = self.weight.unsqueeze(0) * self.scale * s.reshape(B, 1, -1, 1, 1)
            if self.demodulate:
                weight = weight * torch.rsqrt(weight.pow(2).sum([2,3,4], keepdim=True) + 1e-8)
            if self.upsample:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                H, W = H*2, W*2
            x = x.reshape(1, B*C, H, W)
            weight = weight.reshape(B*self.out_ch, self.in_ch, self.ks, self.ks)
            out = F.conv2d(x, weight, padding=self.padding, groups=B)
            return out.reshape(B, self.out_ch, out.shape[-2], out.shape[-1])

    class NoiseInjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            B, C, H, W = x.shape
            return x + self.weight * torch.randn(B, 1, H, W, device=x.device, dtype=x.dtype)

    def _nf(stage): return min(512, int(512 / 2 ** max(0, stage - 1)))

    class MappingNetwork(nn.Module):
        def __init__(self, z_dim, embed_dim, w_dim, num_classes, num_layers=8):
            super().__init__()
            self.embed = nn.Embedding(num_classes, embed_dim)
            layers = [EqualLinear(z_dim + embed_dim, w_dim, lr_mul=0.01), nn.LeakyReLU(0.2)]
            for _ in range(num_layers - 1):
                layers += [EqualLinear(w_dim, w_dim, lr_mul=0.01), nn.LeakyReLU(0.2)]
            self.net = nn.Sequential(*layers)

        def forward(self, z, c):
            return self.net(torch.cat([F.normalize(z, dim=1),
                                       F.normalize(self.embed(c), dim=1)], dim=1))

    class SynthesisBlock(nn.Module):
        def __init__(self, in_ch, out_ch, w_dim, img_ch=1, is_first=False):
            super().__init__()
            self.is_first = is_first
            if is_first:
                self.const = nn.Parameter(torch.randn(1, in_ch, 4, 4))
                self.conv1 = ModulatedConv2d(in_ch, out_ch, 3, w_dim)
            else:
                self.conv1 = ModulatedConv2d(in_ch, out_ch, 3, w_dim, upsample=True)
            self.conv2  = ModulatedConv2d(out_ch, out_ch, 3, w_dim)
            self.noise1 = NoiseInjection(); self.noise2 = NoiseInjection()
            self.act    = nn.LeakyReLU(0.2)
            self.to_rgb = ModulatedConv2d(out_ch, img_ch, 1, w_dim, demodulate=False)
            self.up_rgb = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

        def forward(self, x, w, prev_rgb=None):
            if self.is_first:
                x = self.const.repeat(w.shape[0], 1, 1, 1)
            x   = self.act(self.noise1(self.conv1(x, w)))
            x   = self.act(self.noise2(self.conv2(x, w)))
            rgb = self.to_rgb(x, w)
            if prev_rgb is not None:
                rgb = rgb + self.up_rgb(prev_rgb)
            return x, rgb

    class Generator(nn.Module):
        def __init__(self, z_dim, w_dim, embed_dim, num_classes, img_channels, resolution):
            super().__init__()
            self.mapping = MappingNetwork(z_dim, embed_dim, w_dim, num_classes)
            self.blocks  = nn.ModuleList()
            _prev = _nf(0)
            for s in range(int(math.log2(resolution)) - 1):
                _out = _nf(s)
                self.blocks.append(SynthesisBlock(_prev, _out, w_dim, img_channels, s == 0))
                _prev = _out

        def forward(self, z, c):
            w = self.mapping(z, c)
            x = rgb = None
            for block in self.blocks:
                x, rgb = block(x, w, prev_rgb=rgb)
            return rgb

    return (Generator,)


@app.cell
def _generate(config, MODELS, Generator, device, torch, np, Image, os, mo):
    import io as _io, base64 as _b64
    from huggingface_hub import hf_hub_download as _hf_dl

    def _adapt(sd, model):
        if not sd: return sd
        ck = next(iter(sd)); mk = next(iter(model.state_dict()))
        if mk.startswith("_orig_mod.") and not ck.startswith("_orig_mod."):
            return {"_orig_mod." + k: v for k, v in sd.items()}
        if not mk.startswith("_orig_mod.") and ck.startswith("_orig_mod."):
            return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        return sd

    _sections = []

    for _m in MODELS:
        _name        = _m["name"]
        _class_names = _m["class_names"]
        _num_cls     = _m["num_classes"]

        G_ema = Generator(
            z_dim=config["z_dim"], w_dim=config["w_dim"],
            embed_dim=config["embed_dim"], num_classes=_num_cls,
            img_channels=config["img_channels"], resolution=config["resolution"],
        ).to(device)
        G_ema.requires_grad_(False)

        _local = os.path.join(os.getcwd(), "checkpoint", _name)
        os.makedirs(_local, exist_ok=True)
        try:
            _dl   = _hf_dl(repo_id=config["hf_repo_id"], filename=_m["ckpt_path"],
                            token=config["hf_token"], local_dir=_local)
            _ckpt = torch.load(_dl, map_location=device, weights_only=False)
            G_ema.load_state_dict(_adapt(_ckpt["G_ema"], G_ema))
            print(f"[{_name}] loaded checkpoint (round {_ckpt.get('round', '?')})")
        except Exception as _e:
            print(f"[{_name}] checkpoint load failed: {_e} — skipping")
            continue

        G_ema.eval()

        _n   = config["n_per_class"]
        _bs  = config["batch_size"]
        _preview_rows = [mo.md(f"### {_name}")]

        for _ci, _cname in enumerate(_class_names):
            _out_dir = os.path.join(config["out_dir"], _name, _cname)
            os.makedirs(_out_dir, exist_ok=True)
            _saved = 0
            with torch.no_grad():
                while _saved < _n:
                    _cur = min(_bs, _n - _saved)
                    _z   = torch.randn(_cur, config["z_dim"], device=device)
                    _c   = torch.full((_cur,), _ci, dtype=torch.long, device=device)
                    _imgs = G_ema(_z, _c).cpu()
                    for _img in _imgs:
                        _arr = ((_img.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                        Image.fromarray(_arr, "L").save(
                            os.path.join(_out_dir, f"{_saved:05d}.png"))
                        _saved += 1
            print(f"[{_name}] {_cname}: {_saved} images → {_out_dir}")

            _preview_imgs = []
            for _i in range(8):
                _arr = np.array(Image.open(os.path.join(_out_dir, f"{_i:05d}.png")))
                _buf = _io.BytesIO()
                Image.fromarray(_arr, "L").save(_buf, format="PNG")
                _src = "data:image/png;base64," + _b64.b64encode(_buf.getvalue()).decode()
                _preview_imgs.append(mo.image(_src, width=96))
            _preview_rows.append(mo.hstack([mo.md(f"**{_cname}**")] + _preview_imgs))

        _sections.append(mo.vstack(_preview_rows))
        del G_ema
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mo.vstack([mo.md("## Generated Samples")] + _sections)
    return ()


if __name__ == "__main__":
    app.run()
