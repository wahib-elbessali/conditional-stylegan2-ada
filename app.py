import math
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
import gradio as gr
import spaces

HF_REPO  = "wahib-elbessali/cgan-stylegan2-ada"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Z_DIM = W_DIM = EMBED_DIM = 512
IMG_CH = 1
RES    = 128

MODELS = {
    "Brain MRI": {
        "ckpt_paths": ["brain-mri/checkpoint.pt"],
        "num_classes": 4,
        "classes": ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"],
    },
    "ChestX-ray14": {
        "ckpt_paths": ["chestx-ray14/checkpoint.pt"],
        "num_classes": 4,
        "classes": ["No Finding", "Effusion", "Atelectasis", "Pneumonia"],
    },
    "OASIS": {
        "ckpt_paths": ["oasis/checkpoint.pt"],
        "num_classes": 4,
        "classes": ["Mild Dementia", "Moderate Dementia", "Non Demented", "Very mild Dementia"],
    },
}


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


class ModulatedConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, ks, w_dim, demodulate=True, upsample=False):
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
            weight = weight * torch.rsqrt(weight.pow(2).sum([2, 3, 4], keepdim=True) + 1e-8)
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            H, W = H * 2, W * 2
        x = x.reshape(1, B * C, H, W)
        weight = weight.reshape(B * self.out_ch, self.in_ch, self.ks, self.ks)
        out = F.conv2d(x, weight, padding=self.padding, groups=B)
        return out.reshape(B, self.out_ch, out.shape[-2], out.shape[-1])


class NoiseInjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.shape
        return x + self.weight * torch.randn(B, 1, H, W, device=x.device, dtype=x.dtype)


def _nf(stage):
    return min(512, int(512 / 2 ** max(0, stage - 1)))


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
        self.noise1 = NoiseInjection()
        self.noise2 = NoiseInjection()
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


_cache: dict = {}
_cache_dir = Path("cached_ckpts")


def _predownload_checkpoints():
    for model_name, cfg in MODELS.items():
        local_dir = _cache_dir / model_name.replace(" ", "_")
        local_dir.mkdir(parents=True, exist_ok=True)
        for path in cfg["ckpt_paths"]:
            try:
                hf_hub_download(repo_id=HF_REPO, filename=path,
                                local_dir=str(local_dir))
                print(f"[preload] {model_name} done")
                break
            except Exception as e:
                print(f"[preload] {model_name} — {path}: {e}")


_predownload_checkpoints()


def _load_generator(model_name: str) -> Generator:
    if model_name in _cache:
        return _cache[model_name]

    cfg = MODELS[model_name]
    G = Generator(
        z_dim=Z_DIM, w_dim=W_DIM, embed_dim=EMBED_DIM,
        num_classes=cfg["num_classes"],
        img_channels=IMG_CH, resolution=RES,
    ).to(DEVICE).eval().requires_grad_(False)

    local_dir = _cache_dir / model_name.replace(" ", "_")
    local_dir.mkdir(parents=True, exist_ok=True)

    ckpt = None
    for path in cfg["ckpt_paths"]:
        try:
            dl   = hf_hub_download(repo_id=HF_REPO, filename=path,
                                   local_dir=str(local_dir))
            ckpt = torch.load(dl, map_location=DEVICE, weights_only=False)
            print(f"[{model_name}] loaded {path}")
            break
        except Exception as e:
            print(f"[{model_name}] {path}: {e}")

    if ckpt is None:
        raise RuntimeError(f"No checkpoint found for {model_name}")

    sd = ckpt.get("G_ema", ckpt["G"])
    if next(iter(sd)).startswith("_orig_mod."):
        sd = {k[len("_orig_mod."):]: v for k, v in sd.items()}
    G.load_state_dict(sd)

    _cache[model_name] = G
    return G


@spaces.GPU
def generate(model_name: str, class_name: str, n_images: int, seed: int):
    cfg = MODELS[model_name]
    class_idx = cfg["classes"].index(class_name)

    G = _load_generator(model_name)

    if seed >= 0:
        torch.manual_seed(int(seed))

    with torch.no_grad():
        z = torch.randn(n_images, Z_DIM, device=DEVICE)
        c = torch.full((n_images,), class_idx, dtype=torch.long, device=DEVICE)
        imgs = G(z, c).cpu()

    out = []
    for img in imgs:
        arr = ((img.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
        out.append(Image.fromarray(arr, "L").convert("RGB"))
    return out


def update_classes(model_name: str):
    classes = MODELS[model_name]["classes"]
    return gr.Dropdown(choices=classes, value=classes[0])


with gr.Blocks(title="Medical Image GAN") as demo:
    gr.Markdown(
        "# Conditional StyleGAN2-ADA — Medical Imaging\n"
        "Synthetic data augmentation for medical imaging. "
        "Generate labeled training samples across 12 conditions spanning brain MRI, chest X-ray, and dementia MRI. "
        "ChestX-ray14 and OASIS models are fine-tuned from the Brain MRI checkpoint."
    )

    with gr.Row():
        with gr.Column(scale=1, min_width=280):
            model_dd = gr.Dropdown(
                choices=list(MODELS.keys()),
                value="Brain MRI",
                label="Model",
            )
            class_dd = gr.Dropdown(
                choices=MODELS["Brain MRI"]["classes"],
                value=MODELS["Brain MRI"]["classes"][0],
                label="Class",
            )
            n_slider = gr.Slider(1, 8, value=4, step=1, label="Number of images")
            seed_box = gr.Number(value=-1, label="Seed (−1 = random)", precision=0)
            gen_btn  = gr.Button("Generate", variant="primary")

        with gr.Column(scale=3):
            gallery = gr.Gallery(
                label="Generated images",
                columns=4,
                height=420,
                object_fit="contain",
            )

    model_dd.change(fn=update_classes, inputs=model_dd, outputs=class_dd)
    gen_btn.click(fn=generate, inputs=[model_dd, class_dd, n_slider, seed_box], outputs=gallery)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
