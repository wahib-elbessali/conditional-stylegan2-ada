import marimo

__generated_with = "0.9.0"
app = marimo.App(width="medium")


@app.cell
def _install():
    import subprocess as _sp, sys as _sys
    _sp.check_call([_sys.executable, "-m", "pip", "install", "-q",
        "torch", "torchvision", "kaggle",
        "clean-fid", "torch-fidelity",
        "Pillow", "pandas", "scipy", "tqdm",
        "huggingface_hub"])
    return ()


@app.cell
def _imports():
    import os, math, random, copy, subprocess, json, time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    import marimo as mo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    print(f"Running on: {device}")
    return (
        os, math, random, copy, subprocess, json, time,
        Path, np, pd, Image,
        torch, nn, F, Dataset, DataLoader, T,
        mo, device,
    )


@app.cell
def _config(os):
    _BASE = os.path.join(os.getcwd(), "datasets")

    _SHARED = {
        "sample_limit":       None,
        "resolution":         128,
        "batch_size":         512,
        "gamma":              1.0,
        "ada_target":         0.6,
        "z_dim":              512,
        "w_dim":              512,
        "embed_dim":          512,
        "img_channels":       1,
        "ada_kimg":           500,
        "lazy_reg_interval":  32,
        "ema_halflife_kimg":  20,
        "worker_id":          0,
        "num_workers":        5,
        "hf_repo_id":         "wahib-elbessali/cgan-stylegan2-ada",
        "hf_token":           os.environ.get("HF_TOKEN", ""),
        "sync_every":         2000,
        "hf_sync_timeout":    2700,
        "ckpt_every":         2,
    }

    PIPELINE = [
        {
            **_SHARED,
            "dataset":       "Brain MRI",
            "data_root":     os.path.join(_BASE, "brain-mri", "MRI Dataset", "train"),
            "num_classes":   4,
            "lr":            0.0025,
            "num_rounds":    20,
            "ckpt_name":     "brain-mri",
            "ckpt_legacy":   "checkpoint.pt",
            "finetune_from": None,
        },
        {
            **_SHARED,
            "dataset":            "ChestX-ray14-4",
            "data_root":          os.path.join(_BASE, "chestx-ray14", "ChestX-ray14"),
            "num_classes":        4,
            "selected_classes":   ["No Finding", "Effusion", "Atelectasis", "Pneumonia"],
            "lr":                 0.0010,
            "num_rounds":         10,
            "ckpt_name":          "chestx-ray14-4",
            "finetune_from":      "brain-mri",
        },
        {
            **_SHARED,
            "dataset":       "OASIS",
            "data_root":     os.path.join(_BASE, "imagesoasis", "Data"),
            "num_classes":   4,
            "lr":            0.0010,
            "num_rounds":    10,
            "ckpt_name":     "oasis",
            "finetune_from": "brain-mri",
        },
    ]

    config = {**PIPELINE[0], "ckpt_dir": os.path.join(os.getcwd(), "checkpoint")}
    return (config, PIPELINE)


@app.cell
def _kaggle_creds(os):
    KAGGLE_DS       = "wahibb/cgan-stylegan2-ada"
    _KAGGLE_TOKEN   = os.environ.get("KAGGLE_API_TOKEN", "")
    os.environ["KAGGLE_API_TOKEN"] = _KAGGLE_TOKEN
    os.environ["KAGGLE_USERNAME"]  = os.environ.get("KAGGLE_USERNAME", "")
    os.environ["KAGGLE_KEY"]       = os.environ.get("KAGGLE_API_TOKEN", "")
    return (KAGGLE_DS,)


@app.cell
def _dataset_classes(Dataset, T, Image, pd, Path, random):

    _SPLIT_NAMES = {"train", "training", "train_data", "images_train"}
    _IMG_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    class FolderDataset(Dataset):
        """Brain MRI and OASIS: images in class-named subfolders."""
        def __init__(self, root, resolution):
            root = Path(root)
            _top = sorted(f for f in root.iterdir() if f.is_dir())
            if _top and all(f.name.lower() in _SPLIT_NAMES |
                            {"test", "testing", "val", "valid", "validation"}
                            for f in _top):
                _train = next((f for f in _top if f.name.lower() in _SPLIT_NAMES), _top[0])
                print(f"[FolderDataset] split detected → using '{_train.name}/'")
                root = _train
            folders = sorted(f for f in root.iterdir() if f.is_dir())
            print(f"[FolderDataset] root={root}  classes={[f.name for f in folders]}")
            self.class_to_idx = {f.name: i for i, f in enumerate(folders)}
            self.class_names  = list(self.class_to_idx.keys())
            self.num_classes  = len(folders)
            self.samples = [
                (str(p), self.class_to_idx[folder.name])
                for folder in folders
                for p in sorted(folder.rglob("*"))
                if p.suffix.lower() in _IMG_EXTS
            ]
            print(f"[FolderDataset] {len(self.samples)} images found")
            self.transform = T.Compose([
                T.Grayscale(1),
                T.Resize((resolution, resolution), antialias=True),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]),
            ])

        def __len__(self): return len(self.samples)
        def __getitem__(self, idx):
            path, label = self.samples[idx]
            return self.transform(Image.open(path).convert("L")), label


    class ChestXray14Dataset(Dataset):
        """ChestX-ray14: binary 14-label txt files (train_list.txt).
        Column order: Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass,
        Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema,
        Fibrosis, Pleural_Thickening, Hernia.  'No Finding' = all zeros.
        For multi-label images the first matching selected class wins.
        """
        _BIT_IDX = {
            "Atelectasis": 0, "Cardiomegaly": 1, "Effusion": 2,
            "Infiltration": 3, "Mass": 4, "Nodule": 5, "Pneumonia": 6,
            "Pneumothorax": 7, "Consolidation": 8, "Edema": 9,
            "Emphysema": 10, "Fibrosis": 11, "Pleural_Thickening": 12, "Hernia": 13,
        }

        def __init__(self, root, resolution, selected_classes=None):
            root    = Path(root)
            img_dir = next(
                (root / d for d in ("images", "images-224") if (root / d).is_dir()), None)
            if img_dir is None:
                raise FileNotFoundError(f"No images/ or images-224/ under {root}")

            _active       = selected_classes if selected_classes is not None else list(self._BIT_IDX.keys())
            _class_to_idx = {c: i for i, c in enumerate(_active)}
            _no_finding   = "No Finding" in _active
            _nf_idx       = _class_to_idx.get("No Finding")
            _path_cls     = [(c, self._BIT_IDX[c], _class_to_idx[c])
                             for c in _active if c in self._BIT_IDX]

            _ldir = root / "labels"
            _txt  = next(
                (p for p in [_ldir / "train_list.txt", _ldir / "train.txt"] if p.exists()),
                next(_ldir.glob("*train*.txt"), None) if _ldir.is_dir() else None,
            )
            if _txt is None:
                _txt = next(root.rglob("*train*.txt"), None)

            _samples = []
            if _txt is not None:
                with open(_txt) as _f:
                    for _line in _f:
                        _parts = _line.strip().split()
                        if len(_parts) < 15:
                            continue
                        _bits  = list(map(int, _parts[1:15]))
                        _ipath = img_dir / _parts[0]
                        if not _ipath.exists():
                            continue
                        _hit = [(c, ci) for c, bit, ci in _path_cls if _bits[bit] == 1]
                        if _hit:
                            _samples.append((str(_ipath), _hit[0][1]))
                        elif _no_finding and not any(_bits):
                            _samples.append((str(_ipath), _nf_idx))
                print(f"[ChestXray14] {len(_samples)} samples from {_txt.name} "
                      f"(classes: {_active})")
            else:
                print(f"[ChestXray14] WARNING: no labels txt found under {root}")

            self.class_to_idx = _class_to_idx
            self.class_names  = _active
            self.num_classes  = len(_active)
            self.samples      = _samples
            self.transform    = T.Compose([
                T.Grayscale(1),
                T.Resize((resolution, resolution), antialias=True),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]),
            ])

        def __len__(self): return len(self.samples)
        def __getitem__(self, idx):
            path, label = self.samples[idx]
            return self.transform(Image.open(path).convert("L")), label


    class StratifiedBatchSampler:
        """
        Yields batches with floor(batch_size / num_classes) samples per class.
        Ensures balanced class distribution even when workers hold the same
        full dataset — avoids any single class dominating a local batch.
        """
        def __init__(self, labels, batch_size):
            self.batch_size = batch_size
            _by_class = {}
            for _idx, _lbl in enumerate(labels):
                _by_class.setdefault(_lbl, []).append(_idx)
            self._by_class  = _by_class
            self._num_cls   = len(_by_class)
            self._per_class = max(1, batch_size // self._num_cls)

        def __iter__(self):
            _shuffled = {_c: random.sample(_idxs, len(_idxs))
                         for _c, _idxs in self._by_class.items()}
            _ptrs = {_c: 0 for _c in _shuffled}
            while True:
                _batch = []
                for _c, _idxs in _shuffled.items():
                    _end = _ptrs[_c] + self._per_class
                    if _end > len(_idxs):
                        return
                    _batch.extend(_idxs[_ptrs[_c]:_end])
                    _ptrs[_c] = _end
                yield _batch

        def __len__(self):
            return min(len(_v) for _v in self._by_class.values()) // self._per_class

    return (FolderDataset, ChestXray14Dataset, StratifiedBatchSampler)


@app.cell
def _download_datasets(subprocess, os, KAGGLE_DS):
    _BASE = os.path.join(os.getcwd(), "datasets")
    _DATASETS = [
        ("pradeep2665/brain-mri",    os.path.join(_BASE, "brain-mri")),
        ("lawhan/chestx-ray14",      os.path.join(_BASE, "chestx-ray14")),
        ("ninadaithal/imagesoasis",  os.path.join(_BASE, "imagesoasis")),
    ]
    for _slug, _dest in _DATASETS:
        _marker = os.path.join(_dest, ".done")
        if os.path.exists(_marker):
            print(f"[download] {_dest} already present — skipping")
            continue
        print(f"[download] {_slug} → {_dest} …")
        os.makedirs(_dest, exist_ok=True)
        _proc = subprocess.Popen(
            ["kaggle", "datasets", "download", _slug, "-p", _dest, "--unzip"],
        )
        while _proc.poll() is None:
            try:
                _proc.wait()
            except BaseException:
                pass
        if _proc.returncode != 0:
            raise RuntimeError(f"download failed: {_slug} (exit {_proc.returncode})")
        open(_marker, "w").close()
        print(f"[download] {_slug} done")
    data_ready = True
    return (data_ready,)


@app.cell
def _load_data(config, FolderDataset, ChestXray14Dataset, StratifiedBatchSampler,
               DataLoader, torch, mo, data_ready):
    from torch.utils.data import TensorDataset as _TDS

    _cls_map = {
        "Brain MRI":      FolderDataset,
        "ChestX-ray14":   ChestXray14Dataset,
        "ChestX-ray14-4": ChestXray14Dataset,
        "OASIS":          FolderDataset,
    }
    _kwargs = {}
    if "selected_classes" in config:
        _kwargs["selected_classes"] = config["selected_classes"]
    dataset     = _cls_map[config["dataset"]](config["data_root"], config["resolution"], **_kwargs)
    num_classes = dataset.num_classes
    class_names = dataset.class_names

    if config["sample_limit"]:
        _per_class = config["sample_limit"] // num_classes
        _kept = []
        for _c in range(num_classes):
            _c_idxs = [i for i, (_, _lbl) in enumerate(dataset.samples)
                       if _lbl == _c][:_per_class]
            _kept.extend(_c_idxs)
        dataset.samples = [dataset.samples[i] for i in _kept]

    print(f"[data] preloading {len(dataset):,} images into RAM …")
    _tmp  = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
    _imgs, _lbls = [], []
    for _i, (_img, _lbl) in enumerate(_tmp):
        _imgs.append(_img)
        _lbls.append(_lbl)
        if _i % 20 == 0:
            print(f"  {min((_i + 1) * 256, len(dataset)):,} / {len(dataset):,}")
    _ram_ds = _TDS(torch.cat(_imgs), torch.cat(_lbls))
    print(f"[data] ready — {_ram_ds.tensors[0].shape}  "
          f"({_ram_ds.tensors[0].nbytes / 1e9:.2f} GB in RAM)")

    _labels  = _ram_ds.tensors[1].tolist()
    _sampler = StratifiedBatchSampler(_labels, config["batch_size"])
    dataloader = DataLoader(
        _ram_ds, batch_sampler=_sampler, num_workers=0, pin_memory=True,
    )
    mo.callout(
        mo.md(f"**{config['dataset']}** — {len(dataset):,} images · "
              f"{num_classes} classes: `{class_names}`\n\n"
              f"Stratified batch: {config['batch_size']} total · "
              f"{config['batch_size'] // num_classes}/class"),
        kind="success",
    )
    return (dataset, dataloader, num_classes, class_names)


@app.cell
def _ops(math, torch, nn, F):

    class EqualLinear(nn.Module):
        def __init__(self, in_dim, out_dim, bias=True, bias_init=0.0, lr_mul=1.0):
            super().__init__()
            self.weight  = nn.Parameter(torch.randn(out_dim, in_dim) / lr_mul)
            self.bias    = nn.Parameter(torch.full([out_dim], float(bias_init))) if bias else None
            self.scale   = (1 / math.sqrt(in_dim)) * lr_mul
            self.lr_mul  = lr_mul

        def forward(self, x):
            b = self.bias * self.lr_mul if self.bias is not None else None
            return F.linear(x, self.weight * self.scale, b)


    class EqualConv2d(nn.Module):
        def __init__(self, in_ch, out_ch, kernel_size, stride=1, padding=0, bias=True):
            super().__init__()
            self.weight  = nn.Parameter(torch.randn(out_ch, in_ch, kernel_size, kernel_size))
            self.bias    = nn.Parameter(torch.zeros(out_ch)) if bias else None
            self.scale   = 1 / math.sqrt(in_ch * kernel_size ** 2)
            self.stride  = stride
            self.padding = padding

        def forward(self, x):
            return F.conv2d(x, self.weight * self.scale, self.bias,
                            stride=self.stride, padding=self.padding)


    class ModulatedConv2d(nn.Module):
        def __init__(self, in_ch, out_ch, kernel_size, w_dim,
                     demodulate=True, upsample=False, downsample=False):
            super().__init__()
            self.in_ch       = in_ch
            self.out_ch      = out_ch
            self.kernel_size = kernel_size
            self.demodulate  = demodulate
            self.upsample    = upsample
            self.downsample  = downsample
            self.padding     = kernel_size // 2
            self.affine      = EqualLinear(w_dim, in_ch, bias_init=1.0)
            self.weight      = nn.Parameter(
                torch.randn(out_ch, in_ch, kernel_size, kernel_size))
            self.scale       = 1 / math.sqrt(in_ch * kernel_size ** 2)

        def forward(self, x, w):
            B, C, H, W = x.shape
            s      = self.affine(w)
            weight = self.weight.unsqueeze(0) * self.scale
            weight = weight * s.reshape(B, 1, -1, 1, 1)
            if self.demodulate:
                d      = torch.rsqrt(weight.pow(2).sum(dim=[2, 3, 4], keepdim=True) + 1e-8)
                weight = weight * d
            if self.upsample:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                H, W = H * 2, W * 2
            x      = x.reshape(1, B * C, H, W)
            weight = weight.reshape(B * self.out_ch, self.in_ch,
                                    self.kernel_size, self.kernel_size)
            out    = F.conv2d(x, weight, padding=self.padding, groups=B)
            out    = out.reshape(B, self.out_ch, out.shape[-2], out.shape[-1])
            if self.downsample:
                out = F.avg_pool2d(out, 2)
            return out


    class NoiseInjection(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            B, C, H, W = x.shape
            return x + self.weight * torch.randn(B, 1, H, W, device=x.device, dtype=x.dtype)

    return (EqualLinear, EqualConv2d, ModulatedConv2d, NoiseInjection)


@app.cell
def _generator(math, torch, nn, F, EqualLinear, ModulatedConv2d, NoiseInjection):

    def _gnf(stage): return min(512, int(512 / 2 ** max(0, stage - 1)))


    class MappingNetwork(nn.Module):
        def __init__(self, z_dim, embed_dim, w_dim, num_classes, num_layers=8):
            super().__init__()
            self.embed = nn.Embedding(num_classes, embed_dim)
            layers = [EqualLinear(z_dim + embed_dim, w_dim, lr_mul=0.01),
                      nn.LeakyReLU(0.2)]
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
            _num_stages  = int(math.log2(resolution)) - 1
            self.blocks  = nn.ModuleList()
            _prev_ch = _gnf(0)
            for _stage in range(_num_stages):
                _out_ch = _gnf(_stage)
                self.blocks.append(SynthesisBlock(
                    _prev_ch, _out_ch, w_dim, img_channels, is_first=(_stage == 0)
                ))
                _prev_ch = _out_ch

        def forward(self, z, c):
            w = self.mapping(z, c)
            x = rgb = None
            for block in self.blocks:
                x, rgb = block(x, w, prev_rgb=rgb)
            return rgb

    return (MappingNetwork, SynthesisBlock, Generator)


@app.cell
def _discriminator(math, torch, nn, F, EqualLinear, EqualConv2d):

    def _dnf(stage): return min(512, int(512 / 2 ** max(0, stage - 1)))


    class MinibatchStdDev(nn.Module):
        def __init__(self, group_size=8):
            super().__init__()
            self.gs = group_size

        def forward(self, x):
            B, C, H, W = x.shape
            G = min(self.gs, B)
            M = B // G
            y = x.reshape(G, M, C, H, W)
            y = y - y.mean(dim=0, keepdim=True)
            y = (y.pow(2).mean(dim=0) + 1e-8).sqrt()
            y = y.mean(dim=[1, 2, 3], keepdim=True)
            y = y.repeat(G, 1, H, W)
            return torch.cat([x, y], dim=1)


    class ResBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.conv1 = EqualConv2d(in_ch,  out_ch, 3, padding=1)
            self.conv2 = EqualConv2d(out_ch, out_ch, 3, padding=1, stride=2)
            self.skip  = EqualConv2d(in_ch,  out_ch, 1, stride=2, bias=False)
            self.act   = nn.LeakyReLU(0.2)
            self.scale = 1 / math.sqrt(2)

        def forward(self, x):
            h = self.act(self.conv1(x))
            h = self.act(self.conv2(h))
            return (h + self.skip(x)) * self.scale


    class Discriminator(nn.Module):
        def __init__(self, img_channels, resolution, num_classes, feat_dim=512):
            super().__init__()
            _log2_res   = int(math.log2(resolution))
            _num_stages = _log2_res - 2
            _channels   = [_dnf(_num_stages - 1 - s) for s in range(_num_stages + 1)]
            self.from_rgb   = EqualConv2d(img_channels, _channels[0], 1)
            self.blocks     = nn.ModuleList([
                ResBlock(_channels[s], _channels[s + 1])
                for s in range(_num_stages)
            ])
            self.mbstd      = MinibatchStdDev()
            self.final_conv = EqualConv2d(_channels[-1] + 1, _channels[-1], 3, padding=1)
            self.flatten    = nn.Flatten()
            self.dense      = EqualLinear(_channels[-1] * 4 * 4, feat_dim)
            self.act        = nn.LeakyReLU(0.2)
            self.class_embed = nn.Embedding(num_classes, feat_dim)
            self.out         = EqualLinear(feat_dim, 1)

        def forward(self, x, c):
            h    = self.act(self.from_rgb(x))
            for block in self.blocks:
                h = block(h)
            h    = self.mbstd(h)
            h    = self.act(self.final_conv(h))
            feat = self.act(self.dense(self.flatten(h)))
            score = self.out(feat)
            e     = F.normalize(self.class_embed(c), dim=1)
            return score + (feat * e).sum(dim=1, keepdim=True)

    return (MinibatchStdDev, ResBlock, Discriminator)


@app.cell
def _augmentation(torch, nn, F, math):

    class AugmentPipe(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = 0.0

        @torch.no_grad()
        def update_p(self, rt, batch_size, ada_target=0.6, ada_kimg=500):
            step   = batch_size * 4 / (ada_kimg * 1000)
            self.p = max(0.0, min(1.0, self.p + (step if rt > ada_target else -step)))

        def forward(self, imgs):
            if self.p == 0.0:
                return imgs
            p = self.p
            B, C, H, W = imgs.shape

            _mask = (torch.rand(B, device=imgs.device) < p).reshape(B, 1, 1, 1)
            imgs  = torch.where(_mask.expand_as(imgs), torch.flip(imgs, dims=[-1]), imgs)

            _rot_mask = (torch.rand(B, device=imgs.device) < p)
            if _rot_mask.any():
                _rot_k = torch.randint(1, 4, (B,), device=imgs.device)
                for k in (1, 2, 3):
                    _m = (_rot_mask & (_rot_k == k)).reshape(B, 1, 1, 1).expand_as(imgs)
                    imgs = torch.where(_m, torch.rot90(imgs, k, dims=[-2, -1]), imgs)

            _tr_mask = (torch.rand(B, device=imgs.device) < p)
            if _tr_mask.any():
                _tx  = (torch.rand(B, device=imgs.device) * 2 - 1) * 0.25
                _ty  = (torch.rand(B, device=imgs.device) * 2 - 1) * 0.25
                _z   = torch.zeros(B, device=imgs.device)
                _o   = torch.ones(B, device=imgs.device)
                _aff = torch.stack([_o, _z, _tx, _z, _o, _ty], dim=1).reshape(B, 2, 3)
                _grid = F.affine_grid(_aff, imgs.shape, align_corners=False)
                _tran = F.grid_sample(imgs.float(), _grid, mode="nearest",
                                      padding_mode="reflection",
                                      align_corners=False).to(imgs.dtype)
                imgs = torch.where(_tr_mask.reshape(B, 1, 1, 1).expand_as(imgs), _tran, imgs)

            _geo_mask = (torch.rand(B, device=imgs.device) < p)
            if _geo_mask.any():
                _s     = torch.exp(torch.randn(B, device=imgs.device) * 0.2 * math.log(2))
                _theta = torch.rand(B, device=imgs.device) * 2 * math.pi
                _cos_t = torch.cos(_theta) * _s
                _sin_t = torch.sin(_theta) * _s
                _zeros = torch.zeros(B, device=imgs.device)
                _aff   = torch.stack([_cos_t, -_sin_t, _zeros,
                                      _sin_t,  _cos_t, _zeros], dim=1).reshape(B, 2, 3)
                _grid  = F.affine_grid(_aff, imgs.shape, align_corners=False)
                _warp  = F.grid_sample(imgs, _grid, mode="bilinear",
                                       padding_mode="reflection", align_corners=False)
                _mask  = _geo_mask.reshape(B, 1, 1, 1).expand_as(imgs)
                imgs   = torch.where(_mask, _warp, imgs)

            _mask = (torch.rand(B, device=imgs.device) < p).reshape(B, 1, 1, 1)
            _b    = (torch.randn(B, device=imgs.device) * 0.2).reshape(B, 1, 1, 1)
            imgs  = imgs + _mask.float() * _b

            _mask  = (torch.rand(B, device=imgs.device) < p).reshape(B, 1, 1, 1)
            _c_fac = torch.exp(torch.randn(B, device=imgs.device) * 0.5 * math.log(2))
            _c_fac = _c_fac.reshape(B, 1, 1, 1)
            _mean  = imgs.mean(dim=[-1, -2], keepdim=True)
            imgs   = torch.where(_mask.expand_as(imgs),
                                 _mean + (imgs - _mean) * _c_fac, imgs)

            return imgs.clamp(-1, 1)

    return (AugmentPipe,)


@app.cell
def _init_models(config, num_classes, device, torch,
                 Generator, Discriminator, AugmentPipe, copy):
    G = Generator(
        z_dim=config["z_dim"], w_dim=config["w_dim"],
        embed_dim=config["embed_dim"], num_classes=num_classes,
        img_channels=config["img_channels"], resolution=config["resolution"],
    ).to(device)

    D = Discriminator(
        img_channels=config["img_channels"], resolution=config["resolution"],
        num_classes=num_classes,
    ).to(device)

    G_ema = copy.deepcopy(G).requires_grad_(False)
    aug   = AugmentPipe()

    opt_G = torch.optim.Adam(G.parameters(), lr=config["lr"], betas=(0.0, 0.99), eps=1e-8)
    opt_D = torch.optim.Adam(D.parameters(), lr=config["lr"], betas=(0.0, 0.99), eps=1e-8)

    _total_G = sum(_p.numel() for _p in G.parameters()) / 1e6
    _total_D = sum(_p.numel() for _p in D.parameters()) / 1e6
    print(f"G params: {_total_G:.1f}M   D params: {_total_D:.1f}M")
    print(f"Sync bandwidth per round ≈ {(_total_G + _total_D) * 2:.0f} MB (fp16)")

    try:
        G     = torch.compile(G,     dynamic=True)
        G_ema = torch.compile(G_ema, dynamic=True)
        print("[compile] G, G_ema compiled — D kept eager for R1")
    except Exception as _e:
        print(f"[compile] skipped: {_e}")

    with torch.no_grad():
        _wz   = torch.randn(2, config["z_dim"], device=device)
        _wc   = torch.zeros(2, dtype=torch.long, device=device)
        _wimg = torch.randn(2, config["img_channels"],
                            config["resolution"], config["resolution"], device=device)
        _ = G(_wz, _wc); _ = G_ema(_wz, _wc); _ = D(_wimg, _wc)
    if device.type == "cuda":
        torch.cuda.synchronize()
    print("[warmup] G, G_ema, D trace complete")

    return (G, D, G_ema, aug, opt_G, opt_D)


@app.cell
def _load_ckpt(config, G, D, G_ema, aug, opt_G, opt_D,
               torch, os, device):
    from huggingface_hub import hf_hub_download as _hf_dl
    _ckpt_dir  = config["ckpt_dir"]
    _ckpt_file = os.path.join(_ckpt_dir, "checkpoint.pt")
    start_round = 0
    try:
        os.makedirs(_ckpt_dir, exist_ok=True)
        try:
            _dl = _hf_dl(
                repo_id=config["hf_repo_id"],
                filename="checkpoints/checkpoint.pt",
                token=config["hf_token"],
                local_dir=_ckpt_dir,
            )
            _ckpt_file = _dl
        except Exception as _he:
            print(f"[checkpoint] HF Hub download skipped: {_he}")
        if os.path.exists(_ckpt_file):
            _ckpt = torch.load(_ckpt_file, map_location=device, weights_only=False)
            G.load_state_dict(_ckpt["G"])
            D.load_state_dict(_ckpt["D"])
            G_ema.load_state_dict(_ckpt["G_ema"])
            opt_G.load_state_dict(_ckpt["opt_G"])
            opt_D.load_state_dict(_ckpt["opt_D"])
            aug.p      = _ckpt["aug_p"]
            start_round = _ckpt.get("round", 0)
            print(f"[checkpoint] resumed from round {start_round}")
        else:
            print("[checkpoint] no checkpoint found — starting fresh")
    except Exception as _e:
        print(f"[checkpoint] load skipped: {_e}")
    return (start_round,)


@app.cell
def _hf_setup(config):
    from huggingface_hub import HfApi as _HfApi
    _api = _HfApi(token=config["hf_token"])
    try:
        _api.repo_info(repo_id=config["hf_repo_id"], repo_type="model")
        print(f"[hf] connected to {config['hf_repo_id']}")
    except Exception as _e:
        print(f"[hf] WARNING — repo not accessible: {_e}")
        print("[hf] Create a private model repo at huggingface.co and paste its "
              "ID + a write token into config.")
    hf_api = _api
    print(f"[hf] {config['num_workers']} workers · "
          f"sync every {config['sync_every']} steps · "
          f"{config['num_rounds']} rounds · "
          f"timeout {config['hf_sync_timeout']}s/round")
    return (hf_api,)


@app.cell
def _train(PIPELINE, hf_api,
           device, torch, nn, F, time, os, json, copy, random,
           FolderDataset, ChestXray14Dataset, StratifiedBatchSampler,
           DataLoader, Generator, Discriminator, AugmentPipe):

    import io as _io, tempfile as _tmpmod
    from huggingface_hub import hf_hub_download as _hf_dl
    from huggingface_hub import CommitOperationAdd as _CommitAdd
    from torch.utils.data import TensorDataset as _TDS


    def _build_models(cfg):
        G = Generator(
            z_dim=cfg["z_dim"], w_dim=cfg["w_dim"], embed_dim=cfg["embed_dim"],
            num_classes=cfg["num_classes"], img_channels=cfg["img_channels"],
            resolution=cfg["resolution"],
        ).to(device)
        D = Discriminator(
            img_channels=cfg["img_channels"], resolution=cfg["resolution"],
            num_classes=cfg["num_classes"],
        ).to(device)
        G_ema = copy.deepcopy(G).requires_grad_(False)
        aug   = AugmentPipe()
        opt_G = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=(0.0, 0.99), eps=1e-8)
        opt_D = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=(0.0, 0.99), eps=1e-8)
        try:
            G     = torch.compile(G,     dynamic=True)
            G_ema = torch.compile(G_ema, dynamic=True)
        except Exception as _e:
            print(f"[compile] skipped: {_e}")
        return G, D, G_ema, aug, opt_G, opt_D

    def _adapt_sd(sd, model):
        """Add/strip _orig_mod. prefix to match compiled vs uncompiled model."""
        if not sd:
            return sd
        ck = next(iter(sd)); mk = next(iter(model.state_dict()))
        if mk.startswith("_orig_mod.") and not ck.startswith("_orig_mod."):
            return {"_orig_mod." + k: v for k, v in sd.items()}
        if not mk.startswith("_orig_mod.") and ck.startswith("_orig_mod."):
            return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        return sd

    def _load_phase_ckpt(cfg, G, D, G_ema, aug, opt_G, opt_D, ckpt_name=None, extra_paths=()):
        """Try dataset-specific path, then legacy/extra paths. Returns start_round."""
        _name = ckpt_name or cfg["ckpt_name"]
        _paths = [f"checkpoints/{_name}/checkpoint.pt"]
        if cfg.get("ckpt_legacy") and ckpt_name is None:
            _paths.append(f"checkpoints/{cfg['ckpt_legacy']}")
        for _ep in extra_paths:
            if _ep not in _paths:
                _paths.append(_ep)
        _local = os.path.join(os.getcwd(), "checkpoint", _name)
        os.makedirs(_local, exist_ok=True)
        for _path in _paths:
            try:
                _dl   = _hf_dl(repo_id=cfg["hf_repo_id"], filename=_path,
                               token=cfg["hf_token"], local_dir=_local)
                _ckpt = torch.load(_dl, map_location=device, weights_only=False)
                G.load_state_dict(_adapt_sd(_ckpt["G"], G))
                D.load_state_dict(_adapt_sd(_ckpt["D"], D))
                G_ema.load_state_dict(_adapt_sd(_ckpt["G_ema"], G_ema))
                opt_G.load_state_dict(_ckpt["opt_G"])
                opt_D.load_state_dict(_ckpt["opt_D"])
                aug.p = _ckpt["aug_p"]
                _rnd  = _ckpt.get("round", 0)
                _hist = _ckpt.get("history", {})
                if _hist.get("round") and _hist["round"][-1] == _rnd:
                    _rnd += 1
                print(f"[checkpoint] loaded {_path} — resume from round {_rnd}")
                return _rnd
            except Exception as _e:
                print(f"[checkpoint] {_path}: {_e}")
        return 0

    def _save_phase_ckpt(cfg, G, D, G_ema, aug, opt_G, opt_D, rnd):
        _buf = _io.BytesIO()
        torch.save({
            "round": rnd, "step": rnd * cfg["sync_every"],
            "G": G.state_dict(), "D": D.state_dict(), "G_ema": G_ema.state_dict(),
            "opt_G": opt_G.state_dict(), "opt_D": opt_D.state_dict(), "aug_p": aug.p,
        }, _buf)
        _buf.seek(0)
        _repo_path = f"checkpoints/{cfg['ckpt_name']}/checkpoint.pt"
        try:
            hf_api.upload_file(path_or_fileobj=_buf,
                               path_in_repo=_repo_path,
                               repo_id=cfg["hf_repo_id"], repo_type="model")
            print(f"[ckpt] {cfg['ckpt_name']} round {rnd} → HF Hub {_repo_path}")
        except Exception as _ce:
            print(f"[ckpt] upload failed: {_ce}")

    def _load_dataset(cfg):
        _cls_map = {
            "Brain MRI":      FolderDataset,
            "ChestX-ray14":   ChestXray14Dataset,
            "ChestX-ray14-4": ChestXray14Dataset,
            "OASIS":          FolderDataset,
        }
        _kw = {"selected_classes": cfg["selected_classes"]} if "selected_classes" in cfg else {}
        ds  = _cls_map[cfg["dataset"]](cfg["data_root"], cfg["resolution"], **_kw)
        if cfg.get("sample_limit"):
            _per = cfg["sample_limit"] // ds.num_classes
            _kept = [i for _c in range(ds.num_classes)
                     for i in [j for j, (_, _l) in enumerate(ds.samples) if _l == _c][:_per]]
            ds.samples = [ds.samples[i] for i in _kept]
        print(f"[data] preloading {len(ds):,} images …")
        _tmp = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
        _imgs, _lbls = [], []
        for _img, _lbl in _tmp:
            _imgs.append(_img); _lbls.append(_lbl)
        _ram = _TDS(torch.cat(_imgs), torch.cat(_lbls))
        print(f"[data] ready — {_ram.tensors[0].shape}")
        _sampler = StratifiedBatchSampler(_ram.tensors[1].tolist(), cfg["batch_size"])
        dl = DataLoader(_ram, batch_sampler=_sampler, num_workers=0, pin_memory=True)
        return ds, dl

    def _r1_penalty(_img, _lbl, _D):
        _img = _img.detach().float().requires_grad_(True)
        _g,  = torch.autograd.grad(_D(_img, _lbl).sum(), _img, create_graph=True)
        return _g.pow(2).reshape(_g.shape[0], -1).sum(1).mean()

    @torch.no_grad()
    def _update_ema(_G_ema, _G, _bs, _hlife):
        _beta = 0.5 ** (1 / max(1, _hlife * 1000 / _bs))
        for _pe, _p in zip(_G_ema.parameters(), _G.parameters()):
            _pe.data.lerp_(_p.data, 1.0 - _beta)

    history = {"round": [], "g_loss": [], "d_loss": [], "ada_p": [], "rt": [],
               "dataset": []}
    final_G = final_D = final_G_ema = final_aug = final_opt_G = final_opt_D = None
    final_class_names = []

    for _cfg in PIPELINE:
        _ds_name    = _cfg["dataset"]
        _num_rounds = _cfg["num_rounds"]
        print(f"\n{'='*60}")
        print(f"[pipeline] {_ds_name}  rounds={_num_rounds}  lr={_cfg['lr']}"
              f"  finetune_from={_cfg.get('finetune_from')}")
        print(f"{'='*60}\n")

        _G, _D, _G_ema, _aug, _opt_G, _opt_D = _build_models(_cfg)

        _start = _load_phase_ckpt(_cfg, _G, _D, _G_ema, _aug, _opt_G, _opt_D)

        if _start >= _num_rounds:
            print(f"[pipeline] {_ds_name} already complete ({_start}/{_num_rounds}) — skipping\n")
            final_G, final_D, final_G_ema = _G, _D, _G_ema
            final_aug, final_opt_G, final_opt_D = _aug, _opt_G, _opt_D
            continue

        if _start == 0 and _cfg.get("finetune_from"):
            _src_name = _cfg["finetune_from"]
            _src_cfg   = next((c for c in PIPELINE if c["ckpt_name"] == _src_name), {})
            _src_extra = ([f"checkpoints/{_src_cfg['ckpt_legacy']}"]
                          if _src_cfg.get("ckpt_legacy") else [])
            print(f"[pipeline] loading '{_src_name}' as fine-tune source…")
            _load_phase_ckpt(_cfg, _G, _D, _G_ema, _aug, _opt_G, _opt_D,
                             ckpt_name=_src_name, extra_paths=_src_extra)
            _opt_G = torch.optim.Adam(_G.parameters(), lr=_cfg["lr"], betas=(0.0, 0.99), eps=1e-8)
            _opt_D = torch.optim.Adam(_D.parameters(), lr=_cfg["lr"], betas=(0.0, 0.99), eps=1e-8)
            _aug.p = 0.0

        _ds, _dl = _load_dataset(_cfg)
        _class_names = _ds.class_names

        _use_amp     = device.type == "cuda"
        _bs, _z_dim  = _cfg["batch_size"], _cfg["z_dim"]
        _lazy_k      = _cfg["lazy_reg_interval"]
        _wid, _nw    = _cfg["worker_id"], _cfg["num_workers"]
        _repo, _tok  = _cfg["hf_repo_id"], _cfg["hf_token"]
        _loader_iter = iter(_dl)
        _ns          = _cfg["ckpt_name"]

        for _rnd in range(_start, _num_rounds):
            _t0 = time.time()
            _g_acc = _d_acc = _rt_acc = 0.0

            for _local_step in range(_cfg["sync_every"]):
                try:
                    _real_img, _real_lbl = next(_loader_iter)
                except StopIteration:
                    _loader_iter = iter(_dl)
                    _real_img, _real_lbl = next(_loader_iter)

                _real_img = _real_img.to(device)
                _real_lbl = _real_lbl.to(device)
                _z = torch.randn(_bs, _z_dim, device=device)
                _c = torch.randint(0, _cfg["num_classes"], (_bs,), device=device)

                _G.requires_grad_(False); _D.requires_grad_(True)
                _opt_D.zero_grad()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=_use_amp):
                    _aug_real = _aug(_real_img)
                    with torch.no_grad():
                        _fake = _G(_z, _c)
                    _aug_fake = _aug(_fake)
                    _d_real   = _D(_aug_real, _real_lbl)
                    _d_fake   = _D(_aug_fake, _c)
                    _d_loss   = F.softplus(-_d_real).mean() + F.softplus(_d_fake).mean()
                _d_loss.backward()
                if _local_step % _lazy_k == 0:
                    (_r1_penalty(_aug_real, _real_lbl, _D) * (_cfg["gamma"] / 2) * _lazy_k).backward()
                nn.utils.clip_grad_norm_(_D.parameters(), 1.0)
                _opt_D.step()

                _G.requires_grad_(True); _D.requires_grad_(False)
                _opt_G.zero_grad()
                _z2 = torch.randn(_bs, _z_dim, device=device)
                _c2 = torch.randint(0, _cfg["num_classes"], (_bs,), device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=_use_amp):
                    _g_loss = F.softplus(-_D(_aug(_G(_z2, _c2)), _c2)).mean()
                _g_loss.backward()
                nn.utils.clip_grad_norm_(_G.parameters(), 1.0)
                _opt_G.step()

                _update_ema(_G_ema, _G, _bs, _cfg["ema_halflife_kimg"])

                if _local_step % 4 == 0:
                    _rt = torch.sign(_d_real.detach()).mean().item()
                    _aug.update_p(_rt, _bs, _cfg["ada_target"], _cfg["ada_kimg"])
                    _rt_acc += _rt
                _g_acc += _g_loss.item()
                _d_acc += _d_loss.item()

            _elapsed = time.time() - _t0
            _rt_mean = _rt_acc / (_cfg["sync_every"] / 4)
            print(f"[{_ds_name} {_rnd:>3}/{_num_rounds}] "
                  f"G={_g_acc/_cfg['sync_every']:.3f}  D={_d_acc/_cfg['sync_every']:.3f}  "
                  f"ada_p={_aug.p:.3f}  rt={_rt_mean:.3f}  time={_elapsed:.0f}s")

            _pfx     = f"{_ns}/round_{_rnd}/worker_{_wid}"
            _sync_ok = True
            _g_buf, _d_buf = _io.BytesIO(), _io.BytesIO()
            torch.save({_k: _v.half().cpu() for _k, _v in _G.state_dict().items()}, _g_buf)
            torch.save({_k: _v.half().cpu() for _k, _v in _D.state_dict().items()}, _d_buf)
            _g_buf.seek(0); _d_buf.seek(0)
            _sig = json.dumps({"round": _rnd, "ada_p": _aug.p, "dataset": _ds_name}).encode()
            try:
                hf_api.create_commit(
                    repo_id=_repo, repo_type="model",
                    commit_message=f"{_ds_name} r{_rnd} w{_wid}",
                    operations=[
                        _CommitAdd(path_in_repo=f"{_pfx}_G.pt",     path_or_fileobj=_g_buf),
                        _CommitAdd(path_in_repo=f"{_pfx}_D.pt",     path_or_fileobj=_d_buf),
                        _CommitAdd(path_in_repo=f"{_pfx}_ready.json",
                                   path_or_fileobj=_io.BytesIO(_sig)),
                    ],
                )
                print(f"[sync] {_ds_name} r{_rnd}: upload done")
            except Exception as _ue:
                print(f"[sync] upload failed: {_ue} — skipping sync")
                _sync_ok = False

            if _sync_ok:
                _deadline = time.time() + _cfg["hf_sync_timeout"]
                _ready = [False] * _nw
                while time.time() < _deadline:
                    try:
                        _ck    = [f"{_ns}/round_{_rnd}/worker_{_j}_ready.json" for _j in range(_nw)]
                        _infos = hf_api.get_paths_info(repo_id=_repo, paths=_ck, repo_type="model")
                        _found = {_inf.path for _inf in _infos}
                        _ready = [f"{_ns}/round_{_rnd}/worker_{_j}_ready.json" in _found
                                  for _j in range(_nw)]
                    except Exception as _pe:
                        print(f"[sync] poll error: {_pe}")
                    print(f"[sync] {_ds_name} r{_rnd}: {sum(_ready)}/{_nw} ready…")
                    if all(_ready):
                        break
                    time.sleep(30)

                with _tmpmod.TemporaryDirectory() as _tmp:
                    _g_states, _d_states, _ada_ps = [], [], []
                    for _j in range(_nw):
                        if not _ready[_j]:
                            continue
                        try:
                            _gp = _hf_dl(repo_id=_repo, token=_tok, local_dir=_tmp,
                                         filename=f"{_ns}/round_{_rnd}/worker_{_j}_G.pt")
                            _dp = _hf_dl(repo_id=_repo, token=_tok, local_dir=_tmp,
                                         filename=f"{_ns}/round_{_rnd}/worker_{_j}_D.pt")
                            _sp = _hf_dl(repo_id=_repo, token=_tok, local_dir=_tmp,
                                         filename=f"{_ns}/round_{_rnd}/worker_{_j}_ready.json")
                            _g_states.append(torch.load(_gp, map_location="cpu", weights_only=True))
                            _d_states.append(torch.load(_dp, map_location="cpu", weights_only=True))
                            with open(_sp) as _sf:
                                _ada_ps.append(json.load(_sf)["ada_p"])
                        except Exception as _de:
                            print(f"[sync] worker {_j} error: {_de} — skipping")
                    if _g_states:
                        _avg_g = {_k: torch.stack([_s[_k].float() for _s in _g_states]).mean(0)
                                  for _k in _g_states[0]}
                        _avg_d = {_k: torch.stack([_s[_k].float() for _s in _d_states]).mean(0)
                                  for _k in _d_states[0]}
                        _G.load_state_dict(_avg_g); _D.load_state_dict(_avg_d)
                        _aug.p = float(max(0.0, min(1.0, sum(_ada_ps) / len(_ada_ps))))
                        with torch.no_grad():
                            for _pe, _pg in zip(_G_ema.parameters(), _G.parameters()):
                                _pe.data.copy_(_pg.data)
                        print(f"[sync] averaged {len(_g_states)} workers — ada_p={_aug.p:.3f}")
                    else:
                        print(f"[sync] no peers — continuing with local weights")

            history["round"].append(_rnd)
            history["g_loss"].append(_g_acc / _cfg["sync_every"])
            history["d_loss"].append(_d_acc / _cfg["sync_every"])
            history["ada_p"].append(_aug.p)
            history["rt"].append(_rt_mean)
            history["dataset"].append(_ds_name)

            if _cfg["worker_id"] == 0 and (_rnd + 1) % _cfg["ckpt_every"] == 0:
                _save_phase_ckpt(_cfg, _G, _D, _G_ema, _aug, _opt_G, _opt_D, _rnd + 1)

        if _cfg["worker_id"] == 0:
            _save_phase_ckpt(_cfg, _G, _D, _G_ema, _aug, _opt_G, _opt_D, _num_rounds)

        final_G, final_D, final_G_ema = _G, _D, _G_ema
        final_aug, final_opt_G, final_opt_D = _aug, _opt_G, _opt_D
        final_class_names = _class_names
        print(f"[pipeline] {_ds_name} complete.\n")

    print("[pipeline] all phases complete.")
    return (history, final_G, final_D, final_G_ema, final_aug,
            final_opt_G, final_opt_D, final_class_names)


@app.cell
def _post_pipeline(history, final_class_names):
    if history["round"]:
        _datasets = sorted(set(history["dataset"]))
        print(f"[pipeline] complete — datasets: {_datasets}, "
              f"total rounds logged: {len(history['round'])}")
    return ()


@app.cell
def _generate(mo, config, final_G_ema, final_class_names, device, torch, np, Image):
    import io as _io, base64 as _b64

    final_G_ema.eval()
    _rows = []
    with torch.no_grad():
        for _cls_idx, _cls_name in enumerate(final_class_names):
            _z    = torch.randn(4, config["z_dim"], device=device)
            _c    = torch.full((4,), _cls_idx, dtype=torch.long, device=device)
            _imgs = final_G_ema(_z, _c).cpu()
            _cells = []
            for _img in _imgs:
                _arr    = ((_img.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                _buf    = _io.BytesIO()
                Image.fromarray(_arr, "L").save(_buf, format="PNG")
                _b64str = "data:image/png;base64," + _b64.b64encode(_buf.getvalue()).decode()
                _cells.append(mo.image(_b64str, alt=_cls_name, width=96))
            _rows.append(mo.hstack([mo.md(f"**{_cls_name}**")] + _cells))
    mo.vstack([mo.md(f"## Generated Samples — {final_class_names}")] + _rows)
    return ()


@app.cell
def _history_table(mo, history):
    if not history["round"]:
        mo.stop(True, mo.md("No training history yet."))
    _rows = "\n".join(
        f"| {_ds} | {_r} | {_g:.3f} | {_d:.3f} | {_p:.3f} | {_rt:.3f} |"
        for _ds, _r, _g, _d, _p, _rt in zip(
            history["dataset"], history["round"], history["g_loss"],
            history["d_loss"], history["ada_p"], history["rt"],
        )
    )
    mo.vstack([
        mo.md("## Pipeline Training History"),
        mo.md(
            "| Dataset | Round | G Loss | D Loss | ADA p | rt |\n"
            "|---|---|---|---|---|---|\n" + _rows
        ),
    ])
    return ()


if __name__ == "__main__":
    app.run()
