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
    import os, math, copy
    from pathlib import Path
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import torchvision.transforms as T
    import marimo as mo

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    print(f"Running on: {device}")
    return (os, math, copy, Path, np, Image, torch, nn, F,
            Dataset, DataLoader, T, mo, device)


@app.cell
def _config(os):
    _BASE = os.path.join(os.getcwd(), "datasets")

    MODELS = [
        {
            "label":            "Federated — Brain MRI",
            "dataset":          "Brain MRI",
            "data_root":        os.path.join(_BASE, "brain-mri", "MRI Dataset", "train"),
            "ckpt_path":        "checkpoints/checkpoint.pt",
            "num_classes":      4,
            "selected_classes": None,
        },
        {
            "label":            "Baseline — Brain MRI",
            "dataset":          "Brain MRI",
            "data_root":        os.path.join(_BASE, "brain-mri", "MRI Dataset", "train"),
            "ckpt_path":        "checkpoints/baseline-brain-mri/checkpoint.pt",
            "num_classes":      4,
            "selected_classes": None,
        },
        {
            "label":            "Federated — ChestX-ray14-4",
            "dataset":          "ChestX-ray14",
            "data_root":        os.path.join(_BASE, "chestx-ray14", "ChestX-ray14"),
            "ckpt_path":        "checkpoints/chestx-ray14-4/checkpoint.pt",
            "num_classes":      4,
            "selected_classes": ["No Finding", "Effusion", "Atelectasis", "Pneumonia"],
        },
        {
            "label":            "Federated — OASIS",
            "dataset":          "OASIS",
            "data_root":        os.path.join(_BASE, "imagesoasis", "Data"),
            "ckpt_path":        "checkpoints/oasis/checkpoint.pt",
            "num_classes":      4,
            "selected_classes": None,
        },
    ]

    SHARED = {
        "resolution":       128,
        "z_dim":            512,
        "w_dim":            512,
        "embed_dim":        512,
        "img_channels":     1,
        "hf_repo_id":       "wahib-elbessali/cgan-stylegan2-ada",
        "hf_token":         os.environ.get("HF_TOKEN", ""),
        "ckpt_dir":         os.path.join(os.getcwd(), "checkpoint"),
        "n_gen":            5000,
        "batch_size":       512,
        "n_fake_per_class": 1000,
    }

    return (MODELS, SHARED)


@app.cell
def _kaggle_creds(os):
    _KAGGLE_TOKEN = os.environ.get("KAGGLE_API_TOKEN", "")
    os.environ["KAGGLE_API_TOKEN"] = _KAGGLE_TOKEN
    os.environ["KAGGLE_USERNAME"]  = os.environ.get("KAGGLE_USERNAME", "")
    os.environ["KAGGLE_KEY"]       = os.environ.get("KAGGLE_API_TOKEN", "")
    kaggle_ready = True
    return (kaggle_ready,)


@app.cell
def _download(os, kaggle_ready):
    import subprocess as _sp
    _BASE = os.path.join(os.getcwd(), "datasets")
    _DATASETS = [
        ("pradeep2665/brain-mri",   os.path.join(_BASE, "brain-mri")),
        ("lawhan/chestx-ray14",     os.path.join(_BASE, "chestx-ray14")),
        ("ninadaithal/imagesoasis", os.path.join(_BASE, "imagesoasis")),
    ]
    for _slug, _dest in _DATASETS:
        _marker = os.path.join(_dest, ".done")
        if os.path.exists(_marker):
            print(f"[download] {_dest} already present — skipping")
            continue
        print(f"[download] {_slug} → {_dest} …")
        os.makedirs(_dest, exist_ok=True)
        _proc = _sp.Popen(
            ["kaggle", "datasets", "download", _slug, "-p", _dest, "--unzip"])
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
def _dataset_classes(Dataset, T, Image, Path):
    _SPLIT_NAMES = {"train", "training", "train_data", "images_train"}
    _IMG_EXTS    = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    class FolderDataset(Dataset):
        """Brain MRI and OASIS: images in class-named subfolders."""
        def __init__(self, root, resolution):
            import torch as _t
            root = Path(root)
            _top = sorted(f for f in root.iterdir() if f.is_dir())
            if _top and all(f.name.lower() in _SPLIT_NAMES |
                            {"test", "testing", "val", "valid", "validation"}
                            for f in _top):
                _train = next((f for f in _top if f.name.lower() in _SPLIT_NAMES), _top[0])
                root = _train
            folders = sorted(f for f in root.iterdir() if f.is_dir())
            print(f"[FolderDataset] classes={[f.name for f in folders]}")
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
            import torch as _t
            path, label = self.samples[idx]
            return self.transform(Image.open(path).convert("L")), _t.tensor(label, dtype=_t.long)

    class ChestXray14Dataset(Dataset):
        """ChestX-ray14: binary 14-label txt. 'No Finding' = all zeros."""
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
            _active       = selected_classes or list(self._BIT_IDX.keys())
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
                        if len(_parts) < 15: continue
                        _bits  = list(map(int, _parts[1:15]))
                        _ipath = img_dir / _parts[0]
                        if not _ipath.exists(): continue
                        _hit = [(c, ci) for c, bit, ci in _path_cls if _bits[bit] == 1]
                        if _hit:
                            _samples.append((str(_ipath), _hit[0][1]))
                        elif _no_finding and not any(_bits):
                            _samples.append((str(_ipath), _nf_idx))
                print(f"[ChestXray14] {len(_samples)} samples  classes={_active}")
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
            import torch as _t
            path, label = self.samples[idx]
            return self.transform(Image.open(path).convert("L")), _t.tensor(label, dtype=_t.long)

    return (FolderDataset, ChestXray14Dataset)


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
def _evaluate_all(MODELS, SHARED, FolderDataset, ChestXray14Dataset,
                  Generator, data_ready, device,
                  torch, nn, F, np, Image, os, Path, copy, DataLoader, mo):
    import tempfile as _tf, shutil as _sh
    from cleanfid import fid as _cfid
    from torch.utils.data import (TensorDataset as _TDS,
                                  ConcatDataset  as _CDS,
                                  random_split   as _rsplit)
    from huggingface_hub import hf_hub_download as _hf_dl
    import torchvision.models as _tvm


    def _load_ds(m):
        if m["dataset"] == "ChestX-ray14":
            return ChestXray14Dataset(
                m["data_root"], SHARED["resolution"], m["selected_classes"])
        return FolderDataset(m["data_root"], SHARED["resolution"])

    def _build_G(num_classes):
        G = Generator(
            z_dim=SHARED["z_dim"], w_dim=SHARED["w_dim"],
            embed_dim=SHARED["embed_dim"], num_classes=num_classes,
            img_channels=SHARED["img_channels"], resolution=SHARED["resolution"],
        ).to(device)
        G.requires_grad_(False)
        return G

    def _adapt(sd, model):
        ck = next(iter(sd)); mk = next(iter(model.state_dict()))
        if mk.startswith("_orig_mod.") and not ck.startswith("_orig_mod."):
            return {"_orig_mod." + k: v for k, v in sd.items()}
        if not mk.startswith("_orig_mod.") and ck.startswith("_orig_mod."):
            return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        return sd

    def _gen_to_dir(G, n, num_classes, out_dir, class_idx=None):
        bs = SHARED["batch_size"]
        saved = 0
        with torch.no_grad():
            while saved < n:
                cur = min(bs, n - saved)
                z   = torch.randn(cur, SHARED["z_dim"], device=device)
                c   = (torch.full((cur,), class_idx, dtype=torch.long, device=device)
                       if class_idx is not None
                       else torch.randint(0, num_classes, (cur,), device=device))
                imgs = G(z, c).cpu()
                for img in imgs:
                    arr = ((img.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                    Image.fromarray(arr, "L").save(os.path.join(out_dir, f"{saved:05d}.png"))
                    saved += 1

    def _ds_to_dir(ds, out_dir, limit=None):
        n = min(len(ds), limit) if limit else len(ds)
        for i in range(n):
            img_t, _ = ds[i]
            arr = ((img_t.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr, "L").save(os.path.join(out_dir, f"{i:05d}.png"))

    def _make_clf(num_classes):
        clf = _tvm.resnet18(weights=None)
        clf.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        clf.fc    = nn.Linear(clf.fc.in_features, num_classes)
        return clf.to(device)

    def _train_clf(train_loader, val_loader, num_classes, epochs=20, patience=5):
        clf = _make_clf(num_classes)
        opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
        best_val, best_state, no_improve = 0.0, None, 0
        for _ in range(epochs):
            clf.train()
            for imgs, lbls in train_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                loss = F.cross_entropy(clf(imgs), lbls)
                opt.zero_grad(); loss.backward(); opt.step()
            clf.eval()
            correct = total = 0
            with torch.no_grad():
                for imgs, lbls in val_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    correct += (clf(imgs).argmax(1) == lbls).sum().item()
                    total   += lbls.size(0)
            val_acc = correct / total
            if val_acc > best_val:
                best_val, best_state, no_improve = val_acc, copy.deepcopy(clf.state_dict()), 0
            else:
                no_improve += 1
                if no_improve >= patience: break
        clf.load_state_dict(best_state)
        return clf

    def _eval_clf(clf, loader, num_classes):
        clf.eval()
        all_preds, all_lbls = [], []
        with torch.no_grad():
            for imgs, lbls in loader:
                all_preds.append(clf(imgs.to(device)).argmax(1).cpu())
                all_lbls.append(lbls)
        preds = torch.cat(all_preds); lbls = torch.cat(all_lbls)
        acc = (preds == lbls).float().mean().item()
        f1s = []
        for c in range(num_classes):
            tp = ((preds == c) & (lbls == c)).sum().item()
            fp = ((preds == c) & (lbls != c)).sum().item()
            fn = ((preds != c) & (lbls == c)).sum().item()
            prec = tp / (tp + fp + 1e-8)
            rec  = tp / (tp + fn + 1e-8)
            f1s.append(2 * prec * rec / (prec + rec + 1e-8))
        return acc, sum(f1s) / len(f1s)

    def _loader(ds, shuffle=True):
        return DataLoader(ds, batch_size=256, shuffle=shuffle, num_workers=0)

    def _compute_is(fake_dir, n_splits=10):
        from torchvision.models import inception_v3
        import torchvision.transforms as _TF
        from torch.utils.data import DataLoader as _DL, Dataset as _DS

        _tf2 = _TF.Compose([
            _TF.Resize(299), _TF.CenterCrop(299),
            _TF.ToTensor(), _TF.Normalize([0.5]*3, [0.5]*3),
        ])
        class _ImgDs(_DS):
            def __init__(self, d):
                self._paths = sorted(Path(d).glob("*.png"))
            def __len__(self): return len(self._paths)
            def __getitem__(self, i):
                return _tf2(Image.open(self._paths[i]).convert("RGB"))

        _incep = inception_v3(weights="DEFAULT", transform_input=False).to(device)
        _incep.eval()
        _dl2 = _DL(_ImgDs(str(fake_dir)), batch_size=512, num_workers=0)
        _preds = []
        with torch.no_grad():
            for _b in _dl2:
                _preds.append(torch.softmax(_incep(_b.to(device)), 1).cpu().numpy())
        _preds = np.concatenate(_preds)
        del _incep
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _scores = []
        _sp = len(_preds) // n_splits
        for _k in range(n_splits):
            _part = _preds[_k*_sp:(_k+1)*_sp]
            _py = _part.mean(0, keepdims=True)
            _kl = _part * (np.log(_part + 1e-10) - np.log(_py + 1e-10))
            _scores.append(float(np.exp(_kl.sum(1).mean())))
        return float(np.mean(_scores))

    all_results = []

    for _m in MODELS:
        _label = _m["label"]
        print(f"\n{'='*60}\n[eval] {_label}\n{'='*60}")

        _ds = _load_ds(_m)
        _nc = _ds.num_classes
        _cn = _ds.class_names

        _G = _build_G(_nc)
        _ckpt_local = os.path.join(SHARED["ckpt_dir"], _label.replace(" ", "_").replace("—", "-"))
        os.makedirs(_ckpt_local, exist_ok=True)
        try:
            _dl   = _hf_dl(repo_id=SHARED["hf_repo_id"], filename=_m["ckpt_path"],
                            token=SHARED["hf_token"], local_dir=_ckpt_local)
            _ckpt = torch.load(_dl, map_location=device, weights_only=False)
            _G.load_state_dict(_adapt(_ckpt["G_ema"], _G))
            print(f"  checkpoint loaded (round {_ckpt.get('round', '?')})")
        except Exception as _e:
            print(f"  checkpoint load FAILED: {_e} — skipping")
            del _G
            continue
        _G.eval()

        _tmp      = Path(_tf.mkdtemp())
        _real_dir = _tmp / "real"; _fake_dir = _tmp / "fake"
        _real_dir.mkdir(); _fake_dir.mkdir()

        _n = SHARED["n_gen"]
        print(f"  writing {_n} real images…")
        _ds_to_dir(_ds, str(_real_dir), limit=_n)
        print(f"  generating {_n} fake images…")
        _gen_to_dir(_G, _n, _nc, str(_fake_dir))

        print("  FID…")
        _fid = _cfid.compute_fid(str(_real_dir), str(_fake_dir), num_workers=0, batch_size=512)
        print(f"    FID = {_fid:.2f}")

        print("  KID…")
        _kid = _cfid.compute_kid(str(_real_dir), str(_fake_dir), num_workers=0, batch_size=512)
        print(f"    KID = {_kid:.4f}")

        print("  IS…")
        _is = _compute_is(_fake_dir)
        print(f"    IS  = {_is:.2f}")

        print("  per-class KID…")
        _class_rc = {}
        _class_cnt = {}
        for _ci, _cname in enumerate(_cn):
            _rc = _tmp / f"real_{_ci}"; _rc.mkdir()
            _class_rc[_ci] = _rc; _class_cnt[_ci] = 0
        for _i in range(len(_ds)):
            _img_t, _lbl = _ds[_i]
            _ci = int(_lbl)
            if _ci in _class_rc:
                _arr = ((_img_t.squeeze().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
                Image.fromarray(_arr, "L").save(_class_rc[_ci] / f"{_class_cnt[_ci]:05d}.png")
                _class_cnt[_ci] += 1
        _pc_kid = {}
        for _ci, _cname in enumerate(_cn):
            _fc = _tmp / f"fake_{_ci}"; _fc.mkdir()
            _gen_to_dir(_G, 500, _nc, str(_fc), class_idx=_ci)
            try:
                _pc_kid[_cname] = _cfid.compute_kid(
                    str(_class_rc[_ci]), str(_fc), num_workers=0, batch_size=512)
            except Exception:
                _pc_kid[_cname] = float("nan")
            print(f"    {_cname}: {_pc_kid[_cname]:.4f}")

        print("  downstream classifier…")
        _n_ds = len(_ds)
        _n_tr = int(0.70 * _n_ds); _n_va = int(0.15 * _n_ds); _n_te = _n_ds - _n_tr - _n_va
        _real_tr, _real_va, _real_te = _rsplit(
            _ds, [_n_tr, _n_va, _n_te], generator=torch.Generator().manual_seed(42))

        _n_fake = SHARED["n_fake_per_class"]
        _fi, _fl = [], []
        with torch.no_grad():
            for _ci2 in range(_nc):
                for _s in range(0, _n_fake, 64):
                    _cur = min(64, _n_fake - _s)
                    _z   = torch.randn(_cur, SHARED["z_dim"], device=device)
                    _c   = torch.full((_cur,), _ci2, dtype=torch.long, device=device)
                    _fi.append(_G(_z, _c).cpu())
                    _fl.extend([_ci2] * _cur)
        _fake_ds = _TDS(torch.cat(_fi), torch.tensor(_fl, dtype=torch.long))

        _val_ldr  = _loader(_real_va, shuffle=False)
        _test_ldr = _loader(_real_te, shuffle=False)

        print("    Condition A (real only)…")
        _clf_A = _train_clf(_loader(_real_tr), _val_ldr, _nc)
        _acc_A, _f1_A = _eval_clf(_clf_A, _test_ldr, _nc)
        print(f"      acc={_acc_A:.3f}  f1={_f1_A:.3f}")

        print("    Condition B (fake only)…")
        _clf_B = _train_clf(_loader(_fake_ds), _val_ldr, _nc)
        _acc_B, _f1_B = _eval_clf(_clf_B, _test_ldr, _nc)
        print(f"      acc={_acc_B:.3f}  f1={_f1_B:.3f}")

        print("    Condition C (real + fake)…")
        _clf_C = _train_clf(_loader(_CDS([_real_tr, _fake_ds])), _val_ldr, _nc)
        _acc_C, _f1_C = _eval_clf(_clf_C, _test_ldr, _nc)
        print(f"      acc={_acc_C:.3f}  f1={_f1_C:.3f}")

        _sh.rmtree(_tmp)
        del _G, _clf_A, _clf_B, _clf_C
        if device.type == "cuda":
            torch.cuda.empty_cache()

        all_results.append({
            "label":     _label,
            "fid":       _fid,
            "kid":       _kid,
            "is":        _is,
            "pc_kid":    _pc_kid,
            "cls_names": _cn,
            "acc_A": _acc_A, "f1_A": _f1_A,
            "acc_B": _acc_B, "f1_B": _f1_B,
            "acc_C": _acc_C, "f1_C": _f1_C,
        })
        print(f"  [done] {_label}")

    return (all_results,)


@app.cell
def _results(all_results, mo):
    if not all_results:
        _out = mo.callout(
            mo.md("No results — evaluation cell above hasn't run yet."), kind="warn")
    else:
        _rows = "\n".join(
            f"| {r['label']} | {r['fid']:.2f} | {r['kid']:.4f} | {r['is']:.2f} | "
            f"{r['acc_A']:.3f} / {r['f1_A']:.3f} | "
            f"{r['acc_B']:.3f} / {r['f1_B']:.3f} | "
            f"{r['acc_C']:.3f} / {r['f1_C']:.3f} |"
            for r in all_results
        )
        _pc_sections = []
        for r in all_results:
            _pc_rows = "\n".join(
                f"| {cls} | {kid:.4f} |"
                for cls, kid in r["pc_kid"].items()
            )
            _pc_sections.append(mo.md(
                f"**{r['label']}**\n\n"
                f"| Class | KID ↓ |\n|---|---|\n{_pc_rows}"
            ))
        _out = mo.vstack([
            mo.md("## Evaluation Results — All Models"),
            mo.md(
                "| Model | FID ↓ | KID ↓ | IS ↑ | "
                "Cond A acc/F1 | Cond B acc/F1 | Cond C acc/F1 |\n"
                "|---|---|---|---|---|---|---|\n" + _rows
            ),
            mo.md("---\n## Per-class KID"),
            *_pc_sections,
        ])
    _out
    return ()


if __name__ == "__main__":
    app.run()
