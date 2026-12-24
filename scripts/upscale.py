"""CPU Real-ESRGAN (realesr-general-x4v3 / SRVGGNetCompact) frame upscaler.

Usage: python upscale.py <in_dir> <out_dir> <target_w> <target_h>
Reads PNG frames from in_dir, upscales x4 with the compact SR net,
resizes to exactly target_w x target_h, writes PNGs to out_dir.
"""
import os, sys, time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SRVGGNetCompact(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for m in self.body:
            out = m(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


def load_model(weights_path):
    model = SRVGGNetCompact()
    sd = torch.load(weights_path, map_location="cpu")
    if "params" in sd:
        sd = sd["params"]
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def upscale_frame(model, img_bgr, tile=384, pad=16):
    """Tile-based x4 upscale to keep memory bounded."""
    img = img_bgr.astype(np.float32) / 255.0
    img = torch.from_numpy(np.transpose(img[:, :, ::-1].copy(), (2, 0, 1))).unsqueeze(0)
    _, _, h, w = img.shape
    out = torch.zeros(1, 3, h * 4, w * 4)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            py0, px0 = max(y0 - pad, 0), max(x0 - pad, 0)
            py1, px1 = min(y1 + pad, h), min(x1 + pad, w)
            patch = img[:, :, py0:py1, px0:px1]
            up = model(patch)
            oy0, ox0 = (y0 - py0) * 4, (x0 - px0) * 4
            out[:, :, y0 * 4:y1 * 4, x0 * 4:x1 * 4] = up[
                :, :, oy0:oy0 + (y1 - y0) * 4, ox0:ox0 + (x1 - x0) * 4
            ]
    arr = out.squeeze(0).clamp_(0, 1).numpy()
    arr = (np.transpose(arr, (1, 2, 0))[:, :, ::-1] * 255.0).round().astype(np.uint8)
    return arr


def main():
    in_dir, out_dir, tw, th = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    model = load_model("realesr-general-x4v3.pth")
    frames = sorted(f for f in os.listdir(in_dir) if f.endswith(".png"))
    if not frames:
        sys.exit(f"no .png frames in {in_dir}")
    print(f"{len(frames)} frames -> {tw}x{th}", flush=True)
    t0 = time.time()
    for i, name in enumerate(frames):
        img = cv2.imread(os.path.join(in_dir, name), cv2.IMREAD_COLOR)
        if img is None:
            sys.exit(f"cannot read frame {name}")
        up = upscale_frame(model, img)
        if (up.shape[1], up.shape[0]) != (tw, th):
            up = cv2.resize(up, (tw, th), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(os.path.join(out_dir, name), up, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            sys.exit(f"cannot write frame {name}")
        if i % 10 == 0:
            el = time.time() - t0
            print(f"[{i+1}/{len(frames)}] {el:.0f}s elapsed, {el/(i+1):.1f}s/frame", flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
