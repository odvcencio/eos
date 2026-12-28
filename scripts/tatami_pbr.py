#!/usr/bin/env python3
"""Headless Comfy-Tatami PBR material extractor for Velvet Caliber & IFF-2112.

Builds the exact 5-pass Comfy-Tatami graph from ComfyUI's native
`image_tatami_i2mat` workflow (Qwen-Image-Edit-2509 INT8 ConvRot + Marigold v2
VAEs/conditionings + 5 Tatami LoRAs at 1 Euler step), downloads outputs from
local ComfyUI, packs GoSX/Scene3D-ready PBR maps + ORM + comparison sheets, and
optionally autostart-manages ComfyUI in comfy-env.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any
from urllib import error, parse, request
import uuid

import numpy as np
from PIL import Image, ImageDraw

DIFFUSION_MODEL = "qwen_image_edit_2509_int8_convrot.safetensors"

# Exact wiring from ComfyUI image_tatami_i2mat.json:
# Each map specifies (lora, conditioning_group, vae_group, postprocess_mode | None).
MAP_SPECS: dict[str, dict[str, Any]] = {
    "basecolor": {
        "lora": "comfy_tatami_basecolor.safetensors",
        "family": "albedo",
        "postprocess": "albedo",
        "out_suffix": "_albedo.png",
        "mode": "RGB",
    },
    "normal": {
        "lora": "comfy_tatami_normal.safetensors",
        "family": "normals",
        "postprocess": "normals",
        "out_suffix": "_normal.png",
        "mode": "RGB",
    },
    "roughness": {
        "lora": "comfy_tatami_roughness.safetensors",
        "family": "albedo",
        "postprocess": None,
        "out_suffix": "_rough.png",
        "mode": "L",
    },
    "ao": {
        "lora": "comfy_tatami_ao.safetensors",
        "family": "depth",
        "postprocess": None,
        "out_suffix": "_ao.png",
        "mode": "L",
    },
    "height": {
        "lora": "comfy_tatami_height.safetensors",
        "family": "depth",
        "postprocess": "depth",
        "out_suffix": "_height.png",
        "mode": "L",
    },
}

FAMILY_ASSETS: dict[str, dict[str, str]] = {
    "albedo": {
        "cond": "marigold_v2_albedo_conditioning.safetensors",
        "vae": "marigold_v2_albedo_vae.safetensors",
    },
    "depth": {
        "cond": "marigold_v2_depth_conditioning.safetensors",
        "vae": "marigold_v2_depth_log_stage2_vae.safetensors",
    },
    "normals": {
        "cond": "marigold_v2_normals_conditioning.safetensors",
        "vae": "marigold_v2_normals_vae.safetensors",
    },
}


def build_tatami_prompt(
    comfy_image_name: str,
    prefix: str,
    maps: list[str],
    tile_x: bool = True,
    tile_y: bool = True,
    lora_strength: float = 1.0,
    kuda: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build a ComfyUI API prompt dict and return (prompt_graph, save_node_to_map)."""
    prompt: dict[str, Any] = {}
    nid = 1

    def add(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal nid
        key = str(nid)
        nid += 1
        prompt[key] = {"class_type": class_type, "inputs": inputs}
        return key

    unet_id = add("UNETLoader", {"unet_name": DIFFUSION_MODEL, "weight_dtype": "default"})
    model_id = unet_id
    if tile_x or tile_y:
        model_id = add("SeamlessTiling", {"model": [model_id, 0], "tile_x": tile_x, "tile_y": tile_y})
    model_id = add(
        "ModelSamplingAuraFlow",
        {"model": [model_id, 0], "shift": 1.73, "sampling": "img_to_img_velocity"},
    )

    noise_id = add("DisableNoise", {})
    sampler_id = add("KSamplerSelect", {"sampler_name": "euler"})
    sigmas_id = add("ManualSigmas", {"sigmas": "0.5, 0"})
    img_id = add("LoadImage", {"image": comfy_image_name})

    # Encode conditioning + tiled VAE latents only for requested families.
    needed_families: list[str] = []
    for m in maps:
        fam = MAP_SPECS[m]["family"]
        if fam not in needed_families:
            needed_families.append(fam)

    family_nodes: dict[str, dict[str, str]] = {}
    for fam in needed_families:
        assets = FAMILY_ASSETS[fam]
        cond_id = add("ConditioningLoader", {"conditioning_name": assets["cond"]})
        vae_id = add("VAELoader", {"vae_name": assets["vae"]})
        if tile_x or tile_y:
            vae_id = add("SeamlessTilingVAE", {"vae": [vae_id, 0], "tile_x": tile_x, "tile_y": tile_y})
        lat_id = add("VAEEncode", {"pixels": [img_id, 0], "vae": [vae_id, 0]})
        family_nodes[fam] = {"cond": cond_id, "vae": vae_id, "latent": lat_id}

    save_nodes: dict[str, str] = {}
    for m in maps:
        spec = MAP_SPECS[m]
        fam = family_nodes[spec["family"]]
        lora_id = add(
            "LoraLoaderModelOnly",
            {
                "model": [model_id, 0],
                "lora_name": spec["lora"],
                "strength_model": lora_strength,
            },
        )
        if kuda:
            lora_id = add("EosKudaTatami", {"model": [lora_id, 0]})
        guider_id = add(
            "BasicGuider",
            {"model": [lora_id, 0], "conditioning": [fam["cond"], 0]},
        )
        samp_id = add(
            "SamplerCustomAdvanced",
            {
                "noise": [noise_id, 0],
                "guider": [guider_id, 0],
                "sampler": [sampler_id, 0],
                "sigmas": [sigmas_id, 0],
                "latent_image": [fam["latent"], 0],
            },
        )
        if kuda:
            samp_id = add("EosKudaTatamiCheck", {"samples": [samp_id, 0], "calls": [lora_id, 1]})
        dec_id = add("VAEDecode", {"samples": [samp_id, 0], "vae": [fam["vae"], 0]})
        out_img_id = dec_id
        if spec["postprocess"] is not None:
            out_img_id = add(
                "MarigoldV2PostProcess",
                {"image": [out_img_id, 0], "prediction": spec["postprocess"]},
            )
        save_id = add(
            "SaveImage",
            {"images": [out_img_id, 0], "filename_prefix": f"{prefix}/{m}"},
        )
        save_nodes[save_id] = m

    return prompt, save_nodes


def http_json(url: str, data: dict[str, Any] | None = None, timeout: float = 30.0) -> Any:
    body = None
    headers: dict[str, str] = {}
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = request.Request(url, data=body, headers=headers)
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_png(comfy_url: str, png_bytes: bytes, filename: str) -> str:
    boundary = f"----TatamiBoundary{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n',
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n",
    ]
    payload = parts[0].encode() + parts[1].encode() + png_bytes + f"\r\n--{boundary}--\r\n".encode()
    req = request.Request(
        f"{comfy_url.rstrip('/')}/upload/image",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with request.urlopen(req, timeout=60.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return str(res["name"])


def download_output_image(comfy_url: str, info: dict[str, Any]) -> Image.Image:
    q = parse.urlencode(
        {
            "filename": info["filename"],
            "subfolder": info.get("subfolder", ""),
            "type": info.get("type", "output"),
        }
    )
    with request.urlopen(f"{comfy_url.rstrip('/')}/view?{q}", timeout=60.0) as resp:
        raw = resp.read()
    return Image.open(io.BytesIO(raw))


def is_comfy_alive(comfy_url: str) -> bool:
    try:
        http_json(f"{comfy_url.rstrip('/')}/system_stats", timeout=2.5)
        return True
    except Exception:
        return False


def start_comfy(comfy_dir: Path, comfy_py: str, port: int, vram_mode: str) -> subprocess.Popen[bytes]:
    cmd = [comfy_py, str(comfy_dir / "main.py"), "--listen", "127.0.0.1", "--port", str(port)]
    if vram_mode == "lowvram":
        cmd.append("--lowvram")
    elif vram_mode == "novram":
        cmd.append("--novram")
    elif vram_mode == "normalvram":
        cmd.append("--normalvram")
    log_path = Path("/tmp/comfy_tatami_server.log")
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(
        cmd,
        cwd=str(comfy_dir),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while time.time() - t0 < 120.0:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-1500:]
            raise RuntimeError(f"ComfyUI exited early ({proc.returncode}):\n{tail}")
        if is_comfy_alive(url):
            return proc
        time.sleep(1.0)
    raise TimeoutError("Timed out waiting 120s for ComfyUI server to start")


def stop_comfy(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass


def make_comparison_sheet(
    src_img: Image.Image,
    outputs: dict[str, Image.Image],
    out_path: Path,
    title: str,
) -> None:
    w, h = 384, 384
    panels = [
        ("INPUT", src_img.convert("RGB")),
        ("ALBEDO (BASECOLOR)", outputs["basecolor"].convert("RGB") if "basecolor" in outputs else src_img.convert("RGB")),
        ("NORMAL", outputs["normal"].convert("RGB") if "normal" in outputs else Image.new("RGB", (w, h), (128, 128, 255))),
        ("ROUGHNESS", outputs["roughness"].convert("RGB") if "roughness" in outputs else Image.new("RGB", (w, h), (128, 128, 128))),
        ("AMBIENT OCCLUSION", outputs["ao"].convert("RGB") if "ao" in outputs else Image.new("RGB", (w, h), (220, 220, 220))),
        ("HEIGHT", outputs["height"].convert("RGB") if "height" in outputs else Image.new("RGB", (w, h), (128, 128, 128))),
    ]
    pad = 12
    hdr = 34
    cols, rows = 3, 2
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * (h + 24) + (rows + 1) * pad + hdr), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 10), title, fill=(235, 240, 248))
    for idx, (label, im) in enumerate(panels):
        c, r = idx % cols, idx // cols
        x0 = pad + c * (w + pad)
        y0 = hdr + pad + r * (h + 24 + pad)
        resized = im.resize((w, h), Image.Resampling.BILINEAR)
        sheet.paste(resized, (x0, y0))
        draw.text((x0 + 4, y0 + h + 4), label, fill=(205, 215, 230))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def make_tile2x2_sheet(outputs: dict[str, Image.Image], out_path: Path, stem: str) -> None:
    keys = [k for k in ("basecolor", "normal", "roughness", "height") if k in outputs]
    if not keys:
        return
    tile = 192
    cell = tile * 2
    pad = 12
    hdr = 30
    sheet = Image.new("RGB", (len(keys) * cell + (len(keys) + 1) * pad, cell + 24 + pad * 2 + hdr), (16, 18, 24))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 8), f"{stem} - 2x2 Seamless Tile Check", fill=(235, 240, 248))
    for idx, k in enumerate(keys):
        x0 = pad + idx * (cell + pad)
        y0 = hdr + pad
        im = outputs[k].convert("RGB").resize((tile, tile), Image.Resampling.BILINEAR)
        for ty in range(2):
            for tx in range(2):
                sheet.paste(im, (x0 + tx * tile, y0 + ty * tile))
        draw.text((x0 + 4, y0 + cell + 4), f"{k.upper()} 2x2", fill=(205, 215, 230))
    sheet.save(out_path)


def run_image(
    comfy_url: str,
    src_path: Path,
    out_dir: Path,
    profile: str,
    maps: list[str],
    tile_x: bool,
    tile_y: bool,
    work_size: int | None,
    timeout_s: float,
    kuda: bool = False,
) -> dict[str, Any]:
    src_img = Image.open(src_path).convert("RGB")
    orig_w, orig_h = src_img.size

    # Pick inference resolution cleanly aligned to 16px (and optionally capped to work_size).
    inf_w, inf_h = orig_w, orig_h
    if work_size and max(inf_w, inf_h) != work_size:
        scale = work_size / max(inf_w, inf_h)
        inf_w = max(64, int(round(inf_w * scale / 16)) * 16)
        inf_h = max(64, int(round(inf_h * scale / 16)) * 16)
    else:
        inf_w = max(64, ((inf_w + 15) // 16) * 16)
        inf_h = max(64, ((inf_h + 15) // 16) * 16)

    inf_img = src_img if (inf_w, inf_h) == (orig_w, orig_h) else src_img.resize((inf_w, inf_h), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    inf_img.save(buf, format="PNG")
    up_name = f"tatami_in_{src_path.stem}_{uuid.uuid4().hex[:8]}.png"
    uploaded = upload_png(comfy_url, buf.getvalue(), up_name)

    stem = src_path.stem
    if stem.endswith("_albedo"):
        base_stem = stem[: -len("_albedo")]
    else:
        base_stem = stem

    prompt, save_nodes = build_tatami_prompt(
        comfy_image_name=uploaded,
        prefix=f"tatami_{profile}_{base_stem}",
        maps=maps,
        tile_x=tile_x,
        tile_y=tile_y,
        kuda=kuda,
    )
    client_id = uuid.uuid4().hex
    queued = http_json(f"{comfy_url.rstrip('/')}/prompt", {"prompt": prompt, "client_id": client_id})
    prompt_id = queued["prompt_id"]

    t0 = time.time()
    hist_entry: dict[str, Any] | None = None
    while time.time() - t0 < timeout_s:
        hist = http_json(f"{comfy_url.rstrip('/')}/history/{prompt_id}")
        if prompt_id in hist:
            hist_entry = hist[prompt_id]
            break
        time.sleep(0.5)
    if hist_entry is None:
        raise TimeoutError(f"ComfyUI timed out on {src_path.name} ({prompt_id})")
    status = hist_entry.get("status", {})
    if status.get("status_str") == "error":
        raise RuntimeError(f"ComfyUI workflow error for {src_path.name}: {json.dumps(status)}")

    item_dir = out_dir / base_stem
    item_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, Image.Image] = {}
    stats: dict[str, Any] = {
        "input": str(src_path),
        "orig_size": [orig_w, orig_h],
        "infer_size": [inf_w, inf_h],
        "elapsed_sec": round(time.time() - t0, 2),
        "maps": {},
    }

    outputs_meta = hist_entry.get("outputs", {})
    if kuda:
        checks = [node_id for node_id, node in prompt.items() if node["class_type"] == "EosKudaTatamiCheck"]
        counts = {}
        for node_id, name in zip(checks, maps, strict=True):
            record = outputs_meta.get(node_id, {})
            counts[name] = {op: int(record.get(op, [0])[0]) for op in ("modulate", "gate")}
            if min(counts[name].values()) <= 0:
                raise RuntimeError(f"Missing Kuda modulation or gate calls for {name}")
        stats["kuda"] = counts
    for sid, m in save_nodes.items():
        node_out = outputs_meta.get(sid, {})
        imgs = node_out.get("images", [])
        if not imgs:
            raise RuntimeError(f"No output image for {base_stem}/{m} (node {sid})")
        im = download_output_image(comfy_url, imgs[0])
        if im.size != (orig_w, orig_h):
            im = im.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        spec = MAP_SPECS[m]
        im = im.convert(spec["mode"])
        arr = np.asarray(im, dtype=np.float32)
        assert np.all(np.isfinite(arr)), f"Non-finite values in {base_stem}/{m}"
        rendered[m] = im
        out_file = item_dir / f"{base_stem}{spec['out_suffix']}"
        im.save(out_file)
        stats["maps"][m] = {
            "file": str(out_file),
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std()), 2),
        }

    # Pack ORM texture (R=AO, G=Roughness, B=Height) for single-sample game shaders.
    if all(k in rendered for k in ("ao", "roughness", "height")):
        ao_arr = np.asarray(rendered["ao"].convert("L"), dtype=np.uint8)
        r_arr = np.asarray(rendered["roughness"].convert("L"), dtype=np.uint8)
        h_arr = np.asarray(rendered["height"].convert("L"), dtype=np.uint8)
        orm = Image.fromarray(np.stack([ao_arr, r_arr, h_arr], axis=-1))
        orm_path = item_dir / f"{base_stem}_orm.png"
        orm.save(orm_path)
        stats["orm"] = str(orm_path)

    # Save source copy for paired teacher training.
    src_img.save(item_dir / f"{base_stem}_input.png")

    comp_path = item_dir / f"{base_stem}_comparison.png"
    make_comparison_sheet(src_img, rendered, comp_path, f"Comfy-Tatami [{profile}] :: {base_stem} ({orig_w}x{orig_h})")
    stats["comparison"] = str(comp_path)

    if tile_x and tile_y:
        tile_path = item_dir / f"{base_stem}_tile2x2.png"
        make_tile2x2_sheet(rendered, tile_path, base_stem)
        stats["tile2x2"] = str(tile_path)

    (item_dir / "manifest.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats


def main() -> int:
    p = argparse.ArgumentParser(description="Run Comfy-Tatami PBR extraction for Velvet Caliber & IFF-2112")
    p.add_argument("--input", nargs="+", required=True, help="Input image files")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--profile", choices=["velvet-caliber", "iff-2112", "generic"], default="generic")
    p.add_argument("--maps", default="basecolor,normal,roughness,ao,height", help="Comma-separated PBR maps")
    p.add_argument("--comfy-dir", default="/home/draco/comfy/ComfyUI")
    p.add_argument("--comfy-py", default="/home/draco/miniconda3/envs/comfy-env/bin/python")
    p.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    p.add_argument("--autostart", action="store_true", help="Start local ComfyUI if not already listening")
    p.add_argument("--vram-mode", choices=["default", "normalvram", "lowvram", "novram"], default="lowvram")
    p.add_argument("--no-tile", action="store_true", help="Disable seamless tiling for UV atlases")
    p.add_argument("--work-size", type=int, default=512, help="Inference max dimension (multiple of 16, 0=keep native)")
    p.add_argument("--timeout", type=float, default=240.0)
    p.add_argument("--kuda", action="store_true", help="Use the Eos Kuda custom node for Qwen-Image blocks (Linux CUDA SM80+)")
    p.add_argument("--dry-run", action="store_true", help="Validate prompt graph and exit without GPU execution")
    args = p.parse_args()

    maps = [m.strip() for m in args.maps.split(",") if m.strip()]
    for m in maps:
        if m not in MAP_SPECS:
            raise SystemExit(f"Unknown map {m!r}; valid: {list(MAP_SPECS)}")

    inputs = [Path(x) for x in args.input]
    for ip in inputs:
        if not ip.is_file():
            raise SystemExit(f"Input file not found: {ip}")

    tile_x = not args.no_tile
    tile_y = not args.no_tile

    if args.dry_run:
        prompt, saves = build_tatami_prompt(inputs[0].name, f"tatami_{args.profile}", maps, tile_x=tile_x, tile_y=tile_y, kuda=args.kuda)
        print(json.dumps({"node_count": len(prompt), "save_nodes": saves, "sample_prompt": prompt}, indent=2))
        return 0

    proc: subprocess.Popen[bytes] | None = None
    try:
        if not is_comfy_alive(args.comfy_url):
            if not args.autostart:
                raise SystemExit(f"ComfyUI is not running at {args.comfy_url} (pass --autostart)")
            port = parse.urlparse(args.comfy_url).port or 8188
            print(f"Starting ComfyUI on port {port} ({args.vram_mode})...", flush=True)
            proc = start_comfy(Path(args.comfy_dir), args.comfy_py, port, args.vram_mode)

        if args.kuda:
            for node in ("EosKudaTatami", "EosKudaTatamiCheck"):
                if node not in http_json(f"{args.comfy_url.rstrip('/')}/object_info/{node}"):
                    raise SystemExit(f"ComfyUI is missing {node}. Install scripts/comfyui_eos_kuda and restart ComfyUI.")

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        all_stats = []
        work_size = args.work_size if args.work_size > 0 else None
        for ip in inputs:
            print(f"[{args.profile}] Running Comfy-Tatami on {ip.name}...", flush=True)
            st = run_image(args.comfy_url, ip, out_dir, args.profile, maps, tile_x, tile_y, work_size, args.timeout, kuda=args.kuda)
            all_stats.append(st)
            print(f"  done in {st['elapsed_sec']}s -> {st['comparison']}", flush=True)

        (out_dir / f"summary_{args.profile}.json").write_text(json.dumps(all_stats, indent=2) + "\n", encoding="utf-8")
        print(f"TATAMI_{args.profile.upper().replace('-', '_')}_COMPLETE", flush=True)
        return 0
    finally:
        stop_comfy(proc)


if __name__ == "__main__":
    raise SystemExit(main())
