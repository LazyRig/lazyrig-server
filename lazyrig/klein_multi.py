"""Joint conditioning with the public OpenVINO GenAI components of distilled Klein 4B and 9B."""

import math
import os
from pathlib import Path
import time

import numpy as np
import openvino as ov
import openvino_genai as genai
from PIL import Image

from .klein_profile import read_json


def _tensor(values):
    return ov.Tensor(np.ascontiguousarray(values, dtype=np.float32))


def _pack(latent):
    batch, channels, height, width = latent.shape
    patches = latent.reshape(batch, channels, height // 2, 2, width // 2, 2)
    return patches.transpose(0, 2, 4, 1, 3, 5).reshape(batch, -1, channels * 4)


def _unpack(tokens, rows, columns):
    blocks = tokens.reshape(1, rows, columns, 32, 2, 2)
    return blocks.transpose(0, 3, 1, 4, 2, 5).reshape(1, 32, rows * 2, columns * 2)


def _image_ids(rows, columns, slot):
    row, col = np.mgrid[:rows, :columns]
    coords = np.stack((np.full_like(row, slot * 10), row, col, np.zeros_like(row)), axis=-1)
    return coords.reshape(1, -1, 4).astype(np.float32)


def _sigmas(output_tokens, steps):
    # GenAI FlowMatchEulerDiscreteScheduler::compute_empirical_mu uses the output grid only.
    long_schedule = 0.00016927 * output_tokens + 0.45666666
    mu = long_schedule
    if output_tokens <= 4300:
        short_schedule = 0.0000873809524 * output_tokens + 1.89833333
        mu += (steps - 200) * (long_schedule - short_schedule) / 190
    sigmas = np.linspace(1, 1 / steps, steps, dtype=np.float32)
    exponent = np.float32(math.exp(mu))
    return np.append(exponent / (exponent + (1 / sigmas - 1)), np.float32(0))


def _prepare_rgb(tensor, width, height):
    rgb = tensor.data[0]
    h, w = rgb.shape[:2]
    scale = min(1.0, math.sqrt(width * height / (w * h)), max(width, height) / max(w, h))
    scaled_w, scaled_h = max(1, round(w * scale)), max(1, round(h * scale))
    if (scaled_w, scaled_h) != (w, h):
        with Image.fromarray(rgb) as source:
            rgb = np.asarray(source.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS))
    # Preserve the source aspect ratio; pad only the partial 16-pixel patches.
    px, py = (-scaled_w) % 16, (-scaled_h) % 16
    if px or py:
        rgb = np.pad(rgb, ((py // 2, py - py // 2), (px // 2, px - px // 2), (0, 0)), mode="edge")
    return rgb


class KleinMultiEdit:
    def __init__(self, model, device, props):
        root = Path(model["path"])
        vae = read_json(root / "vae_decoder/config.json")
        self.mean = np.asarray(vae["bn_running_mean_data"], dtype=np.float32)
        self.std = np.sqrt(
            np.asarray(vae["bn_running_var_data"], dtype=np.float32)
            + np.float32(vae.get("batch_norm_eps", 0.0001))
        )
        self.text_width = read_json(root / "transformer/config.json")["joint_attention_dim"]
        self.root = root
        self.text_path = model.get("_klein_text_path", root / "text_encoder")
        self.device = device
        self.props = props
        self.model = model
        self.staged = os.environ.get("LAZYRIG_KLEIN_STAGE_COMPONENTS") == "1"
        self.encoder = self.transformer = self.vae = None
        if not self.staged:
            self.encoder = self._load_encoder()
            self.transformer = self._load_transformer()
            self.vae = self._load_vae()
        self.details = {}

    def _load_encoder(self):
        return genai.Qwen3TextEncoder(self.text_path, self.device, **self.props)

    def _load_transformer(self):
        props = dict(self.props)
        if self.model.get("lora", {}).get("strength"):
            from .image_lora import check_files
            config = genai.AdapterConfig(genai.AdapterConfig.Mode.MODE_STATIC)
            config.add(genai.Adapter(check_files(self.model)), self.model["lora"]["strength"])
            props["adapters"] = config
        return genai.Flux2Transformer2DModel(self.root / "transformer", self.device, **props)

    def _load_vae(self, decoder_only=False):
        decoder = self.root / "vae_decoder"
        if decoder_only:
            vae = genai.AutoencoderKL(decoder, self.device, **self.props)
        else:
            vae = genai.AutoencoderKL(self.root / "vae_encoder", decoder, self.device, **self.props)
        if vae.get_vae_scale_factor() != 8:
            raise ValueError("The experiment requires a VAE with spatial scale factor 8.")
        return vae

    def _embed_prompt(self, prompt):
        encoder = self._load_encoder() if self.staged else self.encoder
        embeddings = encoder.infer(prompt, "", False, 512)
        if list(embeddings.shape) != [1, 512, self.text_width]:
            raise RuntimeError(f"Unexpected Klein prompt embedding shape {embeddings.shape}")
        # An owned tensor allows a staged worker to release the compiled encoder here.
        return _tensor(embeddings.data.copy()) if self.staged else embeddings

    def generate(
        self,
        prompt,
        images,
        *,
        width,
        height,
        num_inference_steps,
        num_images_per_prompt,
        callback,
        rng_seed,
        guidance_scale=1.0,
    ):
        from .klein_profile import REFERENCE_LIMIT

        if (
            num_images_per_prompt != 1
            or not 1 <= len(images) <= REFERENCE_LIMIT
            or width % 16
            or height % 16
        ):
            raise ValueError(
                "Unexpected reference count, batch size or patch grid for the Klein experiment."
            )
        # This profile is distilled and has no guidance embedding. Its native CFG stays off.
        rows, cols = height // 16, width // 16
        start = time.perf_counter()
        embeddings = self._embed_prompt(prompt)
        text_end = time.perf_counter()
        vae = self._load_vae() if self.staged else self.vae
        grids = []
        ref_tokens = []
        coordinates = [_image_ids(rows, cols, 0)]
        for slot, image in enumerate(images, 1):
            rgb = _prepare_rgb(image, width, height)
            gh, gw = rgb.shape[0] // 16, rgb.shape[1] // 16
            encoded = vae.encode(_tensor(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1))
            ref_tokens.append((_pack(encoded.data) - self.mean) / self.std)
            del encoded
            grids.append(
                {"width": gw * 16, "height": gh * 16, "tokens": gw * gh, "position_offset": slot * 10}
            )
            coordinates.append(_image_ids(gh, gw, slot))
        del vae
        refs = np.concatenate(ref_tokens, axis=1)
        refs_end = time.perf_counter()
        transformer = self._load_transformer() if self.staged else self.transformer
        text_ids = np.zeros((1, 512, 4), dtype=np.float32)
        text_ids[0, :, 3] = np.arange(512)
        transformer.set_hidden_states("encoder_hidden_states", embeddings)
        transformer.set_hidden_states("txt_ids", _tensor(text_ids))
        transformer.set_hidden_states("img_ids", _tensor(np.concatenate(coordinates, axis=1)))
        rng = genai.CppStdGenerator(rng_seed)
        noise = rng.randn_tensor(ov.Shape([1, 32, rows * 2, cols * 2]))
        latent = _pack(noise.data)
        schedule = _sigmas(rows * cols, num_inference_steps)
        loop_start = time.perf_counter()
        for step, (sigma, following) in enumerate(zip(schedule, schedule[1:])):
            tokens = np.concatenate((latent, refs), axis=1)
            predicted = transformer.infer(_tensor(tokens), _tensor([sigma]))
            latent = latent + (following - sigma) * predicted.data[:, : rows * cols]
            del predicted
            if not np.isfinite(latent).all():
                raise RuntimeError(f"Non-finite Klein latent in denoising step {step + 1}.")
            if callback(step, num_inference_steps, None):
                raise RuntimeError("Klein multi-reference generation cancelled.")
        loop_end = time.perf_counter()
        del transformer
        vae = self._load_vae(decoder_only=True) if self.staged else self.vae
        decode_start = time.perf_counter()
        decoded = vae.decode(_tensor(_unpack(latent * self.std + self.mean, rows, cols)))
        end = time.perf_counter()
        if decoded.data.shape != (1, height, width, 3) or decoded.data.dtype != np.uint8:
            raise RuntimeError("Klein decoder returned an unexpected image.")
        self.details = {
            "pipeline": "LazyRigKleinMultiEdit",
            "component_loading": "sequential" if self.staged else "resident",
            "text_tokens": 512,
            "target_image_tokens": rows * cols,
            "reference_grids": grids,
            "total_image_tokens": rows * cols + refs.shape[1],
            "guidance_scale": guidance_scale,
            "classifier_free_guidance": False,
            **({"lora": {"strength": self.model["lora"]["strength"], "applied": bool(self.model["lora"]["strength"]),
                        "mode": "static" if self.model["lora"]["strength"] else "off"}} if self.model.get("lora") else {}),
            "timings": {
                "text_encoder_ms": round((text_end - start) * 1000, 3),
                "reference_prepare_and_encode_ms": round((refs_end - text_end) * 1000, 3),
                "transformer_setup_ms": round((loop_start - refs_end) * 1000, 3),
                "denoising_ms": round((loop_end - loop_start) * 1000, 3),
                "decoder_setup_ms": round((decode_start - loop_end) * 1000, 3),
                "vae_decode_ms": round((end - decode_start) * 1000, 3),
            },
        }
        return decoded
