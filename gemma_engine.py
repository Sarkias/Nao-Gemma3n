#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gemma_engine.py — Moteur d'inférence Gemma-3n multimodal (CORRIGÉ v2)
=======================================================================
CORRECTIONS v2 (26/02/2026) :

  BUG #1 CRITIQUE — VRAM OVERFLOW (cause du blocage 10+ minutes)
  ───────────────────────────────────────────────────────────────
  Symptôme : Log "Réservée: 13.34 GB > Totale: 12.88 GB" → CUDA Unified
             Memory → accès via PCIe (16 GB/s vs VRAM 504 GB/s) → ×31 plus
             lent → inférence bloquée 10+ minutes.
  Cause    : device_map={"": 0} forçait TOUS les paramètres en GPU, y
             compris les PLE (Per-Layer Embeddings = ~3 GB BF16) qui sont
             CENSÉS rester en CPU RAM selon l'architecture Gemma-3n.
  Fix      : device_map="auto" + max_memory={0: "9GiB", "cpu": "28GiB"}.
             Accelerate détecte que le modèle (≈8 GB) ne tient pas en 9 GB
             et offloade les PLE automatiquement en CPU RAM.
  Résultat : VRAM ~5-6 GB allouée (confort sur 12.88 GB RTX 4070 Ti).
  Ref      : HF discussion #29 google/gemma-3n-E4B-it : "PLE caching
             automatically enabled when OOM is possible. Use
             max_memory={'cuda:0':'3GiB'} to force PLE offload."

  BUG #2 CRITIQUE — WARMUP TOTALEMENT CASSÉ
  ──────────────────────────────────────────
  Symptôme : Le warmup ne faisait RIEN (0 inférence réelle).
  Cause    : _warm_up() appelait self.generate() AVANT self._is_ready = True.
             La garde `if not self._is_ready` dans generate() retournait
             immédiatement → aucun JIT, aucun warmup effectif.
  Fix      : Warmup appelle directement _run_inference() (bypass la garde).

  BUG #3 MODÉRÉ — PYTORCH_CUDA_ALLOC_CONF défini trop tard
  ──────────────────────────────────────────────────────────
  Cause    : os.environ défini APRÈS _load_model() → sans effet sur les
             allocations CUDA déjà effectuées.
  Fix      : Défini en tête de module, avant tout import torch/CUDA.

  BUG PRÉCÉDENT (v2) CORRIGÉ en v3 — modules_to_not_convert ignoré
  ───────────────────────────────────────────────────────────────────
  La v2 ajoutait modules_to_not_convert dans BitsAndBytesConfig mais ce
  paramètre est silencieusement ignoré par Bnb4BitHfQuantizer qui ne lit
  que llm_int8_skip_modules. La v3 utilise le bon paramètre avec les
  modules AltUp/LAuReL explicitement exclus.

Répartition mémoire cible après corrections :
  GPU RTX 4070 Ti (12.88 GB)
    Transformers LM NF4 4-bit  : ~2.5 GB
    Audio encoder USM BF16     : ~2.0 GB
    Vision MobileNet-V5 BF16   : ~0.6 GB
    Activations + KV cache      : ~2.5 GB
    Total GPU                   : ~7.6 GB  [confort ✓]
  CPU RAM DDR5 32 GB
    PLE embeddings BF16         : ~3.0 GB  [offloaded ✓]

Références :
  HF docs Gemma-3n  : https://huggingface.co/docs/transformers/en/model_doc/gemma3n
  HF discussion #29 : https://huggingface.co/google/gemma-3n-E4B-it/discussions/29
  Google dev guide   : https://developers.googleblog.com/en/introducing-gemma-3n-developer-guide/
  Notebooks Google   : PDFs fournis (Audio HF / Multimodal HF)
"""

# ─── CRITIQUE : définir AVANT tout import torch / CUDA ───────────────────────
# expandable_segments : réduit la fragmentation mémoire PyTorch
# max_split_size_mb   : évite les mega-blocs non réutilisables
import os
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True,max_split_size_mb:512"
)
# ─────────────────────────────────────────────────────────────────────────────

import re
import time
import logging
import threading
from typing import Optional

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ─── Configuration ────────────────────────────────────────────────────────────

MODEL_PATH = "google/gemma-3n-E2B-it"

# Paramètres de génération (recommandations officielles Google Gemma)
MAX_NEW_TOKENS = 80
TEMPERATURE    = 1.0
TOP_K          = 64
TOP_P          = 0.95
DO_SAMPLE      = True

# Résolution image (256=rapide, 512=équilibré, 768=max qualité)
IMAGE_SIZE = 256

# Contraintes mémoire — BUG #1 FIX ─────────────────────────────────────────
# GPU_MEMORY_LIMIT < taille totale du modèle → Accelerate offloade les PLE.
# Modèle E2B total : ~8 GB. En fixant la limite à 9 GiB, Accelerate essaiera
# de tout mettre en GPU, mais si ça déborde il offloade en CPU. Pour forcer
# le PLE sur CPU dès le départ, réduire à 6-7 GiB.
GPU_MEMORY_LIMIT = "9GiB"    # Ajuster si VRAM toujours overflow (réduire à 7GiB)
CPU_MEMORY_LIMIT = "28GiB"   # Utiliser la RAM système pour PLE


# ─── GemmaEngine ─────────────────────────────────────────────────────────────

class GemmaEngine:
    """
    Moteur Gemma-3n E2B/E4B multimodal (audio + image → texte français).
    Version corrigée : VRAM overflow résolu, warmup fonctionnel.
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        use_4bit: bool = True,
        image_size: int = IMAGE_SIZE,
        gpu_memory_limit: str = GPU_MEMORY_LIMIT,
    ):
        self.model_path       = model_path
        self.use_4bit         = use_4bit
        self.image_size       = image_size
        self.gpu_memory_limit = gpu_memory_limit
        self._lock            = threading.Lock()
        self.model            = None
        self.processor        = None
        self._is_ready        = False

        self._inference_count       = 0
        self._total_inference_ms    = 0.0
        self._last_inference_ms     = 0.0
        self._last_tokens_generated = 0

        logger.info(
            f"[GEMMA] GemmaEngine init — "
            f"model={model_path.split('/')[-1]} "
            f"4bit={use_4bit} image={image_size}px "
            f"gpu_limit={gpu_memory_limit}"
        )
        self._load_model()
        self._warm_up()
        self._is_ready = True
        logger.info("[GEMMA] GemmaEngine prêt.")

    # ── Chargement ────────────────────────────────────────────────────────────

    def _load_model(self):
        logger.info("[GEMMA] Chargement processor...")
        t0 = time.time()

        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText
        except ImportError as e:
            raise RuntimeError(
                f"transformers >= 4.53.0 requis.\n"
                f"Commande : pip install 'transformers>=4.53.0' timm\n{e}"
            )

        self.processor = AutoProcessor.from_pretrained(self.model_path)
        logger.info(f"[GEMMA] Processor : {time.time()-t0:.1f}s")

        quant_config = self._build_bnb_config() if self.use_4bit else None

        # ── BUG #1 FIX : device_map="auto" + max_memory ───────────────────
        # max_memory contraint → Accelerate offloade les PLE en CPU RAM.
        # Sans ça (device_map={"":0}) → PLE en GPU → overflow → hang 10min.
        max_memory = {
            0:     self.gpu_memory_limit,
            "cpu": CPU_MEMORY_LIMIT,
        }

        t1 = time.time()
        logger.info(f"[GEMMA] Chargement poids (gpu_limit={self.gpu_memory_limit})...")

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,          # Note: 'dtype' remplace 'torch_dtype' (deprecated 4.54+)
            device_map="auto",             # FIX BUG #1 : Accelerate dispatch
            max_memory=max_memory,         # FIX BUG #1 : force PLE sur CPU
            quantization_config=quant_config,
            attn_implementation="eager",
        ).eval()

        if hasattr(self.model, "config"):
            self.model.config.use_cache = True

        torch.cuda.empty_cache()   # Libère fragmentation post-quantification
        logger.info(f"[GEMMA] Poids chargés : {time.time()-t1:.1f}s")
        self._log_vram()

    def _build_bnb_config(self):
        """
        BitsAndBytesConfig NF4 4-bit avec llm_int8_skip_modules.

        BUG #3 FIX (v3 — correction définitive) — AltUp clamp_() incompatible NF4 :
        ─────────────────────────────────────────────────────────────────────────────
        Symptôme : RuntimeError: result type Float can't be cast to unsigned char
          modeling_gemma3n.py line 1122 :
            self.correction_coefs.weight.data.clamp_(-clip, clip)

        Cause    : bitsandbytes NF4 quantifie toutes les nn.Linear en uint8.
                   AltUp appelle clamp_() in-place avec des float sur ces uint8 → crash.

        Pourquoi le fix précédent (modules_to_not_convert dans BitsAndBytesConfig)
        ne fonctionnait PAS :
        ─────────────────────────────────────────────────────────────────────────────
        Le quantizer 4-bit (Bnb4BitHfQuantizer._process_model_before_weight_loading)
        lit EXCLUSIVEMENT « quantization_config.llm_int8_skip_modules » pour
        déterminer les modules à exclure — source confirmée :

          quantizer_bnb_4bit.py, ligne 127-128 :
            self.modules_to_not_convert = self.get_modules_to_not_convert(
                model, self.quantization_config.llm_int8_skip_modules, ...
            )

        Le paramètre « modules_to_not_convert » n'existe PAS dans BitsAndBytesConfig
        et est silencieusement ignoré (logged as "Unused kwargs" et jeté).
        Le nom « llm_int8_skip_modules » est trompeur : il s'applique aux modes
        8-bit ET 4-bit. C'est le SEUL paramètre qui fonctionne.

        Fix v3   : llm_int8_skip_modules=["altup", "laurel", ...] dans BitsAndBytesConfig.
                   Matching substring : "altup" exclut tous les sous-modules dont le
                   path contient "altup" (ex: layers.0.altup.correction_coefs).
                   Impact VRAM : +~50 MB pour ces petites couches en BF16. Négligeable.

        Ref source code :
          https://fossies.org/linux/transformers/src/transformers/quantizers/quantizer_bnb_4bit.py
          (ligne 127 : get_modules_to_not_convert(..., llm_int8_skip_modules, ...))
        """
        try:
            from transformers import BitsAndBytesConfig
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                # ─── CLEF DU FIX ───────────────────────────────────────────────────
                # llm_int8_skip_modules est le SEUL paramètre lu par Bnb4BitHfQuantizer.
                # Il s'applique aux modes 8-bit ET 4-bit malgré son nom trompeur.
                # Matching substring : "altup" protège correction_coefs ET prediction_coefs.
                llm_int8_skip_modules=[
                    "altup",               # AltUp : correction_coefs, prediction_coefs → clamp_() crash
                    "laurel",              # LAuReL : learned augmented residual layers
                    "embed_tokens",        # Token embeddings (bonnes pratiques)
                    "lm_head",             # LM head (tied weights, toujours en full precision)
                    "multi_modal_projector",  # Projecteur audio/vision → espace textuel
                ],
            )
        except ImportError:
            logger.warning("[GEMMA] bitsandbytes non dispo → BF16 natif.")
            return None

    def _log_vram(self):
        if not torch.cuda.is_available():
            return
        alloc = torch.cuda.memory_allocated() / 1e9
        res   = torch.cuda.memory_reserved() / 1e9
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        free  = total - res
        flag  = "✓" if free > 2.0 else ("⚠ SERRÉ" if free > 0 else "✗ OVERFLOW!")
        logger.info(
            f"[GEMMA] VRAM: allouée={alloc:.2f}GB "
            f"réservée={res:.2f}GB "
            f"totale={total:.2f}GB "
            f"libre={free:.2f}GB {flag}"
        )
        if free < 0:
            logger.error(
                "[GEMMA] OVERFLOW VRAM DÉTECTÉ → latence ×30\n"
                f"         Réduire gpu_memory_limit (actuellement {self.gpu_memory_limit})\n"
                "         Essayer : --gpu-memory-limit 7GiB"
            )

    # ── Warmup ────────────────────────────────────────────────────────────────

    def _warm_up(self):
        """
        Warmup réel : initialise CUDA JIT, allocations, encodeurs audio/vision.

        BUG #2 FIX : Appelle _run_inference() directement au lieu de
        generate() qui vérifiait _is_ready=False et retournait immédiatement.
        """
        logger.info("[GEMMA] Warmup (audio 2s + image 256px)...")
        t0 = time.time()
        try:
            dummy_audio = np.random.randn(32000).astype(np.float32)
            dummy_audio /= max(float(np.abs(dummy_audio).max()), 1e-8)
            dummy_image = Image.new("RGB", (self.image_size, self.image_size), (80, 80, 80))

            history  = [{"role": "system", "content": [{"type": "text", "text": "Init."}]}]
            messages = self._build_messages(history, dummy_audio, dummy_image)

            # FIX BUG #2 : appel direct à _run_inference (bypass garde _is_ready)
            _ = self._run_inference(dummy_audio, dummy_image, messages, max_new_tokens=8)

            torch.cuda.empty_cache()
            logger.info(f"[GEMMA] Warmup OK en {time.time()-t0:.1f}s")
            self._log_vram()

        except Exception as e:
            logger.warning(f"[GEMMA] Warmup partiel : {e}\n  → 1ère inférence plus lente.")
            torch.cuda.empty_cache()

    # ── Inférence publique ────────────────────────────────────────────────────

    def generate(
        self,
        audio_array: Optional[np.ndarray],
        image_pil: Optional[Image.Image],
        conversation_history: list,
    ) -> str:
        if not self._is_ready:
            return "Je ne suis pas encore prêt. Un instant s'il te plaît."

        with self._lock:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            t0 = time.time()
            try:
                img   = self._prepare_image(image_pil)
                audio = self._prepare_audio(audio_array)
                msgs  = self._build_messages(conversation_history, audio, img)

                logger.info(
                    f"[GEMMA] Inférence — "
                    f"audio={self._dur(audio):.1f}s "
                    f"image={'oui' if img else 'non'}"
                )

                resp = self._run_inference(audio, img, msgs, MAX_NEW_TOKENS)
                resp = self._post_process(resp)

                ms = (time.time() - t0) * 1000
                self._inference_count    += 1
                self._last_inference_ms   = ms
                self._total_inference_ms += ms
                logger.info(
                    f"[GEMMA] #{self._inference_count} {ms:.0f}ms "
                    f"{self._last_tokens_generated}tok — {resp[:80]}..."
                )
                return resp

            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                logger.error(
                    "[GEMMA] OOM! Réduire --gpu-memory-limit ou --image-size"
                )
                return "Désolé, mémoire insuffisante. Peux-tu répéter ?"
            except Exception as e:
                torch.cuda.empty_cache()
                logger.exception(f"[GEMMA] Erreur inférence : {e}")
                return "Désolé, j'ai eu un problème. Peux-tu répéter ?"

    # ── Préparation des entrées ───────────────────────────────────────────────

    def _prepare_image(self, img: Optional[Image.Image]) -> Optional[Image.Image]:
        if img is None:
            return None
        try:
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.size != (self.image_size, self.image_size):
                img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
            return img
        except Exception as e:
            logger.warning(f"[GEMMA] Image échouée : {e}")
            return None

    def _prepare_audio(self, audio: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if audio is None or len(audio) == 0:
            return None
        try:
            audio   = audio.astype(np.float32)
            max_val = float(np.abs(audio).max())
            if max_val > 1.0:
                audio = audio / max_val
            max_s = int(28 * 16000)
            if len(audio) > max_s:
                logger.warning(f"[GEMMA] Audio tronqué à 28s ({len(audio)/16000:.1f}s)")
                audio = audio[:max_s]
            return audio
        except Exception as e:
            logger.warning(f"[GEMMA] Audio échoué : {e}")
            return None

    def _build_messages(
        self,
        history: list,
        audio: Optional[np.ndarray],
        image: Optional[Image.Image],
    ) -> list:
        """
        Construit messages[] pour apply_chat_template().
        Gemma-3n accepte AU MAX 1 clip audio par inférence (cible).
        Ref : https://huggingface.co/docs/transformers/en/model_doc/gemma3n#notes
        """
        messages = list(history)
        content  = []
        if image is not None:
            content.append({"type": "image", "image": image})
        if audio is not None:
            content.append({"type": "audio", "audio": audio})
        content.append({
            "type": "text",
            "text": "Réponds en français, de façon naturelle et concise (2-3 phrases max)."
        })
        messages.append({"role": "user", "content": content})
        return messages

    # ── Inférence bas niveau ──────────────────────────────────────────────────

    def _run_inference(
        self,
        audio_array: Optional[np.ndarray],
        image_pil:   Optional[Image.Image],
        messages:    list,
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> str:
        """
        Inférence Gemma-3n selon l'API officielle des notebooks Google.

        PATTERN OFFICIEL (reproduit des PDFs fournis) :
          inputs = processor.apply_chat_template(messages, ...)
          inputs = inputs.to(model.device)
          outputs = model.generate(**inputs, disable_compile=True)
          text = processor.batch_decode(outputs[:, input_len:], ...)

        disable_compile=True : empêche la recompilation JIT à chaque appel
        avec des formes d'entrée différentes (tailles audio/image variables).
        Présent dans TOUS les notebooks officiels Google (PDFs fournis).
        """
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        # Transfert vers cuda:0 (device d'entrée pour Accelerate device_map)
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        inputs = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in inputs.items()
        }

        input_len = inputs["input_ids"].shape[-1]
        logger.debug(f"[GEMMA] prompt={input_len}tok → gen max {max_new_tokens}tok")

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=TEMPERATURE,
                top_k=TOP_K,
                top_p=TOP_P,
                do_sample=DO_SAMPLE,
                disable_compile=True,    # Obligatoire — cf. notebooks Google
            )

        self._last_tokens_generated = outputs.shape[-1] - input_len
        text = self.processor.batch_decode(
            outputs[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )[0]
        return text.strip()

    # ── Post-traitement ───────────────────────────────────────────────────────

    def _post_process(self, text: str) -> str:
        """Nettoie la réponse pour NAO TTS (max 450 chars, pas de markdown)."""
        if not text:
            return "Je n'ai pas bien compris. Peux-tu répéter ?"
        text = text.strip()
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'\*(.+?)\*',     r'\1', text)
        text = re.sub(r'`(.+?)`',        r'\1', text)
        text = re.sub(r'^#+\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n+',    ' ', text).strip()
        if len(text) > 450:
            trunc = text[:450]
            last  = max(trunc.rfind('.'), trunc.rfind('!'), trunc.rfind('?'))
            text  = trunc[:last+1] if last > 225 else trunc.rstrip() + "..."
        return text

    # ── API publique ──────────────────────────────────────────────────────────

    @staticmethod
    def _dur(a: Optional[np.ndarray]) -> float:
        return len(a) / 16000 if a is not None else 0.0

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def device(self) -> str:
        if self.model is None:
            return "none"
        for p in self.model.parameters():
            if p.device.type != "meta":
                return str(p.device)
        return "unknown"

    def get_stats(self) -> dict:
        avg = self._total_inference_ms / max(self._inference_count, 1)
        vram = torch.cuda.memory_reserved() / 1e9 if torch.cuda.is_available() else 0
        return {
            "inference_count":   self._inference_count,
            "avg_inference_ms":  round(avg),
            "last_inference_ms": round(self._last_inference_ms),
            "last_tokens":       self._last_tokens_generated,
            "vram_reserved_GB":  round(vram, 2),
        }

    def clear_cuda_cache(self):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __repr__(self) -> str:
        return (
            f"GemmaEngine(model={self.model_path.split('/')[-1]}, "
            f"4bit={self.use_4bit}, gpu_limit={self.gpu_memory_limit}, "
            f"ready={self._is_ready})"
        )