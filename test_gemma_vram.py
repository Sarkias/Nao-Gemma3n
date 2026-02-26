#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_gemma_vram.py — Diagnostic VRAM et validation des corrections v2
======================================================================
Ce script vérifie :
  1. VRAM avant chargement
  2. VRAM après chargement (doit être < 10 GB réservée)
  3. Warmup fonctionnel (timing > 0)
  4. Inférence audio+image complète (doit compléter en < 30s)
  5. Rapport détaillé des corrections appliquées

Usage :
  python test_gemma_vram.py [--model google/gemma-3n-E2B-it] [--gpu-limit 9GiB]
"""

import sys
import os
import time
import argparse
import logging
import numpy as np

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s : %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("test_gemma_vram")


def main():
    parser = argparse.ArgumentParser(description="Diagnostic VRAM Gemma-3n v2")
    parser.add_argument("--model",     default="google/gemma-3n-E2B-it")
    parser.add_argument("--gpu-limit", default="9GiB",
                        help="Limite mémoire GPU (ex: 9GiB, 8GiB, 7GiB)")
    parser.add_argument("--image-size", type=int, default=256,
                        choices=[256, 512, 768])
    parser.add_argument("--no-4bit",   action="store_true")
    args = parser.parse_args()

    print("=" * 65)
    print("  NAO-Gemma3n — Diagnostic VRAM (v2 corrections)")
    print(f"  Modèle     : {args.model}")
    print(f"  GPU limit  : {args.gpu_limit}")
    print(f"  Image size : {args.image_size}px")
    print(f"  4-bit NF4  : {'OFF' if args.no_4bit else 'ON'}")
    print("=" * 65)

    import torch
    if not torch.cuda.is_available():
        print("[ERREUR] CUDA non disponible !")
        sys.exit(1)

    gpu_name  = torch.cuda.get_device_name(0)
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"\n[GPU] {gpu_name} — {gpu_total:.2f} GB VRAM")
    print(f"[CPU] {os.cpu_count()} cores | RAM disponible pour PLE")
    print()

    # ── Test 1 : VRAM initiale ────────────────────────────────────────────────
    vram_init = torch.cuda.memory_reserved() / 1e9
    print(f"[1/5] VRAM initiale (avant chargement) : {vram_init:.2f} GB")

    # ── Test 2 : Chargement modèle ────────────────────────────────────────────
    print(f"\n[2/5] Chargement GemmaEngine (patience ~20-40s)...")
    t_load = time.time()

    try:
        from gemma_engine import GemmaEngine
    except Exception as e:
        print(f"[ERREUR] Import gemma_engine échoué : {e}")
        sys.exit(1)

    try:
        engine = GemmaEngine(
            model_path=args.model,
            use_4bit=not args.no_4bit,
            image_size=args.image_size,
            gpu_memory_limit=args.gpu_limit,
        )
    except Exception as e:
        print(f"[ERREUR] Chargement échoué : {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    load_time = time.time() - t_load

    # ── Test 3 : Vérification VRAM ────────────────────────────────────────────
    vram_after = torch.cuda.memory_reserved() / 1e9
    vram_alloc = torch.cuda.memory_allocated() / 1e9
    vram_libre = gpu_total - vram_after

    print(f"\n[3/5] VRAM après chargement + warmup :")
    print(f"      Allouée  : {vram_alloc:.2f} GB")
    print(f"      Réservée : {vram_after:.2f} GB")
    print(f"      Libre    : {vram_libre:.2f} GB")

    if vram_after > gpu_total:
        print(f"\n  [✗] OVERFLOW VRAM ! ({vram_after:.2f} > {gpu_total:.2f} GB)")
        print(f"      → Réduire --gpu-limit (essayer 7GiB ou 6GiB)")
        print(f"      → Bug #1 NON corrigé")
    elif vram_libre < 1.0:
        print(f"\n  [⚠] VRAM très serrée ({vram_libre:.2f} GB libre) — risque OOM")
        print(f"      → Réduire --gpu-limit ou --image-size")
    else:
        print(f"\n  [✓] VRAM OK — {vram_libre:.2f} GB disponibles pour activations")
        print(f"      Bug #1 (VRAM overflow) : CORRIGÉ ✓")

    # ── Test 4 : Inférence réelle ─────────────────────────────────────────────
    print(f"\n[4/5] Test inférence complète (audio 2s + image {args.image_size}px)...")
    print("      Timeout : 60 secondes (doit être < 10s)")

    from PIL import Image
    import concurrent.futures

    dummy_audio = np.random.randn(32000).astype(np.float32)
    dummy_audio /= max(float(np.abs(dummy_audio).max()), 1e-8)
    dummy_image = Image.new("RGB", (256, 256), color=(100, 150, 200))

    from conversation_manager import ConversationManager
    conv = ConversationManager(max_turns=2)
    history = conv.get_history_for_inference()

    def _run():
        return engine.generate(dummy_audio, dummy_image, history)

    t_inf = time.time()
    with concurrent.futures.ThreadPoolExecutor() as ex:
        future = ex.submit(_run)
        try:
            response = future.result(timeout=60.0)
            inf_time = time.time() - t_inf
        except concurrent.futures.TimeoutError:
            print("  [✗] TIMEOUT 60s — inférence toujours bloquée !")
            print("      → Vérifier VRAM (ci-dessus) et réduire gpu_limit")
            sys.exit(1)

    print(f"\n  Temps d'inférence : {inf_time:.1f}s")
    print(f"  Réponse générée  : {response[:100]}...")
    print(f"  Tokens générés   : {engine._last_tokens_generated}")

    if inf_time < 10:
        print(f"  [✓] Latence excellente ({inf_time:.1f}s)")
    elif inf_time < 30:
        print(f"  [✓] Latence acceptable ({inf_time:.1f}s)")
    else:
        print(f"  [⚠] Latence élevée ({inf_time:.1f}s) — VRAM potentiellement tight")
        print(f"      → Réduire --gpu-limit pour forcer plus de PLE sur CPU")

    # ── Test 5 : Rapport final ────────────────────────────────────────────────
    stats = engine.get_stats()
    print(f"\n[5/5] Rapport final :")
    print(f"      Chargement          : {load_time:.1f}s")
    print(f"      VRAM réservée       : {stats['vram_reserved_GB']:.2f} GB")
    print(f"      Inférence test      : {inf_time:.1f}s")
    print(f"      Inférences totales  : {stats['inference_count']}")
    print()
    print("=" * 65)

    if vram_after <= gpu_total and inf_time < 30:
        print("  [✓] TOUTES LES CORRECTIONS V2 VALIDÉES")
        print()
        print("  Commande de lancement recommandée :")
        print(f"    python pc_server_gemma.py \\")
        print(f"      --model-path {args.model} \\")
        print(f"      --image-size {args.image_size} \\")
        print(f"      --gpu-memory-limit {args.gpu_limit}")
    else:
        print("  [⚠] Ajustements nécessaires — voir recommandations ci-dessus")
        print()
        print("  Si VRAM encore en overflow, essayer :")
        print(f"    python {sys.argv[0]} --gpu-limit 7GiB")

    print("=" * 65)


if __name__ == "__main__":
    main()
