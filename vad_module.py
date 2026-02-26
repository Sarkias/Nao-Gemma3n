#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vad_module.py — Voice Activity Detection & Audio Accumulation
==============================================================
Basé sur silero-vad v5 (PyPI : silero-vad >= 5.1 / 6.x).

API silero-vad v5 correcte (VADIterator) :
  - window_size_samples = 512 (fixe à 16kHz)
  - speech_dict = vad_iterator(chunk_512_samples, return_seconds=False)
      → {'start': int} quand la parole commence
      → {'end':   int} quand la parole se termine
      → None            si pas d'événement
  - vad_iterator.reset_states() entre deux tours

Sources vérifiées :
  - https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/utils_vad.py
  - https://github.com/snakers4/silero-vad/wiki/Examples-and-Dependencies
  - VADIterator ne supporte QUE 8000 et 16000 Hz

NAO audio : PCM int16 LE mono 16kHz → float32 [-1,+1] pour silero + Gemma-3n
"""

import time
import logging
import threading
from typing import Optional, Callable

import numpy as np
import torch

logger = logging.getLogger(__name__)


# ─── Constantes ───────────────────────────────────────────────────────────────

SAMPLE_RATE         = 16000   # Hz — NAO front-right mic, identique à silero-vad 16kHz mode
VAD_WINDOW_SAMPLES  = 512     # Samples par fenêtre (32ms à 16kHz) — OBLIGATOIRE pour silero-vad v5
MAX_AUDIO_SECONDS   = 28.0    # Secondes max avant truncature sécurité (limite Gemma-3n = 30s)
SILENCE_TIMEOUT_MS  = 700     # Ms de silence consécutif avant trigger fin de tour
SPEECH_THRESHOLD    = 0.50    # Seuil probabilité silero-vad — 0.5 recommandé par les auteurs
MIN_SPEECH_SECONDS  = 0.30    # Durée minimale de parole pour déclencher l'inférence
PREROLL_SECONDS     = 0.20    # Secondes de pre-roll conservées avant le début de parole

# Nombre de samples max par tour
MAX_SAMPLES = int(MAX_AUDIO_SECONDS * SAMPLE_RATE)   # 448 000 samples
PREROLL_SAMPLES = int(PREROLL_SECONDS * SAMPLE_RATE)  # 3 200 samples


# ─── Classe VoiceActivityDetector ─────────────────────────────────────────────

class VoiceActivityDetector:
    """
    VAD streaming temps réel basé sur silero-vad v5 (VADIterator).

    Gestion d'état :
      IDLE      → silence, en attente
      SPEECH    → parole en cours, accumulation active

    Sortie :
      process_pcm_chunk() → 'speech' | 'end' | 'timeout' | 'silence'
      get_accumulated_audio() → np.ndarray float32 mono 16kHz [-1,+1]
    """

    def __init__(
        self,
        threshold: float = SPEECH_THRESHOLD,
        silence_timeout_ms: int = SILENCE_TIMEOUT_MS,
        max_duration: float = MAX_AUDIO_SECONDS,
        min_duration: float = MIN_SPEECH_SECONDS,
        on_speech_start: Optional[Callable] = None,
        on_speech_end:   Optional[Callable] = None,
    ):
        self.threshold         = threshold
        self.silence_timeout_ms = silence_timeout_ms
        self.max_duration      = max_duration
        self.min_duration      = min_duration
        self.on_speech_start   = on_speech_start
        self.on_speech_end     = on_speech_end

        # État interne
        self._state            = "IDLE"   # "IDLE" | "SPEECH"
        self._accumulated      = []       # List[np.ndarray float32]
        self._total_samples    = 0
        self._speech_start_ts  = 0.0

        # Buffer circulaire pre-roll (float32)
        self._preroll_ring = np.zeros(PREROLL_SAMPLES, dtype=np.float32)
        self._preroll_head = 0  # Index d'écriture (circulaire)

        # Buffer de re-segmentation : échantillons non encore traités par VAD
        # (le chunk PCM du NAO peut ne pas être multiple de 512)
        self._residual = np.array([], dtype=np.float32)

        self._lock = threading.Lock()

        # Chargement modèle silero-vad
        logger.info("[VAD] Chargement silero-vad v5...")
        self._load_vad()
        logger.info("[VAD] silero-vad prêt (window=512, sr=16000, threshold=%.2f).", self.threshold)

    # ─── Chargement ────────────────────────────────────────────────────────────

    def _load_vad(self):
        """
        Charge le modèle silero-vad v5 via le package PyPI 'silero-vad'.
        Installation : pip install silero-vad
        """
        try:
            from silero_vad import load_silero_vad, VADIterator
        except ImportError:
            raise RuntimeError(
                "silero-vad non installé.\n"
                "Exécuter : pip install silero-vad\n"
                "Documentation : https://github.com/snakers4/silero-vad"
            )

        self._model = load_silero_vad(onnx=False)
        self._vad_iterator = VADIterator(
            model=self._model,
            sampling_rate=SAMPLE_RATE,
            threshold=self.threshold,
            min_silence_duration_ms=self.silence_timeout_ms,
            speech_pad_ms=30,  # Padding audio autour des segments détectés
        )

    # ─── Interface publique ────────────────────────────────────────────────────

    def process_pcm_chunk(self, pcm_bytes: bytes) -> str:
        """
        Traite un chunk PCM int16 LE bytes depuis NAO.

        Le chunk est converti en float32 puis découpé en fenêtres de 512 samples
        (exigence stricte silero-vad v5 à 16kHz).

        Returns :
            "speech"  → parole en cours
            "end"     → fin de tour détectée — audio disponible via get_accumulated_audio()
            "timeout" → durée max dépassée — audio disponible via get_accumulated_audio()
            "silence" → pas de parole
        """
        if not pcm_bytes:
            return "silence"

        with self._lock:
            # Conversion PCM int16 → float32 [-1, +1]
            new_samples = _pcm_int16_to_float32(pcm_bytes)
            if new_samples is None or len(new_samples) == 0:
                return "silence"

            # Mise à jour du buffer pre-roll circulaire
            self._update_preroll(new_samples)

            # Concaténation avec résidu précédent
            combined = np.concatenate([self._residual, new_samples])

            # Traitement par fenêtres de 512 samples
            result = "silence"
            i = 0
            while i + VAD_WINDOW_SAMPLES <= len(combined):
                window = combined[i : i + VAD_WINDOW_SAMPLES]
                event  = self._process_window_512(window)
                if event in ("speech", "end", "timeout"):
                    result = event
                    if event in ("end", "timeout"):
                        break  # Arrêt immédiat après trigger
                i += VAD_WINDOW_SAMPLES

            # Sauvegarde du résidu (samples non encore traités)
            self._residual = combined[i:].copy() if i < len(combined) else np.array([], dtype=np.float32)

            return result

    def get_accumulated_audio(self) -> Optional[np.ndarray]:
        """
        Retourne le clip audio accumulé.

        Format : np.ndarray float32 mono 16kHz [-1, +1]

        À appeler immédiatement après que process_pcm_chunk() ait retourné "end" ou "timeout".
        L'audio est consommé (reset interne automatique).
        """
        with self._lock:
            if not self._accumulated:
                return None
            audio = np.concatenate(self._accumulated, axis=0).astype(np.float32)
            # Normalisation de sécurité
            max_val = np.abs(audio).max()
            if max_val > 1.0:
                audio = audio / max_val
                logger.debug("[VAD] Normalisation appliquée (max=%.3f)", max_val)
            logger.info(
                "[VAD] Audio retourné : %.2fs (%d samples)",
                len(audio) / SAMPLE_RATE, len(audio)
            )
            self._reset_state_internal()
            return audio

    def reset(self):
        """Réinitialise le VAD (à appeler après chaque inférence Gemma)."""
        with self._lock:
            self._reset_state_internal()
            logger.debug("[VAD] Réinitialisation forcée.")

    def set_threshold(self, threshold: float):
        """Ajustement dynamique du seuil de détection."""
        with self._lock:
            self.threshold = max(0.10, min(0.95, threshold))
            # Recréer le VADIterator avec le nouveau seuil
            try:
                from silero_vad import VADIterator
                self._vad_iterator = VADIterator(
                    model=self._model,
                    sampling_rate=SAMPLE_RATE,
                    threshold=self.threshold,
                    min_silence_duration_ms=self.silence_timeout_ms,
                    speech_pad_ms=30,
                )
            except Exception as exc:
                logger.warning("[VAD] Impossible de recharger VADIterator : %s", exc)
            logger.info("[VAD] Seuil mis à jour : %.2f", self.threshold)

    # ─── Propriétés ────────────────────────────────────────────────────────────

    @property
    def is_speaking(self) -> bool:
        return self._state == "SPEECH"

    @property
    def accumulated_duration_seconds(self) -> float:
        return self._total_samples / SAMPLE_RATE

    # ─── Traitement interne ────────────────────────────────────────────────────

    def _process_window_512(self, window: np.ndarray) -> str:
        """
        Traite une fenêtre de EXACTEMENT 512 float32 samples.

        VADIterator v5 renvoie :
          {'start': int}  → début de parole
          {'end':   int}  → fin de parole (après silence_timeout_ms de silence)
          None            → aucun événement

        NOTE : L'appel au VADIterator gère lui-même la machine à états interne
        (threshold + min_silence_duration_ms). On se synchronise dessus.
        """
        # Tensor CPU float32 — silero-vad n'utilise pas le GPU pour l'inférence VAD
        tensor = torch.from_numpy(window).float()

        try:
            speech_dict = self._vad_iterator(tensor, return_seconds=False)
        except Exception as exc:
            logger.warning("[VAD] Erreur VADIterator : %s", exc)
            return "silence"

        # Accumulation si parole en cours
        if self._state == "SPEECH":
            self._accumulated.append(window.copy())
            self._total_samples += len(window)

            # Vérification timeout durée max
            if self._total_samples >= MAX_SAMPLES:
                logger.info(
                    "[VAD] Timeout durée max (%.1fs) — inférence forcée.",
                    self.max_duration
                )
                self._state = "IDLE"
                self._vad_iterator.reset_states()
                return "timeout"

        if speech_dict is None:
            return "speech" if self._state == "SPEECH" else "silence"

        if "start" in speech_dict:
            # ── Début de parole ──────────────────────────────────────────────
            if self._state == "IDLE":
                logger.debug("[VAD] DÉBUT DE PAROLE détecté (sample=%d).", speech_dict["start"])
                self._state = "SPEECH"
                self._speech_start_ts = time.time()
                self._accumulated = []
                self._total_samples = 0

                # Injection du pre-roll (évite de couper le début des mots)
                preroll = self._get_preroll_snapshot()
                if len(preroll) > 0:
                    self._accumulated.append(preroll)
                    self._total_samples += len(preroll)

                # Ajouter la fenêtre courante
                self._accumulated.append(window.copy())
                self._total_samples += len(window)

                if self.on_speech_start:
                    try:
                        self.on_speech_start()
                    except Exception:
                        pass

            return "speech"

        elif "end" in speech_dict:
            # ── Fin de parole ────────────────────────────────────────────────
            if self._state == "SPEECH":
                duration = self._total_samples / SAMPLE_RATE
                logger.info(
                    "[VAD] FIN DE PAROLE détectée (%.2fs) (sample=%d).",
                    duration, speech_dict["end"]
                )

                if duration < self.min_duration:
                    logger.debug(
                        "[VAD] Audio trop court (%.2fs < %.2fs) — ignoré.",
                        duration, self.min_duration
                    )
                    self._reset_state_internal()
                    return "silence"

                # Conserver l'audio accumulé — NE PAS reset ici
                # get_accumulated_audio() fera le reset
                self._state = "IDLE"
                self._vad_iterator.reset_states()

                if self.on_speech_end:
                    try:
                        self.on_speech_end(duration)
                    except Exception:
                        pass

                return "end"

        return "speech" if self._state == "SPEECH" else "silence"

    def _update_preroll(self, samples: np.ndarray):
        """Met à jour le buffer pre-roll circulaire."""
        for s in samples:
            self._preroll_ring[self._preroll_head] = s
            self._preroll_head = (self._preroll_head + 1) % PREROLL_SAMPLES

    def _get_preroll_snapshot(self) -> np.ndarray:
        """Retourne le contenu du buffer pre-roll dans l'ordre chronologique."""
        return np.roll(self._preroll_ring, -self._preroll_head).copy()

    def _reset_state_internal(self):
        """Reset interne — appelé depuis un contexte déjà locké."""
        self._state         = "IDLE"
        self._accumulated   = []
        self._total_samples = 0
        self._residual      = np.array([], dtype=np.float32)
        self._preroll_ring  = np.zeros(PREROLL_SAMPLES, dtype=np.float32)
        self._preroll_head  = 0
        try:
            self._vad_iterator.reset_states()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"VoiceActivityDetector("
            f"state={self._state}, "
            f"threshold={self.threshold}, "
            f"duration={self.accumulated_duration_seconds:.2f}s)"
        )


# ─── Utilitaires de conversion audio ─────────────────────────────────────────

def _pcm_int16_to_float32(pcm_bytes: bytes) -> Optional[np.ndarray]:
    """
    Convertit PCM int16 little-endian mono → float32 normalisé [-1, +1].

    NAO V4 envoie : PCM int16 LE, 1 canal (front-right mic), 16kHz.
    Gemma-3n attend : float32, mono, 16kHz, range [-1, +1].

    Référence Google :
    "convert the audio into mono-channel, 16 kHz float32 waveforms in the range [-1, 1]"
    https://ai.google.dev/gemma/docs/capabilities/audio
    """
    if not pcm_bytes:
        return None
    try:
        samples_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        return samples_i16.astype(np.float32) / 32768.0
    except Exception as exc:
        logger.error("[VAD] Conversion PCM int16 → float32 échouée : %s", exc)
        return None


def pcm_bytes_to_float32(pcm_bytes: bytes) -> Optional[np.ndarray]:
    """Interface publique pour conversion PCM → float32."""
    return _pcm_int16_to_float32(pcm_bytes)


def float32_to_pcm_int16_bytes(audio_f32: np.ndarray) -> bytes:
    """Reconvertit float32 [-1,+1] → bytes PCM int16 (pour debug/lecture)."""
    clipped = np.clip(audio_f32, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()
