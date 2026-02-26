#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nao_gemma_bridge.py — Orchestrateur VAD → Gemma → TTS
=======================================================
GemmaInferenceThread : thread daemon qui :
  1. Lit les chunks PCM depuis la queue audio de pc_server.py
  2. Les passe au VAD pour détecter les tours de parole
  3. Déclenche l'inférence Gemma-3n (audio + frame vidéo)
  4. Envoie la réponse au NAO via CommandChannel.send_tts()
  5. Gère la machine à états conversationnelle (IDLE/LISTENING/INFERRING/SPEAKING)

FrameSnapper : capture la frame vidéo au moment du trigger VAD.

Intégration dans pc_server.py :
  - Ajouter pcm_queue (queue.Queue) dans AudioReceiver (accès public)
  - Instancier GemmaInferenceThread dans main() après les threads existants
  - Démarrer le thread
"""

import time
import queue
import logging
import threading
import concurrent.futures
from typing import Optional, TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    # Imports de types seulement (évite import circulaire)
    from vad_module import VoiceActivityDetector
    from gemma_engine import GemmaEngine
    from conversation_manager import ConversationManager

logger = logging.getLogger(__name__)


# ─── États de la machine à états ─────────────────────────────────────────────

class BridgeState:
    IDLE       = "IDLE"        # En attente de parole
    LISTENING  = "LISTENING"   # Parole détectée, accumulation en cours
    INFERRING  = "INFERRING"   # Inférence Gemma en cours
    SPEAKING   = "SPEAKING"    # NAO parle (TTS en cours)


# ─── FrameSnapper ────────────────────────────────────────────────────────────

class FrameSnapper:
    """
    Capture la frame vidéo courante depuis VideoReceiver.
    Convertit BGR numpy → RGB PIL.Image pour Gemma-3n.
    """

    def __init__(self, video_receiver):
        """
        Args:
            video_receiver: Instance de VideoReceiver (pc_server.py).
                            Doit exposer la méthode get_latest_frame() → np.ndarray (BGR).
        """
        self._video_rx = video_receiver

    def snap(self) -> Optional[Image.Image]:
        """
        Capture et retourne la frame courante en PIL.Image RGB.

        Returns:
            PIL.Image RGB ou None si aucune frame disponible.
        """
        try:
            import cv2
            frame_bgr = self._video_rx.get_latest_frame()
            if frame_bgr is None:
                return None
            # Conversion BGR → RGB (OpenCV utilise BGR, PIL et Gemma-3n utilisent RGB)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        except ImportError:
            # Fallback sans cv2 : conversion manuelle BGR→RGB
            frame_bgr = self._video_rx.get_latest_frame()
            if frame_bgr is None:
                return None
            frame_rgb = frame_bgr[:, :, ::-1].copy()  # Inversion canaux BGR→RGB
            return Image.fromarray(frame_rgb.astype(np.uint8))
        except Exception as exc:
            logger.warning(f"[SNAP] Erreur capture frame : {exc}")
            return None


# ─── GemmaInferenceThread ────────────────────────────────────────────────────

class GemmaInferenceThread(threading.Thread):
    """
    Thread daemon orchestrant le pipeline complet :
      PCM queue → VAD → Gemma inference → TTS NAO

    Ce thread s'exécute en parallèle de tous les threads existants de pc_server.py,
    sans modifier leur comportement.

    Machine à états :
      IDLE → (parole détectée) → LISTENING → (silence) → INFERRING → SPEAKING → IDLE
    """

    # Délai de feedback suppression après TTS NAO (en secondes)
    # NAO parle → micro capte → feedback → on ignore pendant ce délai
    FEEDBACK_SUPPRESS_DELAY = 1.5

    def __init__(
        self,
        pcm_queue: queue.Queue,
        video_receiver,
        cmd_channel,
        shutdown_event: threading.Event,
        model_path: str = "google/gemma-3n-E2B-it",
        use_4bit: bool = True,
        max_conv_turns: int = 6,
        gpu_memory_limit: str = "9GiB",
    ):
        """
        Args:
            pcm_queue:       Queue de chunks PCM bytes (exposé par AudioReceiver).
            video_receiver:  VideoReceiver de pc_server.py (get_latest_frame()).
            cmd_channel:     CommandChannel de pc_server.py (send_tts()).
            shutdown_event:  Event partagé de pc_server.py pour l'arrêt propre.
            model_path:      Chemin local ou ID HuggingFace du modèle Gemma-3n.
            use_4bit:        Activer quantification NF4 4-bit (bitsandbytes).
            max_conv_turns:  Fenêtre max d'historique conversationnel.
        """
        super().__init__(daemon=True, name="GemmaInference")

        self._pcm_queue      = pcm_queue
        self._cmd_channel    = cmd_channel
        self._shutdown_event = shutdown_event
        self._model_path      = model_path
        self._use_4bit        = use_4bit
        self._gpu_memory_limit = gpu_memory_limit

        # Composants IA (initialisés dans run() pour éviter le chargement dans le thread principal)
        self._vad: Optional["VoiceActivityDetector"] = None
        self._engine: Optional["GemmaEngine"] = None
        self._conv_mgr: Optional["ConversationManager"] = None
        self._snapper: Optional[FrameSnapper] = None

        # Frame snapper
        self._video_receiver = video_receiver
        self._max_conv_turns = max_conv_turns

        # Machine à états
        self._state      = BridgeState.IDLE
        self._state_lock = threading.Lock()

        # Executor pour inférence asynchrone (1 seul worker — GPU partagé)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="GemmaWorker"
        )
        self._pending_future: Optional[concurrent.futures.Future] = None

        # Timestamp dernier TTS (pour feedback suppression)
        self._last_tts_ts: float = 0.0

        # Métriques
        self._inferences_triggered = 0
        self._tts_sent             = 0

        logger.info("[BRIDGE] GemmaInferenceThread initialisé.")

    # ─────────────────────────────────────────────────────────────────────────
    # Boucle principale
    # ─────────────────────────────────────────────────────────────────────────

    def run(self):
        """Boucle principale du thread. Charge les modèles IA puis traite les chunks."""
        logger.info("[BRIDGE] Démarrage. Chargement des composants IA...")

        # Chargement des composants (long — ~40-60s)
        try:
            self._initialize_components()
        except Exception as exc:
            logger.exception(f"[BRIDGE] ERREUR FATALE lors du chargement : {exc}")
            logger.error("[BRIDGE] Le bridge Gemma ne sera pas disponible.")
            return

        logger.info("[BRIDGE] *** BRIDGE GEMMA ACTIF — En attente de parole ***")

        # Boucle de traitement des chunks PCM
        while not self._shutdown_event.is_set():
            try:
                pcm_chunk = self._pcm_queue.get(timeout=0.05)
            except queue.Empty:
                continue

            self._process_audio_chunk(pcm_chunk)

        # Arrêt propre
        logger.info(f"[BRIDGE] Arrêt. Stats : {self._inferences_triggered} inférences, "
                    f"{self._tts_sent} TTS envoyés.")
        self._executor.shutdown(wait=False)

    def _initialize_components(self):
        """Initialise VAD, GemmaEngine et ConversationManager."""
        from vad_module import VoiceActivityDetector
        from gemma_engine import GemmaEngine
        from conversation_manager import ConversationManager

        logger.info("[BRIDGE] [1/3] Chargement VAD (silero-vad)...")
        self._vad = VoiceActivityDetector(
            on_speech_start=self._on_speech_start,
            on_speech_end=self._on_speech_end_callback,
        )

        logger.info("[BRIDGE] [2/3] Chargement GemmaEngine...")
        self._engine = GemmaEngine(
            model_path=self._model_path,
            use_4bit=self._use_4bit,
            gpu_memory_limit=self._gpu_memory_limit,
        )

        logger.info("[BRIDGE] [3/3] Initialisation ConversationManager...")
        self._conv_mgr = ConversationManager(max_turns=self._max_conv_turns)

        self._snapper = FrameSnapper(self._video_receiver)

        logger.info("[BRIDGE] Tous les composants chargés.")

    # ─────────────────────────────────────────────────────────────────────────
    # Traitement audio
    # ─────────────────────────────────────────────────────────────────────────

    def _process_audio_chunk(self, pcm_chunk: bytes):
        """
        Traite un chunk PCM depuis la queue.
        Pendant l'état SPEAKING, ignore les chunks (feedback suppression).
        """
        with self._state_lock:
            current_state = self._state

        # Pendant feedback suppression post-TTS — ignorer l'audio
        if current_state == BridgeState.SPEAKING:
            elapsed_since_tts = time.time() - self._last_tts_ts
            if elapsed_since_tts < self.FEEDBACK_SUPPRESS_DELAY:
                return

        # Pendant l'inférence — ne pas déclencher une nouvelle inférence
        if current_state == BridgeState.INFERRING:
            # Continuer à alimenter le VAD pour éviter l'accumulation de la queue
            # mais ne pas déclencher
            self._vad.process_pcm_chunk(pcm_chunk)
            return

        # Traitement VAD normal
        vad_result = self._vad.process_pcm_chunk(pcm_chunk)

        if vad_result == "end" or vad_result == "timeout":
            with self._state_lock:
                if self._state == BridgeState.IDLE:
                    # Ne devrait pas arriver — on était en LISTENING
                    pass
                elif self._state not in (BridgeState.INFERRING, BridgeState.SPEAKING):
                    self._trigger_inference()

        elif vad_result == "speech":
            with self._state_lock:
                self._state = BridgeState.LISTENING

    # ─────────────────────────────────────────────────────────────────────────
    # Callbacks VAD
    # ─────────────────────────────────────────────────────────────────────────

    def _on_speech_start(self):
        """Appelé par VAD quand la parole commence."""
        with self._state_lock:
            if self._state == BridgeState.IDLE:
                self._state = BridgeState.LISTENING
        logger.debug("[BRIDGE] Parole détectée — état LISTENING.")

    def _on_speech_end_callback(self, duration: float):
        """Appelé par VAD quand la parole se termine."""
        logger.debug(f"[BRIDGE] Fin parole ({duration:.2f}s) — déclenchement inférence.")

    # ─────────────────────────────────────────────────────────────────────────
    # Inférence Gemma
    # ─────────────────────────────────────────────────────────────────────────

    def _trigger_inference(self):
        audio_array = self._vad.get_accumulated_audio()
        if audio_array is None or len(audio_array) == 0:
            logger.debug("[BRIDGE] Audio accumulé vide — inférence annulée.")
            self._vad.reset()
            with self._state_lock:
                self._state = BridgeState.IDLE
            return

        duration = len(audio_array) / 16000
        logger.info(f"[BRIDGE] Déclenchement inférence (audio={duration:.2f}s).")

        image_pil = self._snapper.snap()
        if image_pil:
            logger.debug(f"[BRIDGE] Frame vidéo capturée ({image_pil.size}).")
        else:
            logger.debug("[BRIDGE] Aucune frame vidéo disponible — inférence sans image.")

        history = self._conv_mgr.get_history_for_inference()

        self._vad.reset()

        with self._state_lock:
            self._state = BridgeState.INFERRING
        self._inferences_triggered += 1

        future = self._executor.submit(
            self._run_inference_task,
            audio_array,
            image_pil,
            history,
        )
        future.add_done_callback(self._on_inference_complete)
        self._pending_future = future

    def _run_inference_task(
        self,
        audio_array: np.ndarray,
        image_pil: Optional[Image.Image],
        history: list,
    ) -> str:
        """Tâche d'inférence exécutée dans le thread executor."""
        logger.info("[BRIDGE] Inférence GPU en cours...")
        t0 = time.time()
        response = self._engine.generate(
            audio_array=audio_array,
            image_pil=image_pil,
            conversation_history=history,
        )
        elapsed = time.time() - t0
        logger.info(f"[BRIDGE] Inférence terminée en {elapsed:.2f}s.")
        return response

    def _on_inference_complete(self, future: concurrent.futures.Future):
        """Callback appelé quand l'inférence Gemma est terminée."""
        try:
            response_text = future.result()
        except Exception as exc:
            logger.exception(f"[BRIDGE] Erreur inférence : {exc}")
            response_text = "Désolé, j'ai rencontré un problème. Peux-tu répéter ?"

        if not response_text.strip():
            response_text = "Je n'ai pas bien compris. Peux-tu répéter ?"

        logger.info(f"[BRIDGE] Réponse NAO : {response_text}")

        # Ajout à l'historique conversationnel
        # (Le turn utilisateur sera ajouté avec transcription textuelle lors du prochain tour)
        self._conv_mgr.add_assistant_turn(response_text)

        # Envoi du TTS au NAO
        self._send_tts(response_text)

    # ─────────────────────────────────────────────────────────────────────────
    # Envoi TTS NAO
    # ─────────────────────────────────────────────────────────────────────────

    def _send_tts(self, text: str):
        """Envoie le texte au NAO via CommandChannel.send_tts()."""
        try:
            self._cmd_channel.send_tts(text)
            self._tts_sent    += 1
            self._last_tts_ts  = time.time()

            # Passage en état SPEAKING
            with self._state_lock:
                self._state = BridgeState.SPEAKING

            logger.info(f"[BRIDGE] TTS envoyé au NAO : {text[:60]}...")

            # Attente de la confirmation NAO (status 'tts_done') via callback
            # ou timeout configurable
            self._wait_for_tts_done(timeout=30.0)

        except Exception as exc:
            logger.error(f"[BRIDGE] Erreur envoi TTS : {exc}")
        finally:
            # Retour à l'état IDLE dans tous les cas
            with self._state_lock:
                self._state = BridgeState.IDLE
            logger.debug("[BRIDGE] Retour état IDLE.")

    def _wait_for_tts_done(self, timeout: float = 30.0):
        """
        Attend la fin du TTS NAO.

        Deux mécanismes :
          1. Callback sur CommandChannel (status 'tts_done' de nao_streamer.py)
          2. Timeout de sécurité

        NOTE : nao_streamer.py envoie {"type": "status", "status": "tts_done"}
               après ALAnimatedSpeech.say() — géré par _handle_message().
        """
        # Enregistrer un event TTS done
        tts_done_event = threading.Event()

        def _tts_callback(msg):
            if msg.get("type") == "status" and msg.get("status") == "tts_done":
                tts_done_event.set()

        # Ajouter le callback temporaire
        self._cmd_channel.on_message_callbacks.append(_tts_callback)

        # Attendre avec timeout
        signaled = tts_done_event.wait(timeout=timeout)
        if not signaled:
            logger.warning(f"[BRIDGE] Timeout TTS ({timeout}s) — retour IDLE forcé.")

        # Retirer le callback
        try:
            self._cmd_channel.on_message_callbacks.remove(_tts_callback)
        except ValueError:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # API publique
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        with self._state_lock:
            return self._state

    def reset_conversation(self):
        """Réinitialise l'historique conversationnel (nouvelle conversation)."""
        if self._conv_mgr:
            self._conv_mgr.clear()
            logger.info("[BRIDGE] Conversation réinitialisée.")

    def get_stats(self) -> dict:
        """Statistiques d'utilisation du bridge."""
        stats = {
            "state": self.state,
            "inferences_triggered": self._inferences_triggered,
            "tts_sent": self._tts_sent,
        }
        if self._engine:
            stats.update(self._engine.get_stats())
        if self._conv_mgr:
            stats["conversation_turns"] = self._conv_mgr.turn_count
        return stats

    def print_stats(self):
        """Affiche les statistiques dans le log."""
        stats = self.get_stats()
        logger.info(
            f"[BRIDGE] Stats — État: {stats['state']} | "
            f"Inférences: {stats['inferences_triggered']} | "
            f"TTS: {stats['tts_sent']} | "
            f"Latence moy: {stats.get('avg_inference_ms', 0)}ms"
        )

    def __repr__(self) -> str:
        return f"GemmaInferenceThread(state={self.state}, inferences={self._inferences_triggered})"