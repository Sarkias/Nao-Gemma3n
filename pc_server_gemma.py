#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pc_server_gemma.py — NAO PC Bridge Server (Version Gemma-3n intégrée)
=======================================================================
Extension de pc_server.py avec intégration complète du pipeline
d'inférence multimodale Gemma-3n.

Modifications par rapport à pc_server.py original :
  1. AudioReceiver expose une queue PCM publique (pcm_queue)
  2. GemmaInferenceThread ajouté dans main()
  3. Commandes console enrichies (/reset-conv, /stats-gemma)
  4. Logging structuré

Pipeline complet :
  NAO → vidéo UDP (5000) + audio TCP (5001) → pc_server_gemma.py
    → VAD → Gemma-3n (GPU) → texte → NAO TTS TCP (5002) → ALAnimatedSpeech

Usage :
  python pc_server_gemma.py [--model-path ./models/gemma-3n-E4B-it]
                             [--no-4bit] [--no-display]
                             [--vad-threshold 0.55]
                             [--image-size 512]
"""

import sys
import time
import struct
import socket
import signal
import threading
import json
import argparse
import queue
import logging
import wave
from typing import Optional, Tuple
from datetime import datetime

import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    print("[WARN] opencv-python non installé — affichage vidéo désactivé")

try:
    import sounddevice as sd
    HAS_SD = True
except ImportError:
    HAS_SD = False

# ─── Logging ──────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s : %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(
            f"nao_gemma_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            encoding="utf-8"
        ),
    ]
)
logger = logging.getLogger("pc_server_gemma")


# =====================================================================
#                         CONFIGURATION
# =====================================================================

PC_IP           = "0.0.0.0"
NAO_IP          = "192.168.1.28"

VIDEO_UDP_PORT  = 5000
AUDIO_TCP_PORT  = 5001
CMD_TCP_PORT    = 5002

FRAME_W                 = 640
FRAME_H                 = 480
BYTES_PER_PIXEL_YUV422  = 2
EXPECTED_FRAME_SIZE     = FRAME_W * FRAME_H * BYTES_PER_PIXEL_YUV422

AUDIO_SAMPLE_RATE = 16000

UDP_HEADER_SIZE = 12
FRAME_TIMEOUT   = 0.2

DISPLAY_SCALE = 2
OSD_COLOR = (0, 255, 0)
OSD_FONT  = cv2.FONT_HERSHEY_SIMPLEX if HAS_CV2 else None


# =====================================================================
#                      RÉASSEMBLEUR DE FRAMES UDP
# =====================================================================

class FrameAssembler:
    def __init__(self, timeout: float = FRAME_TIMEOUT):
        self.frames: dict        = {}
        self.timeout             = timeout
        self.frames_completed    = 0
        self.frames_dropped      = 0
        self.packets_received    = 0
        self.lock                = threading.Lock()

    def add_chunk(self, frame_id, chunk_idx, total_chunks, nao_timestamp, data):
        self.packets_received += 1
        with self.lock:
            if frame_id not in self.frames:
                self.frames[frame_id] = {
                    "chunks": {}, "total": total_chunks,
                    "ts": time.time(), "nao_ts": nao_timestamp,
                }
            self.frames[frame_id]["chunks"][chunk_idx] = data
            if len(self.frames[frame_id]["chunks"]) == total_chunks:
                frame_data = b""
                for i in range(total_chunks):
                    if i not in self.frames[frame_id]["chunks"]:
                        del self.frames[frame_id]
                        self.frames_dropped += 1
                        return None
                    frame_data += self.frames[frame_id]["chunks"][i]
                nao_ts = self.frames[frame_id]["nao_ts"]
                del self.frames[frame_id]
                self.frames_completed += 1
                return (frame_data, nao_ts)
        return None

    def cleanup(self):
        now = time.time()
        with self.lock:
            expired = [fid for fid, f in self.frames.items()
                       if now - f["ts"] > self.timeout]
            for fid in expired:
                del self.frames[fid]
                self.frames_dropped += 1


# =====================================================================
#                    THREAD RÉCEPTION VIDÉO UDP
# =====================================================================

class VideoReceiver(threading.Thread):
    def __init__(self, shutdown_event: threading.Event):
        super().__init__(daemon=True, name="VideoReceiver")
        self.shutdown_event = shutdown_event
        self.assembler      = FrameAssembler()
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_frame_ts: float = 0.0
        self.frame_lock     = threading.Lock()
        self.fps_counter    = 0
        self.fps_timer      = time.time()
        self.current_fps    = 0.0
        self.total_frames   = 0

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
        sock.settimeout(1.0)
        sock.bind((PC_IP, VIDEO_UDP_PORT))
        logger.info(f"[VIDEO-RX] Écoute UDP port {VIDEO_UDP_PORT}")
        cleanup_timer = time.time()
        while not self.shutdown_event.is_set():
            try:
                packet, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except socket.error as e:
                if not self.shutdown_event.is_set():
                    logger.error(f"[VIDEO-RX] Erreur socket: {e}")
                continue
            if len(packet) < UDP_HEADER_SIZE:
                continue
            frame_id, chunk_idx, total_chunks, nao_ts = struct.unpack(
                "!IHHI", packet[:UDP_HEADER_SIZE])
            chunk_data = packet[UDP_HEADER_SIZE:]
            result = self.assembler.add_chunk(
                frame_id, chunk_idx, total_chunks, nao_ts, chunk_data)
            if result is not None:
                self._process_frame(*result)
            if time.time() - cleanup_timer > 0.5:
                self.assembler.cleanup()
                cleanup_timer = time.time()
        sock.close()

    def _process_frame(self, raw_data: bytes, nao_timestamp: int):
        if len(raw_data) != EXPECTED_FRAME_SIZE:
            return
        try:
            yuv = np.frombuffer(raw_data, dtype=np.uint8).reshape((FRAME_H, FRAME_W, 2))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_YUYV) if HAS_CV2 else yuv
            with self.frame_lock:
                self.latest_frame    = bgr
                self.latest_frame_ts = time.time()
            self.total_frames += 1
            self.fps_counter  += 1
            elapsed = time.time() - self.fps_timer
            if elapsed >= 2.0:
                self.current_fps = self.fps_counter / elapsed
                self.fps_counter = 0
                self.fps_timer   = time.time()
        except Exception as e:
            logger.warning(f"[VIDEO-RX] Erreur conversion frame: {e}")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        with self.frame_lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
        return None


# =====================================================================
#           THREAD RÉCEPTION AUDIO TCP (avec pcm_queue publique)
# =====================================================================

class AudioReceiver(threading.Thread):
    """
    Reçoit PCM 16kHz mono depuis NAO via TCP.

    MODIFICATION v2 (Gemma intégration) :
      pcm_queue : queue.Queue publique exposant les chunks PCM bruts
                  pour consommation par GemmaInferenceThread.
    """

    TCP_RECV_BUFSIZE = 4096

    def __init__(
        self,
        shutdown_event: threading.Event,
        enable_playback: bool = False,
        save_path: Optional[str] = None,
        pcm_queue_maxsize: int = 500,
    ):
        super().__init__(daemon=True, name="AudioReceiver")
        self.shutdown_event  = shutdown_event
        self.enable_playback = enable_playback
        self.save_path       = save_path

        # Queue publique pour GemmaInferenceThread
        # maxsize=500 : ~16s de buffer à 16kHz (protection contre backpressure)
        self.pcm_queue = queue.Queue(maxsize=pcm_queue_maxsize)

        self.connected        = False
        self.chunks_received  = 0
        self.total_samples    = 0
        self._wav_file        = None
        self._client_sock     = None

    def run(self):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.settimeout(1.0)
        server_sock.bind((PC_IP, AUDIO_TCP_PORT))
        server_sock.listen(1)
        logger.info(f"[AUDIO-RX] Écoute TCP port {AUDIO_TCP_PORT}")

        if self.save_path:
            self._wav_file = wave.open(self.save_path, 'w')
            self._wav_file.setnchannels(1)
            self._wav_file.setsampwidth(2)
            self._wav_file.setframerate(AUDIO_SAMPLE_RATE)

        while not self.shutdown_event.is_set():
            try:
                self._client_sock, addr = server_sock.accept()
                logger.info(f"[AUDIO-RX] NAO connecté depuis {addr}")
                self.connected = True
                self._receive_loop()
            except socket.timeout:
                continue
            except socket.error as e:
                if not self.shutdown_event.is_set():
                    logger.warning(f"[AUDIO-RX] Erreur socket: {e}")
            finally:
                self.connected = False
                if self._client_sock:
                    try:
                        self._client_sock.close()
                    except Exception:
                        pass

        if self._wav_file:
            self._wav_file.close()
        server_sock.close()

    def _receive_loop(self):
        """Boucle de réception des chunks PCM."""
        HEADER_SIZE = 12
        self._client_sock.settimeout(1.0)

        while not self.shutdown_event.is_set():
            try:
                # Lire header : taille du chunk (4 bytes) + timestamp_ms (8 bytes)
                header = self._recv_exact(HEADER_SIZE)
                if header is None:
                    break
                
                chunk_size, ts_ms = struct.unpack("!IQ", header)
                
                if chunk_size == 0 or chunk_size > 256 * 1024:
                    logger.warning(f"[AUDIO-RX] Taille chunk invalide : {chunk_size}")
                    break

                # Lire le chunk PCM
                pcm_data = self._recv_exact(chunk_size)
                if pcm_data is None:
                    break

                self.chunks_received += 1
                n_samples = len(pcm_data) // 2
                self.total_samples += n_samples

                # Sauvegarde WAV optionnelle
                if self._wav_file:
                    self._wav_file.writeframes(pcm_data)

                # Playback optionnel
                if self.enable_playback and HAS_SD:
                    try:
                        audio_f32 = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) / 32768.0
                        sd.play(audio_f32, AUDIO_SAMPLE_RATE, blocking=False)
                    except Exception:
                        pass

                # ── Publication dans la queue Gemma ──
                try:
                    self.pcm_queue.put_nowait(pcm_data)
                except queue.Full:
                    pass  # Drop silencieux — Gemma est occupé ou en inférence

            except socket.timeout:
                if self.shutdown_event.is_set():
                    break
                continue
            except socket.error:
                break

        self.connected = False
        logger.info(f"[AUDIO-RX] Connexion perdue ({self.chunks_received} chunks reçus).")

    def _recv_exact(self, n: int) -> Optional[bytes]:
        data = b""
        while len(data) < n:
            try:
                chunk = self._client_sock.recv(n - len(data))
                if not chunk:
                    return None
                data += chunk
            except socket.timeout:
                if self.shutdown_event.is_set():
                    return None
                continue
            except socket.error:
                return None
        return data


# =====================================================================
#                   CANAL DE COMMANDES TCP
# =====================================================================

class CommandChannel(threading.Thread):
    def __init__(self, shutdown_event: threading.Event):
        super().__init__(daemon=True, name="CommandChannel")
        self.shutdown_event      = shutdown_event
        self.connected           = False
        self.messages_sent       = 0
        self.messages_received   = 0
        self.on_message_callbacks = []
        self.client_sock         = None
        self.send_lock           = threading.Lock()

    def run(self):
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.settimeout(1.0)
        server_sock.bind((PC_IP, CMD_TCP_PORT))
        server_sock.listen(1)
        logger.info(f"[CMD] Écoute TCP port {CMD_TCP_PORT}")

        while not self.shutdown_event.is_set():
            try:
                self.client_sock, addr = server_sock.accept()
                logger.info(f"[CMD] NAO connecté depuis {addr}")
                self.connected = True
                self._receive_loop()
            except socket.timeout:
                continue
            except socket.error as e:
                if not self.shutdown_event.is_set():
                    logger.warning(f"[CMD] Erreur socket: {e}")
            finally:
                self.connected = False
                if self.client_sock:
                    try:
                        self.client_sock.close()
                    except Exception:
                        pass
        server_sock.close()

    def _receive_loop(self):
        HEADER_SIZE = 4
        self.client_sock.settimeout(1.0)
        while not self.shutdown_event.is_set():
            try:
                header = self._recv_exact(HEADER_SIZE)
                if header is None:
                    break
                msg_size = struct.unpack("!I", header)[0]
                if msg_size == 0 or msg_size > 64 * 1024:
                    break
                json_data = self._recv_exact(msg_size)
                if json_data is None:
                    break
                try:
                    message = json.loads(json_data.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as e:
                    logger.warning(f"[CMD] JSON invalide: {e}")
                    continue
                self.messages_received += 1
                for cb in list(self.on_message_callbacks):
                    try:
                        cb(message)
                    except Exception:
                        pass
                msg_type = message.get("type", "")
                if msg_type == "pong":
                    rtt = (time.time() - message.get("ts", 0)) * 1000
                    logger.info(f"[CMD] PONG RTT={rtt:.1f}ms")
                elif msg_type == "status":
                    logger.info(f"[CMD] Status NAO: {message.get('status', '?')}")
            except socket.timeout:
                if self.shutdown_event.is_set():
                    break
                continue
            except socket.error:
                break
        self.connected = False

    def _recv_exact(self, n: int) -> Optional[bytes]:
        data = b""
        while len(data) < n:
            try:
                chunk = self.client_sock.recv(n - len(data))
                if not chunk:
                    return None
                data += chunk
            except socket.timeout:
                if self.shutdown_event.is_set():
                    return None
                continue
            except socket.error:
                return None
        return data

    def send_tts(self, text: str):
        self._send_json({"type": "tts", "text": text})

    def send_ping(self):
        self._send_json({"type": "ping", "ts": time.time()})

    def send_stop(self):
        self._send_json({"type": "stop"})

    def _send_json(self, obj: dict):
        if not self.connected or not self.client_sock:
            logger.warning("[CMD] Non connecté — impossible d'envoyer")
            return
        try:
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            header  = struct.pack("!I", len(payload))
            with self.send_lock:
                self.client_sock.sendall(header + payload)
            self.messages_sent += 1
        except socket.error as e:
            logger.error(f"[CMD] Erreur envoi: {e}")


# =====================================================================
#              CONSOLE INTERACTIVE (enrichie avec commandes Gemma)
# =====================================================================

class ConsoleInput(threading.Thread):
    def __init__(self, cmd_channel: CommandChannel, shutdown_event: threading.Event,
                 gemma_thread=None):
        super().__init__(daemon=True, name="ConsoleInput")
        self.cmd            = cmd_channel
        self.shutdown_event = shutdown_event
        self.gemma_thread   = gemma_thread

    def run(self):
        print("\n" + "=" * 50)
        print("   Console NAO-Gemma Bridge")
        print("=" * 50)
        print("  Texte libre       → TTS NAO")
        print("  /reset-conv       → Réinit. conversation")
        print("  /stats-gemma      → Stats inférence IA")
        print("  /ping             → Test latence réseau")
        print("  /stop             → Arrêter NAO + PC")
        print("  /quit             → Quitter le PC")
        print("=" * 50 + "\n")

        while not self.shutdown_event.is_set():
            try:
                text = input("NAO> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text.startswith("/"):
                self._handle_command(text)
            else:
                if self.cmd.connected:
                    self.cmd.send_tts(text)
                    print(f'  → TTS envoyé : "{text}"')
                else:
                    print("  [!] NAO non connecté")

    def _handle_command(self, cmd: str):
        if cmd == "/ping":
            if self.cmd.connected:
                self.cmd.send_ping()
                print("  → Ping envoyé")
            else:
                print("  [!] NAO non connecté")

        elif cmd == "/reset-conv":
            if self.gemma_thread:
                self.gemma_thread.reset_conversation()
                print("  → Conversation Gemma réinitialisée.")
            else:
                print("  [!] Bridge Gemma non disponible")

        elif cmd == "/stats-gemma":
            if self.gemma_thread:
                stats = self.gemma_thread.get_stats()
                print(f"\n  ── Stats Gemma ──")
                for k, v in stats.items():
                    print(f"    {k:<25} : {v}")
                print()
            else:
                print("  [!] Bridge Gemma non disponible")

        elif cmd == "/stop":
            print("  → Arrêt NAO + PC...")
            if self.cmd.connected:
                self.cmd.send_stop()
            time.sleep(0.5)
            self.shutdown_event.set()

        elif cmd == "/quit":
            self.shutdown_event.set()

        else:
            print(f"  [?] Commande inconnue : {cmd}")


# =====================================================================
#                         BOUCLE PRINCIPALE
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="NAO-Gemma PC Bridge Server")
    parser.add_argument("--model-path", default="google/gemma-3n-E2B-it",
                        help="Chemin local ou ID HF du modèle Gemma-3n (défaut: google/gemma-3n-E2B-it)")
    parser.add_argument("--no-4bit", action="store_true",
                        help="Désactiver quantification 4-bit (BF16 natif — requiert plus de VRAM)")
    parser.add_argument("--image-size", type=int, default=256,
                        choices=[256, 512, 768],
                        help="Résolution image pour Gemma (256=rapide, 512=équilibré, 768=qualité)")
    parser.add_argument("--gpu-memory-limit", default="9GiB",
                        help="Limite VRAM GPU pour forcer l'offloading PLE en CPU (défaut: 9GiB). "
                             "Réduire à 7GiB si VRAM overflow persiste.")
    parser.add_argument("--vad-threshold", type=float, default=0.50,
                        help="Seuil VAD silero (0.0-1.0, défaut: 0.50)")
    parser.add_argument("--playback", action="store_true",
                        help="Activer le playback audio temps réel")
    parser.add_argument("--save-audio", action="store_true",
                        help="Sauvegarder l'audio reçu en WAV")
    parser.add_argument("--no-display", action="store_true",
                        help="Désactiver l'affichage vidéo OpenCV")
    parser.add_argument("--no-gemma", action="store_true",
                        help="Désactiver le bridge Gemma (mode debug)")
    args = parser.parse_args()

    print("=" * 65)
    print("   NAO-Gemma PC Bridge Server")
    print(f"   Vidéo UDP:{VIDEO_UDP_PORT}  Audio TCP:{AUDIO_TCP_PORT}  Cmd TCP:{CMD_TCP_PORT}")
    print(f"   Modèle : {args.model_path}")
    print(f"   4-bit  : {'OFF' if args.no_4bit else 'ON (NF4 bitsandbytes)'}")
    print(f"   Image  : {args.image_size}×{args.image_size} px")
    print(f"   GPU    : max_memory={args.gpu_memory_limit} (PLE→CPU si overflow)")
    print(f"   VAD    : threshold={args.vad_threshold}")
    print("=" * 65)

    shutdown_event = threading.Event()

    def _signal_handler(signum, frame):
        logger.info("Signal d'arrêt reçu — fermeture propre...")
        shutdown_event.set()

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    wav_path = None
    if args.save_audio:
        wav_path = f"nao_audio_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"

    # ── Démarrage threads de base ──
    logger.info("Démarrage des récepteurs réseau...")

    video_rx = VideoReceiver(shutdown_event)
    video_rx.start()

    audio_rx = AudioReceiver(
        shutdown_event,
        enable_playback=args.playback,
        save_path=wav_path,
    )
    audio_rx.start()

    cmd_channel = CommandChannel(shutdown_event)
    cmd_channel.start()

    # ── Bridge Gemma ──
    gemma_thread = None
    if not args.no_gemma:
        try:
            from nao_gemma_bridge import GemmaInferenceThread
            from vad_module import SPEECH_THRESHOLD

            # Injection du threshold VAD (paramètre CLI)
            import vad_module
            vad_module.SPEECH_THRESHOLD = args.vad_threshold

            # Injection de la taille d'image dans gemma_engine
            import gemma_engine
            gemma_engine.IMAGE_SIZE       = args.image_size
            gemma_engine.GPU_MEMORY_LIMIT = args.gpu_memory_limit

            gemma_thread = GemmaInferenceThread(
                pcm_queue=audio_rx.pcm_queue,
                video_receiver=video_rx,
                cmd_channel=cmd_channel,
                shutdown_event=shutdown_event,
                model_path=args.model_path,
                use_4bit=not args.no_4bit,
                max_conv_turns=6,
                gpu_memory_limit=args.gpu_memory_limit,
            )
            gemma_thread.start()
            logger.info("Bridge Gemma démarré.")
        except ImportError as exc:
            logger.error(f"Impossible de charger le bridge Gemma : {exc}")
            logger.error("Vérifier que tous les modules sont dans le répertoire courant.")
    else:
        logger.info("Bridge Gemma désactivé (--no-gemma).")

    console = ConsoleInput(cmd_channel, shutdown_event, gemma_thread=gemma_thread)
    console.start()

    logger.info("En attente de connexion NAO...")
    logger.info("Appuyer 'q' dans la fenêtre vidéo ou Ctrl+C pour quitter\n")

    show_display = not args.no_display and HAS_CV2
    stats_timer  = time.time()

    if show_display:
        cv2.namedWindow("NAO Vision — Gemma-3n Bridge", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("NAO Vision — Gemma-3n Bridge",
                         FRAME_W * DISPLAY_SCALE, FRAME_H * DISPLAY_SCALE)

    try:
        while not shutdown_event.is_set():
            if show_display:
                frame = video_rx.get_latest_frame()
                if frame is not None:
                    display = frame.copy()
                    _draw_osd(display, video_rx, audio_rx, cmd_channel, gemma_thread)
                    cv2.imshow("NAO Vision — Gemma-3n Bridge", display)
                key = cv2.waitKey(33) & 0xFF
                if key == ord('q'):
                    shutdown_event.set()
            else:
                time.sleep(0.1)

            if time.time() - stats_timer > 30.0:
                _print_stats(video_rx, audio_rx, cmd_channel, gemma_thread)
                stats_timer = time.time()

    except KeyboardInterrupt:
        pass
    finally:
        shutdown_event.set()
        if show_display:
            cv2.destroyAllWindows()

    time.sleep(1.5)
    logger.info("PC Bridge Server terminé.")


def _draw_osd(frame, video_rx, audio_rx, cmd_channel, gemma_thread):
    """Overlay OSD sur la frame vidéo."""
    gemma_state = gemma_thread.state if gemma_thread else "N/A"
    gemma_color = {
        "IDLE": (0, 255, 0),
        "LISTENING": (0, 255, 255),
        "INFERRING": (0, 128, 255),
        "SPEAKING": (255, 128, 0),
        "N/A": (128, 128, 128),
    }.get(gemma_state, (0, 255, 0))

    lines = [
        (f"FPS: {video_rx.current_fps:.1f} | Frames: {video_rx.total_frames}", OSD_COLOR),
        (f"Audio: {'ON' if audio_rx.connected else 'OFF'} | Chunks: {audio_rx.chunks_received}", OSD_COLOR),
        (f"CMD: {'ON' if cmd_channel.connected else 'OFF'} | TTS: {cmd_channel.messages_sent}", OSD_COLOR),
        (f"Gemma: {gemma_state}", gemma_color),
    ]
    y, line_h = 15, 18
    for line, color in lines:
        cv2.putText(frame, line, (6, y + 1), OSD_FONT, 0.45, (0, 0, 0), 2)
        cv2.putText(frame, line, (5, y),     OSD_FONT, 0.45, color, 1)
        y += line_h


def _print_stats(video_rx, audio_rx, cmd_channel, gemma_thread):
    logger.info("=" * 60)
    logger.info(f"  [VIDEO]  Frames: {video_rx.total_frames} | FPS: {video_rx.current_fps:.1f}")
    logger.info(f"  [AUDIO]  Chunks: {audio_rx.chunks_received} | Samples: {audio_rx.total_samples}")
    logger.info(f"  [CMD]    Envoyés: {cmd_channel.messages_sent} | Reçus: {cmd_channel.messages_received}")
    if gemma_thread:
        stats = gemma_thread.get_stats()
        logger.info(
            f"  [GEMMA]  État: {stats.get('state')} | "
            f"Inférences: {stats.get('inferences_triggered')} | "
            f"Latence moy: {stats.get('avg_inference_ms')}ms"
        )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()