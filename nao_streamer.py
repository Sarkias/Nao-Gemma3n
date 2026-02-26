#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nao_streamer.py — NAO V4 Audio/Video Streamer vers PC
======================================================
Environnement : NAO V4 — NAOqi 2.1.4 — Python 2.7

Flux :
  - Capture caméra top (VGA YUV422) → envoi UDP vers PC
  - Capture micro front-droit (16kHz mono PCM) → envoi TCP vers PC
  - Écoute TCP commandes du PC → ALAnimatedSpeech (TTS)

Déploiement :
  scp nao_streamer.py nao@192.168.1.28:/home/nao/
  ssh nao@192.168.1.28
  python /home/nao/nao_streamer.py
"""

import sys
import time
import struct
import socket
import signal
import threading
import traceback
import json

try:
    import Queue as queue   # Python 2.7
except ImportError:
    import queue

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("[WARN] numpy non disponible — fallback struct pour audio")

from naoqi import ALProxy, ALModule, ALBroker


# =====================================================================
#                         CONFIGURATION
# =====================================================================

PC_IP    = "192.168.1.100"   # IP du PC destinataire
NAO_IP   = "127.0.0.1"       # Localhost — on tourne SUR le robot
NAO_PORT = 9559               # Port broker NAOqi

VIDEO_UDP_PORT = 5000         # PC écoute UDP pour la vidéo
AUDIO_TCP_PORT = 5001         # PC écoute TCP pour l'audio
CMD_TCP_PORT   = 5002         # PC écoute TCP pour les commandes

# ---- Vidéo ----
CAM_INDEX      = 0            # 0 = caméra top, 1 = caméra bottom
CAM_RESOLUTION = 2            # 2 = VGA (640×480)
CAM_COLORSPACE = 9            # 9 = kYUV422InterlacedY
CAM_FPS        = 5
FRAME_W        = 640
FRAME_H        = 480
BYTES_PER_PIXEL_YUV422 = 2

# ---- Audio ----
AUDIO_SAMPLE_RATE   = 16000   # Hz
AUDIO_CHANNELS_TOTAL = 4      # 4 micros NAO
RIGHT_MIC_CHANNEL   = 1       # front-right — meilleur SNR

# ---- Protocole UDP vidéo ----
UDP_MTU_SAFE      = 1400
UDP_HEADER_SIZE   = 12        # frame_id(4)+chunk_idx(2)+total_chunks(2)+timestamp(4)
UDP_CHUNK_PAYLOAD = UDP_MTU_SAFE - UDP_HEADER_SIZE  # 1388 bytes utiles

# ---- Protocole TCP ----
TCP_RECV_BUFSIZE = 4096


# =====================================================================
#                     VARIABLES GLOBALES
# =====================================================================

# IMPORTANT NAOqi : le module ALAudio DOIT être une variable globale
# dont le nom correspond exactement au name passé au constructeur.
NaoAudioCapture = None

shutdown_event = threading.Event()


# =====================================================================
#                 MODULE CAPTURE AUDIO (ALModule)
# =====================================================================

class NaoAudioCaptureModule(ALModule):
    """
    Module NAOqi pour capturer l'audio des microphones.
    Implémente processRemote() appelée par ALAudioDevice.

    Contraintes NAOqi 2.1.4 :
    - Module DOIT être une variable globale, nom = name du constructeur
    - Callback DOIT s'appeler 'processRemote'
    - input_buffer = BYTES BRUTS (int16 LE interleaved, 4 canaux)
    - On extrait manuellement le canal front-right (index 1)
    """

    def __init__(self, name):
        ALModule.__init__(self, name)
        self.module_name    = name
        self.audio_queue    = queue.Queue(maxsize=200)
        self.is_subscribed  = False
        self.chunks_captured = 0
        self.errors_logged  = 0

        # Déclarer explicitement la méthode à NAOqi
        self.BIND_PYTHON(self.getName(), "processRemote")
        print("[AUDIO] Module '%s' initialisé" % name)

    def start(self):
        """Démarre la capture audio."""
        if self.is_subscribed:
            return

        self.audio_proxy = ALProxy("ALAudioDevice")
        # channelConfig=0 → AL_ALLCHANNELS (4 canaux interleaved)
        # deinterleaved=0 → données interleaved [ch0,ch1,ch2,ch3, ch0,ch1,...]
        self.audio_proxy.setClientPreferences(
            self.getName(), AUDIO_SAMPLE_RATE, 0, 0)
        self.audio_proxy.subscribe(self.getName())
        self.is_subscribed = True
        print("[AUDIO] Capture démarrée (16kHz, canal front-right)")

    def stop(self):
        """Arrête la capture audio."""
        if self.is_subscribed:
            try:
                self.audio_proxy.unsubscribe(self.getName())
            except Exception as e:
                print("[AUDIO] Erreur unsubscribe: %s" % str(e))
            self.is_subscribed = False
            print("[AUDIO] Capture arrêtée (%d chunks)" % self.chunks_captured)

    def processRemote(self, nb_channels, nb_samples_per_channel, timestamp, input_buffer):
        """
        Callback ALAudioDevice — appelée à chaque buffer audio.

        input_buffer : bytes bruts int16 LE interleaved sur nb_channels canaux.
        On extrait le canal RIGHT_MIC_CHANNEL (front-right, index 1).
        """
        if shutdown_event.is_set():
            return

        try:
            raw_bytes     = str(input_buffer)   # bytes/str en Python 2.7
            total_samples = nb_channels * nb_samples_per_channel
            expected_bytes = total_samples * 2

            if len(raw_bytes) < expected_bytes:
                usable_samples = len(raw_bytes) // 2
                if usable_samples < nb_channels:
                    return
            else:
                usable_samples = total_samples

            # Décoder en int16 little-endian
            if HAS_NUMPY:
                all_samples   = np.frombuffer(raw_bytes[:usable_samples * 2], dtype=np.int16)
                right_channel = all_samples[RIGHT_MIC_CHANNEL::nb_channels]
                # numpy < 1.9 sur NAO : utiliser .tostring() au lieu de .tobytes()
                pcm_bytes = right_channel.tostring()
            else:
                all_samples   = struct.unpack("<%dh" % usable_samples,
                                              raw_bytes[:usable_samples * 2])
                right_samples = all_samples[RIGHT_MIC_CHANNEL::nb_channels]
                pcm_bytes = struct.pack("<%dh" % len(right_samples), *right_samples)

            ts_ms = int(timestamp[0]) * 1000 + int(timestamp[1]) // 1000

            try:
                self.audio_queue.put_nowait((pcm_bytes, ts_ms))
                self.chunks_captured += 1
            except queue.Full:
                pass  # Drop si le PC ne consomme pas assez vite

        except Exception as e:
            self.errors_logged += 1
            if self.errors_logged <= 5 or self.errors_logged % 100 == 0:
                print("[AUDIO] Erreur processRemote (#%d): %s" % (
                    self.errors_logged, str(e)))
                if self.errors_logged == 1:
                    print("[AUDIO] DEBUG type(input_buffer)=%s len=%s" % (
                        type(input_buffer).__name__,
                        len(input_buffer) if hasattr(input_buffer, '__len__') else '?'))
                    print("[AUDIO] DEBUG nb_channels=%s nb_samples=%s" % (
                        nb_channels, nb_samples_per_channel))
                    traceback.print_exc()


# =====================================================================
#                    THREAD ENVOI VIDÉO UDP
# =====================================================================

class VideoStreamer(threading.Thread):
    """
    Capture vidéo VGA YUV422 via ALVideoDevice
    et envoie les frames découpées en chunks UDP vers le PC.
    """

    def __init__(self):
        threading.Thread.__init__(self)
        self.daemon = True
        self.name   = "VideoStreamer"

        self.video_proxy   = ALProxy("ALVideoDevice", NAO_IP, NAO_PORT)
        self.subscriber_id = None
        self.udp_socket    = None
        self.frame_id      = 0
        self.frames_sent   = 0

        self.fps_counter = 0
        self.fps_timer   = time.time()
        self.current_fps = 0.0

    def setup(self):
        """Initialise la caméra et le socket UDP."""
        self.subscriber_id = self.video_proxy.subscribeCamera(
            "NAOStreamer_Video",
            CAM_INDEX,
            CAM_RESOLUTION,
            CAM_COLORSPACE,
            CAM_FPS,
        )
        print("[VIDEO] Caméra souscrite: %s (VGA YUV422 @ %d fps)" % (
            self.subscriber_id, CAM_FPS))

        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 512 * 1024)
        print("[VIDEO] Socket UDP prêt → %s:%d" % (PC_IP, VIDEO_UDP_PORT))

    def run(self):
        try:
            self.setup()
        except Exception as e:
            print("[VIDEO] ERREUR setup: %s" % str(e))
            return

        target_interval = 1.0 / CAM_FPS
        dest = (PC_IP, VIDEO_UDP_PORT)
        print("[VIDEO] Streaming démarré...")

        while not shutdown_event.is_set():
            loop_start = time.time()
            try:
                image = self.video_proxy.getImageRemote(self.subscriber_id)
                if image is None:
                    time.sleep(0.01)
                    continue

                frame_data = image[6]   # données brutes YUV422
                ts_sec     = image[4]   # timestamp NAOqi (secondes)

                self._send_frame(frame_data, ts_sec, dest)
                self.frames_sent += 1
                self.frame_id = (self.frame_id + 1) % 0xFFFFFFFF

                self.fps_counter += 1
                elapsed = time.time() - self.fps_timer
                if elapsed >= 2.0:
                    self.current_fps = self.fps_counter / elapsed
                    self.fps_counter = 0
                    self.fps_timer   = time.time()

                self.video_proxy.releaseImage(self.subscriber_id)

            except Exception as e:
                if not shutdown_event.is_set():
                    print("[VIDEO] Erreur capture: %s" % str(e))
                time.sleep(0.1)
                continue

            elapsed    = time.time() - loop_start
            sleep_time = target_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        self.cleanup()

    def _send_frame(self, frame_data, timestamp_sec, dest):
        """Découpe une frame en chunks UDP et les envoie."""
        data         = bytes(frame_data) if not isinstance(frame_data, bytes) else frame_data
        total_size   = len(data)
        total_chunks = (total_size + UDP_CHUNK_PAYLOAD - 1) // UDP_CHUNK_PAYLOAD

        for i in range(total_chunks):
            offset = i * UDP_CHUNK_PAYLOAD
            chunk  = data[offset:offset + UDP_CHUNK_PAYLOAD]

            # Header : frame_id(4B) chunk_idx(2B) total_chunks(2B) timestamp(4B)
            header = struct.pack("!IHHI",
                self.frame_id, i, total_chunks, timestamp_sec)

            try:
                self.udp_socket.sendto(header + chunk, dest)
            except socket.error as e:
                if not shutdown_event.is_set():
                    print("[VIDEO] Erreur envoi UDP: %s" % str(e))
                break

    def cleanup(self):
        if self.subscriber_id:
            try:
                self.video_proxy.unsubscribe(self.subscriber_id)
                print("[VIDEO] Caméra désabonnée")
            except Exception:
                pass
        if self.udp_socket:
            self.udp_socket.close()
        print("[VIDEO] Streamer arrêté (%d frames, FPS: %.1f)" % (
            self.frames_sent, self.current_fps))


# =====================================================================
#                    THREAD ENVOI AUDIO TCP
# =====================================================================

class AudioSender(threading.Thread):
    """
    Lit les chunks audio depuis la queue de NaoAudioCapture
    et les envoie au PC via TCP.

    Protocole :
      [pcm_length (4B uint32 BE)] [timestamp_ms (8B uint64 BE)] [PCM data]
    """

    def __init__(self, audio_queue):
        threading.Thread.__init__(self)
        self.daemon      = True
        self.name        = "AudioSender"
        self.audio_queue = audio_queue
        self.tcp_socket  = None
        self.connected   = False
        self.chunks_sent  = 0
        self.send_errors  = 0

    def _connect(self):
        """Tente de se connecter au PC, avec retry."""
        while not shutdown_event.is_set():
            try:
                self.tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.tcp_socket.settimeout(5.0)
                self.tcp_socket.connect((PC_IP, AUDIO_TCP_PORT))
                self.tcp_socket.settimeout(None)
                self.tcp_socket.setsockopt(
                    socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.connected = True
                print("[AUDIO-TX] Connecté au PC %s:%d" % (PC_IP, AUDIO_TCP_PORT))
                return True
            except socket.error as e:
                print("[AUDIO-TX] Connexion échouée (%s) — retry dans 3s..." % str(e))
                if self.tcp_socket:
                    self.tcp_socket.close()
                time.sleep(3.0)
        return False

    def run(self):
        if not self._connect():
            return
        print("[AUDIO-TX] Envoi audio démarré...")

        while not shutdown_event.is_set():
            try:
                try:
                    pcm_bytes, ts_ms = self.audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                pcm_len = len(pcm_bytes)
                header  = struct.pack("!IQ", pcm_len, ts_ms)
                self.tcp_socket.sendall(header + pcm_bytes)
                self.chunks_sent += 1

            except socket.error as e:
                if not shutdown_event.is_set():
                    print("[AUDIO-TX] Connexion perdue (%s) — reconnexion..." % str(e))
                    self.connected = False
                    if self.tcp_socket:
                        self.tcp_socket.close()
                    if not self._connect():
                        break

            except Exception as e:
                self.send_errors += 1
                if self.send_errors <= 5 or self.send_errors % 100 == 0:
                    print("[AUDIO-TX] Erreur envoi (#%d): %s" % (
                        self.send_errors, str(e)))

        self.cleanup()

    def cleanup(self):
        if self.tcp_socket:
            try:
                self.tcp_socket.close()
            except Exception:
                pass
        print("[AUDIO-TX] Arrêté (%d chunks, %d erreurs)" % (
            self.chunks_sent, self.send_errors))


# =====================================================================
#                THREAD RÉCEPTION COMMANDES TTS (TCP)
# =====================================================================

class CommandReceiver(threading.Thread):
    """
    Se connecte au serveur de commandes du PC et exécute les messages JSON.

    Protocole :
      [msg_length (4B uint32 BE)] [JSON payload (UTF-8)]

    Messages supportés :
      {"type": "tts",  "text": "Bonjour"}
      {"type": "ping", "ts": <float>}
      {"type": "stop"}
    """

    def __init__(self):
        threading.Thread.__init__(self)
        self.daemon     = True
        self.name       = "CommandReceiver"
        self.tcp_socket = None
        self.connected  = False
        self.messages_received = 0

        self.tts_proxy            = ALProxy("ALTextToSpeech",   NAO_IP, NAO_PORT)
        self.animated_speech_proxy = ALProxy("ALAnimatedSpeech", NAO_IP, NAO_PORT)

        self.tts_proxy.setLanguage("French")
        print("[CMD] TTS configuré en français")

    def _connect(self):
        """Se connecte au serveur de commandes du PC, avec retry."""
        while not shutdown_event.is_set():
            try:
                self.tcp_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.tcp_socket.settimeout(5.0)
                self.tcp_socket.connect((PC_IP, CMD_TCP_PORT))
                self.tcp_socket.settimeout(None)
                self.connected = True
                print("[CMD] Connecté au PC %s:%d" % (PC_IP, CMD_TCP_PORT))
                self._send_status("connected")
                return True
            except socket.error as e:
                print("[CMD] Connexion échouée (%s) — retry dans 3s..." % str(e))
                if self.tcp_socket:
                    self.tcp_socket.close()
                time.sleep(3.0)
        return False

    def run(self):
        if not self._connect():
            return
        print("[CMD] En attente de commandes...")

        while not shutdown_event.is_set():
            try:
                length_data = self._recv_exact(4)
                if length_data is None:
                    break

                msg_length = struct.unpack("!I", length_data)[0]
                if msg_length == 0 or msg_length > 65536:
                    print("[CMD] Taille message invalide (%d) — ignoré" % msg_length)
                    continue

                json_data = self._recv_exact(msg_length)
                if json_data is None:
                    break

                try:
                    message = json.loads(json_data.decode("utf-8"))
                except (ValueError, UnicodeDecodeError) as e:
                    print("[CMD] JSON invalide: %s" % str(e))
                    continue

                self.messages_received += 1
                self._handle_message(message)

            except socket.error as e:
                if not shutdown_event.is_set():
                    print("[CMD] Connexion perdue (%s) — reconnexion..." % str(e))
                    self.connected = False
                    if self.tcp_socket:
                        self.tcp_socket.close()
                    if not self._connect():
                        break

        self.cleanup()

    def _recv_exact(self, n_bytes):
        """Reçoit exactement n_bytes depuis le socket TCP."""
        data = b""
        while len(data) < n_bytes:
            try:
                self.tcp_socket.settimeout(1.0)
                chunk = self.tcp_socket.recv(n_bytes - len(data))
                self.tcp_socket.settimeout(None)
                if not chunk:
                    return None
                data += chunk
            except socket.timeout:
                if shutdown_event.is_set():
                    return None
                continue
            except socket.error:
                return None
        return data

    def _handle_message(self, message):
        """Traite un message JSON reçu du PC."""
        msg_type = message.get("type", "")

        if msg_type == "tts":
            text = message.get("text", "")
            if text:
                text = self._sanitize_tts(text)
                print("[CMD] TTS: '%s'" % text)
                try:
                    self.animated_speech_proxy.say(text)
                except Exception as e:
                    print("[CMD] Erreur TTS: %s" % str(e))
                self._send_status("tts_done")

        elif msg_type == "ping":
            ts = message.get("ts", 0)
            self._send_json({"type": "pong", "ts": ts, "nao_ts": time.time()})

        elif msg_type == "stop":
            print("[CMD] Commande STOP reçue")
            shutdown_event.set()

        else:
            print("[CMD] Type de message inconnu: '%s'" % msg_type)

    def _sanitize_tts(self, text):
        """Nettoie le texte avant de l'envoyer au TTS."""
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        if len(text) > 500:
            text = text[:500]
        # NAOqi attend str (bytes UTF-8), pas unicode
        if isinstance(text, unicode):
            return text.encode("utf-8")
        return str(text)

    def _send_json(self, obj):
        """Envoie un message JSON au PC."""
        try:
            payload = json.dumps(obj).encode("utf-8")
            header  = struct.pack("!I", len(payload))
            self.tcp_socket.sendall(header + payload)
        except socket.error as e:
            print("[CMD] Erreur envoi: %s" % str(e))

    def _send_status(self, status):
        self._send_json({"type": "status", "status": status, "ts": time.time()})

    def cleanup(self):
        if self.tcp_socket:
            try:
                self.tcp_socket.close()
            except Exception:
                pass
        print("[CMD] Arrêté (%d messages reçus)" % self.messages_received)


# =====================================================================
#                          STATUS MONITOR
# =====================================================================

class StatusMonitor(threading.Thread):
    """Affiche périodiquement les statistiques du streaming."""

    def __init__(self, video_streamer, audio_module, audio_sender, cmd_receiver):
        threading.Thread.__init__(self)
        self.daemon        = True
        self.name          = "StatusMonitor"
        self.video         = video_streamer
        self.audio_module  = audio_module
        self.audio_sender  = audio_sender
        self.cmd           = cmd_receiver

    def run(self):
        while not shutdown_event.is_set():
            time.sleep(10.0)
            if shutdown_event.is_set():
                break
            print("=" * 60)
            print("[STATUS] Vidéo  : %d frames | FPS: %.1f" % (
                self.video.frames_sent, self.video.current_fps))
            print("[STATUS] Audio  : %d capturés | %d envoyés | Queue: %d" % (
                self.audio_module.chunks_captured,
                self.audio_sender.chunks_sent,
                self.audio_module.audio_queue.qsize()))
            print("[STATUS] Cmd    : %d reçus | Connecté: %s" % (
                self.cmd.messages_received, self.cmd.connected))
            print("=" * 60)


# =====================================================================
#                        FONCTION PRINCIPALE
# =====================================================================

def _signal_handler(signum, frame):
    print("\n[MAIN] Signal d'arrêt reçu — fermeture en cours...")
    shutdown_event.set()


def main():
    global NaoAudioCapture

    print("=" * 60)
    print("   NAO Streamer")
    print("   NAO → PC (%s)" % PC_IP)
    print("   Vidéo UDP:%d | Audio TCP:%d | Cmd TCP:%d" % (
        VIDEO_UDP_PORT, AUDIO_TCP_PORT, CMD_TCP_PORT))
    print("=" * 60)

    signal.signal(signal.SIGINT,  _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    broker = None

    try:
        # 1. Créer le broker NAOqi (requis pour ALModule audio)
        print("[MAIN] Création du broker NAOqi...")
        broker = ALBroker("NaoStreamerBroker",
            "0.0.0.0", 0,
            NAO_IP, NAO_PORT,
        )
        print("[MAIN] Broker créé")

        # 2. Initialiser le module de capture audio
        print("[MAIN] Initialisation module audio...")
        NaoAudioCapture = NaoAudioCaptureModule("NaoAudioCapture")

        # 3. Démarrer le streamer vidéo
        print("[MAIN] Démarrage streamer vidéo...")
        video_streamer = VideoStreamer()
        video_streamer.start()

        # 4. Démarrer l'envoyeur audio TCP
        print("[MAIN] Démarrage envoyeur audio...")
        audio_sender = AudioSender(NaoAudioCapture.audio_queue)
        audio_sender.start()

        # 5. Démarrer le récepteur de commandes
        print("[MAIN] Démarrage récepteur commandes...")
        cmd_receiver = CommandReceiver()
        cmd_receiver.start()

        # 6. Démarrer la capture audio
        print("[MAIN] Démarrage capture audio...")
        NaoAudioCapture.start()

        # 7. Démarrer le moniteur de statut
        status_monitor = StatusMonitor(
            video_streamer, NaoAudioCapture, audio_sender, cmd_receiver)
        status_monitor.start()

        print("")
        print("[MAIN] *** STREAMING ACTIF — Ctrl+C pour arrêter ***")
        print("")

        while not shutdown_event.is_set():
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[MAIN] Ctrl+C détecté")
        shutdown_event.set()

    except Exception as e:
        print("[MAIN] ERREUR FATALE: %s" % str(e))
        traceback.print_exc()
        shutdown_event.set()

    finally:
        print("[MAIN] Arrêt propre en cours...")
        shutdown_event.set()

        if NaoAudioCapture and NaoAudioCapture.is_subscribed:
            NaoAudioCapture.stop()

        time.sleep(1.0)

        if broker:
            try:
                broker.shutdown()
                print("[MAIN] Broker fermé")
            except Exception:
                pass

        print("[MAIN] NAO Streamer terminé.")


if __name__ == "__main__":
    main()