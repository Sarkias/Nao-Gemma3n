#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
conversation_manager.py — Gestion de l'historique conversationnel
==================================================================
Maintient l'historique des échanges pour les inférences multi-tours
avec Gemma-3n via apply_chat_template().

Contraintes :
  - Format compatible Gemma-3n chat template (role "model" pas "assistant")
  - L'historique ne contient QUE du texte (pas d'audio des turns précédents)
  - Fenêtre glissante configurable pour limiter l'usage du contexte
  - Thread-safe pour utilisation depuis GemmaInferenceThread
"""

import threading
import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


# ─── Prompt Système NAO ───────────────────────────────────────────────────────

SYSTEM_PROMPT_FR = (
    "Tu es NAO, un robot humanoïde social, aimable et curieux. "
    "Tu interagis avec des personnes en utilisant ta caméra (vision) et tes microphones (ouïe). "
    "Réponds TOUJOURS en français, de façon concise (2 à 3 phrases maximum). "
    "Sois chaleureux, naturel et légèrement enjoué. Évite les formulations trop formelles. "
    "Si tu n'es pas sûr de ce que tu vois ou entends, dis-le honnêtement. "
    "Ne commence jamais ta réponse par 'Bien sûr!' ou des formules vides. "
    "Réponds directement et de façon engageante."
)

# Réponse d'acquittement du système (premier turn modèle)
SYSTEM_ACK_FR = "Compris ! Je suis prêt à interagir."


# ─── Classe ConversationManager ───────────────────────────────────────────────

class ConversationManager:
    """
    Gère l'historique multi-tours pour Gemma-3n.

    Format des messages compatible apply_chat_template() :
      role : "system" | "user" | "model"  (Gemma utilise "model", pas "assistant")
      content : list de {type, text/image/audio}

    IMPORTANT : L'historique transmis au modèle ne contient QUE du texte.
    Les audio et images des tours précédents sont résumés/supprimés pour
    éviter la consommation excessive de tokens.
    """

    def __init__(self, max_turns: int = 6):
        """
        Args:
            max_turns: Nombre maximum de tours utilisateur/modèle conservés.
                       Chaque "tour" = 1 message user + 1 message model.
                       Au-delà, les plus anciens sont supprimés (fenêtre glissante).
        """
        self.max_turns    = max_turns
        self._history     = []   # Liste de dicts {role, content}
        self._turn_count  = 0    # Compteur de tours (pour stats)
        self._lock        = threading.Lock()

        logger.info(f"[CONV] ConversationManager initialisé (max_turns={max_turns}).")

    def get_history_for_inference(self) -> list:
        """
        Retourne l'historique complet formaté pour apply_chat_template().

        Structure retournée :
          [
            {"role": "system",  "content": [{"type": "text", "text": "..."}]},
            {"role": "user",    "content": [{"type": "text", "text": "..."}]},
            {"role": "model",   "content": [{"type": "text", "text": "..."}]},
            ...
          ]

        Le tour utilisateur COURANT (avec audio+image) sera ajouté par GemmaEngine.
        """
        with self._lock:
            # Construire : [system] + fenêtre des N derniers tours
            system_turn = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": SYSTEM_PROMPT_FR}]
                }
            ]

            # Fenêtre glissante : garder max_turns * 2 messages (user + model)
            window = self._history[-(self.max_turns * 2):]

            return system_turn + window

    def add_user_turn_from_transcription(self, text: str):
        """
        Ajoute un tour utilisateur avec sa transcription textuelle.
        À appeler APRÈS avoir reçu la réponse Gemma (pour la prochaine inférence).

        Args:
            text: Transcription ou description de ce que l'utilisateur a dit/fait.
        """
        with self._lock:
            msg = {
                "role": "user",
                "content": [{"type": "text", "text": text.strip()}]
            }
            self._history.append(msg)
            self._trim_if_needed()
            logger.debug(f"[CONV] Tour utilisateur ajouté : {text[:60]}...")

    def add_assistant_turn(self, response_text: str):
        """
        Ajoute la réponse générée par Gemma à l'historique.

        Args:
            response_text: Texte généré par Gemma-3n (réponse NAO).
        """
        with self._lock:
            self._turn_count += 1
            msg = {
                "role": "model",   # Gemma-3n utilise "model" pas "assistant"
                "content": [{"type": "text", "text": response_text.strip()}]
            }
            self._history.append(msg)
            logger.debug(f"[CONV] Réponse NAO (tour {self._turn_count}) : {response_text[:60]}...")

    def clear(self):
        """Efface complètement l'historique (nouvelle conversation)."""
        with self._lock:
            self._history   = []
            self._turn_count = 0
            logger.info("[CONV] Historique effacé.")

    def _trim_if_needed(self):
        """
        Troncature de l'historique si la fenêtre maximale est dépassée.
        Appelé depuis un contexte déjà locké.
        """
        max_messages = self.max_turns * 2  # user + model par tour
        while len(self._history) > max_messages:
            self._history.pop(0)
            logger.debug("[CONV] Message ancien supprimé (fenêtre glissante).")

    @property
    def turn_count(self) -> int:
        """Nombre de tours complétés."""
        return self._turn_count

    @property
    def history_length(self) -> int:
        """Nombre de messages dans l'historique."""
        with self._lock:
            return len(self._history)

    def get_summary(self) -> str:
        """Résumé de l'état courant pour debug."""
        with self._lock:
            return (
                f"ConversationManager("
                f"turns={self._turn_count}, "
                f"messages={len(self._history)}, "
                f"max_turns={self.max_turns})"
            )

    def __repr__(self) -> str:
        return self.get_summary()
