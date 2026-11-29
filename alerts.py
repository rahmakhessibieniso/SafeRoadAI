import pyttsx3
import threading
import queue
import time


class VoiceAlerts:
    def __init__(self, cooldown=5):
        self.messages = queue.Queue()
        self.cooldown = cooldown
        self.last_alert = {}

        self.thread = threading.Thread(
            target=self._speak_worker,
            daemon=True
        )
        self.thread.start()

    def announce(self, level, message):
        if level == "LOW" or not message:
            return

        now = time.time()
        key = f"{level}:{message}"

        if now - self.last_alert.get(key, 0) < self.cooldown:
            return

        self.last_alert[key] = now
        self.messages.put(message)

    def _speak_worker(self):
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.setProperty("volume", 1.0)

            for voice in engine.getProperty("voices"):
                if "french" in voice.name.lower() or "fr-fr" in voice.id.lower():
                    engine.setProperty("voice", voice.id)
                    break

            while True:
                message = self.messages.get()
                try:
                    engine.say(message)
                    engine.runAndWait()
                except Exception as error:
                    print("Erreur audio :", error)
                finally:
                    self.messages.task_done()

        except Exception as error:
            print("Impossible de démarrer les alertes vocales :", error)


def get_alert_message(level, class_name, ttc):
    if level == "HIGH":
        if ttc is not None and ttc < 2:
            return "Danger élevé ! Risque de collision imminent !"

        if class_name == "person":
            return "Attention ! Piéton très proche !"

        return "Attention ! Danger élevé détecté sur la route !"

    if level == "MEDIUM":
        if class_name == "person":
            return "Attention ! Piéton à proximité !"

        return "Attention ! Situation routière à risque !"

    return None