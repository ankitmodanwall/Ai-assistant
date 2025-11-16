# seno_improved.py
# Improved Seno assistant: bandpass + ambient calibration + Vosk offline recognition
import os, sys, time, json, webbrowser, datetime
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import pyttsx3
import pywhatkit
import wikipedia
import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

# -------- CONFIG --------
MODEL_DIR = "model"           # must be a Vosk model folder in same directory
WAKE_WORD = "hi"
MIC_INDEX = None              # set integer to force device (None = auto)
WAKE_CHUNK_SECONDS = 0.6      # short chunk for wake detection (0.4-0.8 good)
COMMAND_SECONDS = 6           # record length for command
SAMPLE_WIDTH = 2              # bytes per sample for PCM16
BAND_LOW = 300.0              # bandpass low cutoff (Hz)
BAND_HIGH = 3400.0            # bandpass high cutoff (Hz)
AMBIENT_CAL_SECONDS = 1.5     # seconds to capture ambient noise at startup
APPS = {
    "notepad": r"C:\Windows\system32\notepad.exe",
    "calculator": r"C:\Windows\System32\calc.exe",
    "vscode": r"C:\Users\ankit\AppData\Local\Programs\Microsoft VS Code\Code.exe",
}
# ------------------------

# TTS
engine = pyttsx3.init()
engine.setProperty("rate", 160)

def speak(text):
    print("Assistant:", text)
    engine.say(text)
    engine.runAndWait()

def beep():
    try:
        import winsound
        winsound.Beep(900, 110); winsound.Beep(1200, 90)
    except Exception:
        pass

def find_device(preferred=None):
    try:
        devs = sd.query_devices()
    except Exception as e:
        print("Error querying devices:", e); return None, None
    # try preferred
    if preferred is not None:
        try:
            info = sd.query_devices(preferred)
            if info['max_input_channels'] > 0:
                return preferred, int(info['default_samplerate'])
        except Exception:
            pass
    # auto-detect by opening tiny streams
    for i,d in enumerate(devs):
        if d['max_input_channels'] <= 0:
            continue
        sr = int(d.get('default_samplerate') or 16000)
        try:
            with sd.InputStream(samplerate=sr, device=i, channels=1):
                return i, sr
        except Exception:
            continue
    return None, None

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass(data_float, fs):
    if len(data_float) < 3:
        return data_float
    b, a = butter_bandpass(BAND_LOW, BAND_HIGH, fs, order=4)
    try:
        filtered = filtfilt(b, a, data_float)
    except Exception:
        # fallback to no filtering if filtfilt fails
        return data_float
    return filtered

def pcm16_bytes_to_float32(audio_bytes):
    # convert PCM16 bytes -> float32 in [-1,1]
    arr = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return arr

def float32_to_pcm16_bytes(arr):
    clipped = np.clip(arr, -1.0, 1.0)
    ints = (clipped * 32767).astype(np.int16)
    return ints.tobytes()

def calibrate_ambient(device, samplerate):
    print(f"Calibrating ambient noise for {AMBIENT_CAL_SECONDS}s on device {device}...")
    frames = int(AMBIENT_CAL_SECONDS * samplerate)
    data = sd.rec(frames, samplerate=samplerate, channels=1, dtype='int16', device=device)
    sd.wait()
    arr = data.flatten().astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(arr**2)) if arr.size else 0.0
    print("Ambient RMS:", rms)
    return rms

def normalize_for_rms(arr_float, target_rms=0.08, ambient_rms=0.0):
    # subtract ambient mean and scale so speech RMS ~ target_rms (avoid dividing by tiny numbers)
    arr = arr_float - np.mean(arr_float)
    rms = np.sqrt(np.mean(arr**2)) + 1e-9
    desired = max(target_rms, ambient_rms * 1.5)
    gain = desired / rms
    return arr * gain

def feed_vosk(recognizer, pcm_bytes):
    # feed bytes in chunks and return final text
    CHUNK = 4000
    text = ""
    for i in range(0, len(pcm_bytes), CHUNK):
        block = pcm_bytes[i:i+CHUNK]
        if recognizer.AcceptWaveform(block):
            res = json.loads(recognizer.Result())
            text += " " + res.get("text","")
    resf = json.loads(recognizer.FinalResult())
    text += " " + resf.get("text","")
    return text.strip()

def handle_command_text(t):
    text = (t or "").lower().strip()
    print("Command:", text)
    if not text:
        speak("I didn't catch that.")
        return
    if any(x in text for x in ["stop","exit","quit","bye"]):
        speak("Goodbye.")
        sys.exit(0)
    if "time" in text:
        speak("The time is " + datetime.datetime.now().strftime("%I:%M %p"))
        return
    if "wikipedia" in text:
        q = text.replace("wikipedia","").strip()
        if q:
            try:
                s = wikipedia.summary(q, sentences=2)
                speak(s)
            except:
                speak("No Wikipedia result.")
        else:
            speak("What should I search on Wikipedia?")
        return
    for name,path in APPS.items():
        if name in text:
            if os.path.exists(path):
                speak("Opening " + name)
                os.startfile(path)
            else:
                speak("App path not configured for " + name)
            return
    if text.startswith("play "):
        q = text.replace("play","").strip()
        speak("Playing " + q)
        try:
            pywhatkit.playonyt(q)
        except:
            speak("Failed to open YouTube.")
        return
    speak("I'll search the web for that.")
    webbrowser.open("https://www.google.com/search?q=" + text.replace(" ", "+"))

def main():
    if not os.path.isdir(MODEL_DIR):
        print("Vosk model directory not found at:", MODEL_DIR)
        print("Download a Vosk model and put it in folder named 'model'")
        return

    print("Loading Vosk model...")
    model = Model(MODEL_DIR)

    # detect mic
    speak("Say hi to start and detecting microphone.")
    device, sr = find_device(MIC_INDEX)
    if device is None:
        speak("No working microphone found. Please set MIC_INDEX after checking sd.query_devices().")
        return
    print("Using device index", device, "sample rate", sr, sd.query_devices(device)['name'])

    ambient_rms = calibrate_ambient(device, sr)
    target_rms = max(ambient_rms * 3.0, 0.06)  # target stronger than ambient

    rec_standby = KaldiRecognizer(model, sr)

    speak("your assistant is ready. Say 'hi' to wake me.")
    try:
        while True:
            # record short wake chunk
            frames = int(WAKE_CHUNK_SECONDS * sr)
            data = sd.rec(frames, samplerate=sr, channels=1, dtype='int16', device=device)
            sd.wait()
            pcm_bytes = data.tobytes()

            # convert to float, filter, normalize, convert back to pcm for Vosk
            float_audio = pcm16_bytes_to_float32(pcm_bytes)
            filtered = apply_bandpass(float_audio, sr)
            normed = normalize_for_rms(filtered, target_rms=target_rms, ambient_rms=ambient_rms)
            proc_bytes = float32_to_pcm16_bytes(normed)

            # feed partial or final to recognizer
            if rec_standby.AcceptWaveform(proc_bytes):
                res = json.loads(rec_standby.Result())
                text = res.get("text","")
            else:
                res = json.loads(rec_standby.PartialResult())
                text = res.get("partial","")
            print("Standby heard:", repr(text))

            if WAKE_WORD.lower() in (text or "").lower():
                beep(); speak("Yes? Please say your command.")
                # record longer command
                frames = int(COMMAND_SECONDS * sr)
                data = sd.rec(frames, samplerate=sr, channels=1, dtype='int16', device=device)
                sd.wait()
                cmd_bytes = data.tobytes()

                # process command audio the same way
                fl = pcm16_bytes_to_float32(cmd_bytes)
                fl = apply_bandpass(fl, sr)
                fl = normalize_for_rms(fl, target_rms=target_rms, ambient_rms=ambient_rms)
                cmd_proc = float32_to_pcm16_bytes(fl)

                # feed to fresh recognizer and get text
                rec_cmd = KaldiRecognizer(model, sr)
                cmd_text = feed_vosk(rec_cmd, cmd_proc)
                speak("You said: " + (cmd_text or "nothing"))
                handle_command_text(cmd_text)
                speak("Standing by.")
            time.sleep(0.01)
    except KeyboardInterrupt:
        speak("Interrupted. Bye.")
    except Exception as e:
        print("Fatal error:", e)
        speak("An error occurred. Check console.")

if __name__ == "__main__":
    main()
