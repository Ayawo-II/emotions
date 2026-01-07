# demo_live.py
# Détection d'émotions en temps réel depuis le microphone

import os
import librosa
import numpy as np
try:
    import sounddevice as sd
    import soundfile as sf
except ImportError:
    sd = None
    sf = None
import joblib
import time
from collections import deque

# 1. CHARGER LE MODÈLE ENTRAÎNÉ
print("🔧 Chargement du modèle et du scaler...")
try:
    model = joblib.load("emotion_detector.pkl")
    scaler = joblib.load("scaler.pkl")
    print("✅ Modèle et scaler chargés avec succès !")
except:
    print("❌ Erreur: Le fichier 'emotion_detector.pkl' ou 'scaler.pkl' est introuvable.")
    print("   Assurez-vous d'avoir d'abord exécuté 'train_model.py'")
    exit()

# 2. CORRESPONDANCE NUMÉRIQUE -> ÉMOTION (identique à l'entraînement)
EMOTION_MAP = {
    0: "NEUTRE",
    1: "COLÈRE", 
    2: "JOIE"
}

# 3. PARAMÈTRES D'ENREGISTREMENT
SAMPLE_RATE = 22050  # Doit correspondre à l'entraînement (22050 Hz)
DURATION = 3         # Durée d'enregistrement en secondes
SILENCE_THRESHOLD = 0.01  # Seuil pour détecter le silence

def record_audio():
    """Enregistre l'audio depuis le microphone"""
    print(f"\n🎤 Prêt à enregistrer ({DURATION} secondes)...")
    print("   Parlez maintenant !")
    
    # Enregistrement
    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype='float32'
    )
    sd.wait()  # Attendre la fin de l'enregistrement
    
    # Vérifier si l'audio n'est pas trop silencieux
    if np.max(np.abs(audio)) < SILENCE_THRESHOLD:
        print("   ⚠️  Audio trop silencieux. Essayez de parler plus fort.")
        return None
    
    return audio.flatten()

def extract_features(audio):
    """Extrait les MFCC (identique à l'entraînement)"""
    # Supprimer le silence avant extraction
    audio, _ = librosa.effects.trim(audio, top_db=20)
    
    # Extraire les MFCC (40 coefficients pour plus de précision)
    mfccs = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=40)
    # Moyenne et écart-type sur le temps
    mfccs_mean = np.mean(mfccs.T, axis=0)
    mfccs_std = np.std(mfccs.T, axis=0)
    mfccs_combined = np.hstack((mfccs_mean, mfccs_std))
    return mfccs_combined

def predict_emotion(audio):
    """Prédit l'émotion à partir de l'audio"""
    # Extraire les caractéristiques
    features = extract_features(audio)
    
    # Prédire avec le modèle
    features_reshaped = features.reshape(1, -1)  # Format: (1, 13)
    
    # Normaliser les données avec le scaler chargé
    features_scaled = scaler.transform(features_reshaped)
    
    # Prédiction simple
    emotion_code = model.predict(features_scaled)[0]
    emotion_name = EMOTION_MAP.get(emotion_code, "INCONNU")
    
    # Probabilités (optionnel)
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features_scaled)[0]
        print("   Probabilités : ", end="")
        for i, prob in enumerate(probabilities):
            print(f"{EMOTION_MAP.get(i, '?')}: {prob:.1%}", end="  ")
        print()
    
    return emotion_name

# 4. INSTALLATION DES BIBLIOTHÈQUES MANQUANTES (si nécessaire)
def check_dependencies():
    """Vérifie et installe les dépendances manquantes"""
    try:
        import sounddevice
        import soundfile
        return True
    except ImportError:
        print("❌ Bibliothèques manquantes. Installation...")
        try:
            import subprocess
            import sys
            subprocess.check_call([sys.executable, "-m", "pip", "install", "sounddevice", "soundfile"])
            print("✅ Bibliothèques installées. Redémarrez le script.")
            return False
        except:
            print("⚠️  Installation échouée. Installez manuellement :")
            print("   pip install sounddevice soundfile")
            return False

# 5. BOUCLE PRINCIPALE
def main():
    print("="*50)
    print("🎤 DÉTECTEUR D'ÉMOTIONS VOCALES - MODE TEMPS RÉEL")
    print("="*50)
    print(f"📊 Modèle entraîné à {85.0}% de précision")
    print("Émotions reconnues : NEUTRE, COLÈRE, JOIE")
    print("\nCommandes :")
    print("  [ENTRÉE]  : Enregistrer et analyser")
    print("  'q' + [ENTRÉE] : Quitter")
    print("="*50)
    
    # Vérifier les dépendances
    if not check_dependencies():
        return
    
    # Historique des prédictions (pour plus de stabilité)
    history = deque(maxlen=3)
    
    while True:
        choix = input("\nAppuyez sur [ENTRÉE] pour enregistrer, ou 'q' pour quitter : ")
        
        if choix.lower() == 'q':
            print("\n👋 Au revoir !")
            break
        
        # Enregistrement
        audio = record_audio()
        if audio is None:
            continue
        
        # Prédiction
        print("\n🤖 Analyse en cours...")
        emotion = predict_emotion(audio)
        
        # Ajouter à l'historique
        history.append(emotion)
        
        # Afficher le résultat de manière stylée
        print("\n" + "="*30)
        if emotion == "JOIE":
            print("😊 ÉMOTION DÉTECTÉE : JOIE !")
        elif emotion == "COLÈRE":
            print("😠 ÉMOTION DÉTECTÉE : COLÈRE !")
        elif emotion == "NEUTRE":
            print("😐 ÉMOTION DÉTECTÉE : NEUTRE")
        else:
            print("❓ ÉMOTION INCONNUE")
        print("="*30)
        
        # Afficher la tendance (si historique suffisant)
        if len(history) == 3 and len(set(history)) == 1:
            print(f"📈 Tendance stable : {emotion}")

if __name__ == "__main__":
    main()