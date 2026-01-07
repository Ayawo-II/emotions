# train_model.py
# Script d'entraînement pour la détection d'émotions vocales

# 1. IMPORTER LES OUTILS
import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib  # Pour sauvegarder le modèle

# 2. CONFIGURATION (À MODIFIER SI BESOIN)
# --- CHEMIN ABSOLU VERS VOTRE DATASET ---
# Remplacez ce chemin par le vôtre si nécessaire
DATASET_PATH = r"Z:\PROJETS\projets_classe\BIG DATA\emotion_detection\dataset"
# -----------------------------------------

# 3. MAPPAGE DES ÉMOTIONS (DOSSIER -> NUMÉRO)
# ATTENTION : Utilisez les noms EXACTS de vos dossiers
EMOTIONS = {
    "neutre": 0,    # Votre dossier s'appelle "neutre"
    "colere": 1,    # Votre dossier s'appelle "colere"
    "joie": 2       # Votre dossier s'appelle "joie"
}

# 4. PRÉPARER LES LISTES POUR LES DONNÉES
features = []   # Stockera les MFCC (caractéristiques audio)
labels = []     # Stockera les numéros d'émotion correspondants

def add_noise(data, noise_factor=0.005):
    """Ajoute du bruit blanc au signal audio"""
    noise = np.random.randn(len(data))
    augmented_data = data + noise_factor * noise
    return augmented_data

def extract_features_from_signal(signal, sample_rate):
    """Fonction auxiliaire pour extraire les features"""
    # MFCC avec 40 coefficients pour plus de détails
    mfccs = librosa.feature.mfcc(y=signal, sr=sample_rate, n_mfcc=40)
    mfccs_mean = np.mean(mfccs.T, axis=0)
    mfccs_std = np.std(mfccs.T, axis=0)
    return np.hstack((mfccs_mean, mfccs_std))

print("🚀 Début du traitement des fichiers audio (avec augmentation de données)...\n")

# 5. PARCOURIR LE DATASET ET EXTRAIRE LES CARACTÉRISTIQUES
for emotion_name, emotion_code in EMOTIONS.items():
    # Chemin complet du dossier de l'émotion
    emotion_folder = os.path.join(DATASET_PATH, emotion_name)
    
    # Vérifier que le dossier existe
    if not os.path.exists(emotion_folder):
        print(f"⚠️ Attention: Le dossier '{emotion_folder}' n'existe pas. Vérifiez le chemin.")
        continue
    
    print(f"📁 Traitement : {emotion_name}...")
    fichiers_traités = 0
    
    # Parcourir tous les fichiers .wav du dossier
    for filename in os.listdir(emotion_folder):
        if filename.lower().endswith('.wav'):
            # Chemin complet du fichier
            file_path = os.path.join(emotion_folder, filename)
            
            try:
                # 5a. Charger le fichier audio
                signal, sample_rate = librosa.load(file_path, sr=22050)  # Standardisation à 22.05 kHz
                
                # Supprimer le silence au début et à la fin
                signal, _ = librosa.effects.trim(signal, top_db=20)

                # 5b. Extraire les caractéristiques (Original)
                features.append(extract_features_from_signal(signal, sample_rate))
                labels.append(emotion_code)

                # 5c. Extraire les caractéristiques (Version Bruibée)
                # On simule un micro de mauvaise qualité
                noise_signal = add_noise(signal)
                features.append(extract_features_from_signal(noise_signal, sample_rate))
                labels.append(emotion_code)

                fichiers_traités += 2 # On compte double
                
            except Exception as e:
                print(f"   ❌ Erreur avec {filename}: {e}")
    
    print(f"   ✅ {fichiers_traités} fichiers traités")

# 6. VÉRIFICATION DES DONNÉES RECUEILLIES
if len(features) == 0:
    print("\n❌ Aucune donnée traitée. Vérifiez votre dataset.")
    exit()

print(f"\n✅ {len(features)} fichiers audio traités avec succès !")

# 7. PRÉPARATION POUR L'APPRENTISSAGE
# Convertir en tableaux NumPy
X = np.array(features)  # Caractéristiques
y = np.array(labels)    # Labels

# Séparation en données d'entraînement (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n📊 Répartition des données :")
print(f"   - Entraînement : {X_train.shape[0]} échantillons")
print(f"   - Test : {X_test.shape[0]} échantillons")
print(f"   - Dimensions : {X_train.shape[1]} caractéristiques par échantillon")

# 8. CRÉATION ET ENTRAÎNEMENT DU MODÈLE
print("\n🎓 Entraînement du modèle SVM (Kernel RBF)...")

# Normalisation des données
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Sauvegarder le scaler pour l'utiliser en live
joblib.dump(scaler, "scaler.pkl")
print("   ✅ Scaler sauvegardé (scaler.pkl)")

model = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=42)
model.fit(X_train, y_train)
print("   ✅ Modèle entraîné !")

# 9. ÉVALUATION DU MODÈLE
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred) * 100

print(f"\n📈 PERFORMANCE DU MODÈLE :")
print(f"   - Précision sur le jeu de test : {accuracy:.1f}%")
print(f"   - Échantillons bien classés : {np.sum(y_pred == y_test)}/{len(y_test)}")

# 10. SAUVEGARDE DU MODÈLE
MODEL_FILENAME = "emotion_detector.pkl"
joblib.dump(model, MODEL_FILENAME)

print(f"\n💾 MODÈLE SAUVEGARDÉ :")
print(f"   - Fichier : '{MODEL_FILENAME}'")
print(f"   - Taille : {os.path.getsize(MODEL_FILENAME) / 1024:.1f} Ko")
print(f"   - Émotions reconnues : {list(EMOTIONS.keys())}")

# 11. PRÉPARATION POUR LA DÉMO
print("\n" + "="*50)
print("🎤 POUR LA DÉMO EN DIRECT :")
print("="*50)
print("1. Créez un nouveau fichier 'demo_live.py'")
print("2. Chargez le modèle avec:")
print("   model = joblib.load('emotion_detector.pkl')")
print("3. Enregistrez votre voix et appliquez les mêmes MFCC")
print("4. Utilisez model.predict() pour obtenir l'émotion!")

# 12. AFFICHER LA CORRESPONDANCE NUMÉRO -> ÉMOTION
print("\n🔢 CORRESPONDANCE NUMÉRIQUE :")
for emotion_name, emotion_code in EMOTIONS.items():
    print(f"   {emotion_code} = {emotion_name}")

print("\n✅ Script terminé avec succès !")
print("🎯 Votre modèle est prêt pour la démo en direct.")