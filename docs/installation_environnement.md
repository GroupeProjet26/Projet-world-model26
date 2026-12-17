# Configuration de l'environnement Python

Suivez les étapes correspondant à votre système d'exploitation pour créer l'environnement virtuel et installer les dépendances du projet.

---

## 🐧 Linux / macOS

1. **Créer l'environnement virtuel :**
   ```bash
   python3.13 -m venv .venv
   ```

2. **Activer l'environnement virtuel :**
   ```bash
   source ./.venv/bin/activate
   ```
   *(Note : l'ajout de `source` est nécessaire sous Linux pour activer l'environnement dans le terminal courant).*

3. **Installer les dépendances :**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🪟 Windows (PowerShell)

1. **Créer l'environnement virtuel :**
   ```powershell
   py -3.13 -m venv .venv
   ```

2. **Activer l'environnement virtuel :**
   ```powershell
   .venv\Scripts\activate.ps1
   ```

3. **Installer les dépendances :**
   ```powershell
   pip install -r requirements.txt
   ```
