# 1. Emotion-Based Music Therapy System
## Introduction

This project combines facial emotion recognition with music recommendation to create a real-time, emotion-aware music therapy tool. It uses a CNN (AlexNet architecture) trained on the FER2013 dataset to detect one of seven emotions from a live webcam feed. The detected emotion is mapped to a music cluster generated from the Spotify 1.2M Songs Dataset using KMeans clustering, and a matching song is recommended from that cluster.

The repository already includes:
- A pretrained emotion recognition model (emotion_recognition_model.keras)
- A smaller, relevant Spotify dataset with cluster assignments (tracks_features_with_clusters.csv)

## Running from Scratch

If you wish to train the model and generate the full dataset yourself:

- Download the FER2013 Dataset
  -  Available from [Kaggle: FER2013](https://www.kaggle.com/datasets/msambare/fer2013)
  -  Unzip it and place the train/ and test/ folders inside the music-therapy/ folder.

- Download the Spotify 1.2M+ Songs Dataset
  - Available from [Kaggle: Spotify Million Song Dataset](https://www.kaggle.com/datasets/rodolfofigueroa/spotify-12m-songs)
  - Extract tracks_features.csv and place it inside the music-therapy/ folder.

- Run model_training.ipynb to train your own CNN model.
- Run spotify_music_analysis.ipynb to perform KMeans clustering and generate the cluster mapping file.
- Launch main.py to start real-time emotion detection and music recommendation.

# 2. Wine Quality Prediction
## Introduction

This project predicts wine quality scores based on physicochemical measurements using various machine learning techniques. Several regressors were tested (Linear Regression, Random Forest, XGBoost), along with feature engineering experiments (adding acid and sulfur ratios, removing low-importance features). The best-performing model was a RandomForestRegressor tuned with GridSearchCV, achieving:

- MAE: 0.4247
- RMSE: 0.5930
- R² Score: 0.4550

The project demonstrates data preprocessing, exploratory data analysis, feature engineering, model selection, and hyperparameter tuning for regression problems.
