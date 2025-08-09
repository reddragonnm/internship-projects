# Introduction

The Emotion-Based Music Therapy System is an AI-powered application that aims to enhance emotional well-being by tailoring music recommendations to the user’s current emotional state. Using a real-time webcam feed, the system detects facial expressions and classifies them into one of seven emotions: angry, disgust, fear, happy, neutral, sad, and surprise. Based on the detected emotion, the system then suggests a suitable music track from a pre-clustered music dataset.

The emotion detection component is built using a convolutional neural network (CNN) trained on the FER2013 dataset, a well-known benchmark for facial emotion recognition. For the music recommendation, over 1.2 million songs from Spotify are analyzed and grouped into 7 clusters using unsupervised learning (KMeans clustering) based on audio features like valence, energy, danceability, and tempo. Each cluster is mapped to an emotion category.

By integrating computer vision, supervised deep learning, and unsupervised data clustering, this project creates a unique real-time feedback loop where a user's emotion dynamically influences the music they experience—offering a novel form of music therapy enhanced by artificial intelligence.

# Dataset Overview

## FER2013

The FER2013 (Facial Expression Recognition 2013) dataset is a widely used benchmark for training and evaluating emotion recognition models. It consists of grayscale images of human faces, each with dimensions of 48x48 pixels. The faces in the dataset have been automatically registered and aligned to ensure that each face is roughly centered and occupies a consistent portion of the image frame, which improves the effectiveness of training deep learning models.

Each image in the dataset is labeled with one of seven discrete emotion categories based on the facial expression:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

The dataset is split into two main subsets:

- Training Set: 28,709 images
- Public Test Set: 3,589 images

This dataset presents a challenging real-world scenario for emotion classification due to the variability in facial features, lighting conditions, and subtlety of expressions. It serves as the foundation for the supervised learning component of this project, where a Convolutional Neural Network (CNN) is trained to classify emotions from facial input.

## Spotify 1.2M+ Track Features

The Spotify 1.2M Songs Dataset is a large-scale collection of music tracks enriched with audio features obtained via the Spotify Web API. The dataset, stored in the file tracks_features.csv, contains detailed metadata and quantitative descriptors for over 1.2 million songs, spanning a wide variety of genres, moods, and styles.

Each entry in the dataset includes the following columns:

- name – Name of the song
- artists – Artists who performed the song
- danceability – A measure of how suitable a track is for dancing (0.0 to 1.0)
- energy – Perceptual measure of intensity and activity (0.0 to 1.0)
- loudness – Overall loudness in decibels (dB)
- speechiness – Presence of spoken words in the track
- acousticness – Confidence measure of whether the track is acoustic
- instrumentalness – Predicts whether a track contains vocals
- liveness – Detects the presence of an audience in the recording

These features were selected due to their relevance to emotional perception in music. In this project, this dataset was used in the unsupervised learning phase, where KMeans clustering grouped the songs into 7 mood-based clusters. Each cluster was then mapped to an emotional category corresponding to those used in the facial expression recognition component. This allowed the system to recommend music not just randomly, but based on a structured understanding of a track’s emotional tone, enabling personalized and emotionally resonant music therapy.

# Supervised Learning: Emotion Recognition

## CNN Architecture and Training

The Convolutional Neural Network (CNN) used for facial emotion recognition in this project is based on the AlexNet architecture, which has been adapted to handle 48×48 pixel grayscale images from the FER2013 dataset.

Key components of the architecture include:

- Convolutional Layers: Multiple layers with ReLU activation for spatial feature extraction
- Batch Normalization: Applied after convolutional layers to stabilize and speed up training
- Max Pooling Layers: Used to reduce spatial dimensions and extract dominant features
- Fully Connected Layers: Capture high-level features and perform classification
- Softmax Output: Final layer outputs probabilities for each of the 7 emotion classes

The model was implemented using Keras and designed to balance depth and efficiency given the relatively small input image size.

## Model Training and Performance

The model was trained on the FER2013 dataset with the following setup:

- Optimizer: Adam
- Loss Function: Categorical Cross-Entropy
- Epochs: 50
- Batch Size: 64

After training, the model achieved a test accuracy of 56% on the FER2013 public test set. While this performance is respectable given the simplicity of the model and dataset variability, it is still below the best known CNN-based results on FER2013, which reach around 63% accuracy.

This indicates that while the model is functional and effective for real-time use, further improvements such as deeper architectures, data augmentation, or ensemble methods could be explored to enhance accuracy.

# Unsupervised Learning: Music Clustering

To recommend music that aligns with specific emotional states, the Spotify 1.2M songs dataset was clustered using unsupervised learning. The KMeans clustering algorithm was applied to a selected subset of meaningful audio features that influence the emotional tone of a track. These features included:
acousticness, danceability, energy, instrumentalness, liveness, loudness, speechiness, and tempo.

All features were first standardized to ensure uniform contribution to the clustering process. The dataset was then grouped into 7 clusters, corresponding to the seven emotion categories used in facial expression recognition.

Once clustering was complete, each cluster's average feature profile was analyzed, and clusters were manually mapped to emotions based on the general mood characteristics inferred from their audio traits. For example, clusters with high energy and valence were mapped to emotions like happy or surprise, while clusters with low energy and high acousticness were linked to sad or fear.

This mapping enabled the system to respond to a user’s detected emotion with music that not only matches in tone but is also grounded in data-driven grouping of musical content.

# System Integration

The complete emotion-based music therapy pipeline was integrated into a real-time application using OpenCV and the trained CNN model. The system captures video from the user's webcam and uses a Haar Cascade Classifier to detect faces in each frame. Once a face is detected, it is cropped, resized to 48×48 pixels, and normalized before being passed to the CNN for emotion prediction.

To prevent erratic or overly frequent changes in music, the system introduces a temporal stability threshold. An emotion must be consistently detected for a specific duration before a music recommendation is triggered. This ensures that only genuine, sustained emotions result in a track switch, improving the system’s robustness and user experience.

Each detected emotion is mapped to a corresponding music cluster derived from KMeans clustering. When the threshold is met, the system selects a random track from the relevant cluster and prints the recommendation. Note that the system does not use the Spotify API for playback—it only suggests tracks by displaying the song name and artist information in the console.

This real-time feedback loop between facial emotion detection and music recommendation offers an interactive and emotionally responsive user experience, demonstrating the effective integration of computer vision, deep learning, and unsupervised learning.

# Conclusion

This project allowed me to explore the intersection of computer vision, machine learning, and music therapy, leading to the development of a functional real-time system that reacts to human emotions through music recommendations. I learned how to train a CNN for facial expression recognition, preprocess high-dimensional music data, and apply clustering to uncover mood-related patterns in audio features.

One of the key challenges I faced was ensuring reliable real-time emotion detection using webcam input, especially under varying lighting conditions and facial angles. Additionally, mapping music clusters to emotions required careful manual tuning, as subjective interpretation plays a significant role.

Looking forward, I see promising areas for improvement. Instead of relying on Haar cascades, I could use MediaPipe’s Face Mesh by Google to extract facial landmarks with higher precision and robustness. These landmarks could be fed into a more interpretable and lightweight model like a random forest or a perceptron, potentially improving accuracy and performance, especially on edge devices. These enhancements would make the system more accurate, efficient, and adaptable for real-world applications.
