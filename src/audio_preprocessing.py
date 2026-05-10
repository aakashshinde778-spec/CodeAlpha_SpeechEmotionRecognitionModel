import librosa
import numpy as np
import pandas as pd

def get_audio_features(path, sampling_rate=44100, duration=2.5, offset=0.5):
    """
    Extracts MFCC features from a single audio file.
    Matches the logic: Load -> 44.1kHz -> 2.5s duration -> 0.5s offset -> Mean of 13 MFCCs.
    """
    try:
        # 1. Load the audio file
        X, sample_rate = librosa.load(
            path, 
            res_type='kaiser_fast',
            duration=duration,
            sr=sampling_rate,
            offset=offset
        )
        
        # 2. Extract MFCCs
        # n_mfcc=13 matches your specific model input requirement
        mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=13)
        
        # 3. Calculate mean across the time axis (axis=0)
        # This results in a feature vector representing the audio's characteristics
        mfccs_processed = np.mean(mfccs, axis=0)
        
        return mfccs_processed

    except Exception as e:
        print(f"Error processing {path}: {e}")
        return None

def process_dataset(path_list):
    """
    Optional: Helper to run the loop over a list of file paths
    """
    features = []
    for path in path_list:
        feat = get_audio_features(path)
        if feat is not None:
            features.append(feat)
    return pd.DataFrame(features)