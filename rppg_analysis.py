import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, hilbert
from scipy.fft import fft, fftfreq
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix

# ----------------------------
# Parameters
# ----------------------------
fs = 30          # sampling frequency (Hz)
duration = 10    # duration of each signal in seconds
t = np.linspace(0, duration, fs * duration, endpoint=False)
n_samples = 50   # number of samples per class

# Frequency band for heart rate: 0.8-4.2 Hz (48-252 BPM)
low_cut = 0.8
high_cut = 4.2

# ----------------------------
# Helper Functions
# ----------------------------

def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def bandpass_filter(data, lowcut, highcut, fs, order=3):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def generate_dummy_signal(is_real, t):
    """
    Generate a dummy rPPG signal.
      - For real signals: a sinusoid at 1.2 Hz (72 BPM) plus moderate noise.
      - For synthetic signals: mostly random noise with a weak or absent sinusoid.
    """
    if is_real:
        hr_freq = 1.2  # Hz
        signal = 1.0 * np.sin(2 * np.pi * hr_freq * t)
        noise = 0.3 * np.random.randn(len(t))
        return signal + noise
    else:
        # Synthetic: mostly noise, with maybe a very weak sinusoid (or none)
        weak_signal = 0.2 * np.sin(2 * np.pi * np.random.uniform(0.3, 0.6) * t)
        noise = 0.8 * np.random.randn(len(t))
        return weak_signal + noise

def compute_dominant_frequency(signal, fs, freq_band=(0.8, 4.2)):
    """
    Compute the dominant frequency in the given frequency band using FFT.
    Returns the dominant frequency (Hz) and the corresponding amplitude.
    """
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, 1/fs)
    
    # Consider only the positive frequencies
    idx = np.where(xf > 0)
    xf = xf[idx]
    yf = np.abs(yf[idx])
    
    # Limit to desired frequency band
    band_idx = np.where((xf >= freq_band[0]) & (xf <= freq_band[1]))[0]
    if len(band_idx) == 0:
        return None, None
    xf_band = xf[band_idx]
    yf_band = yf[band_idx]
    
    dominant_idx = np.argmax(yf_band)
    dom_freq = xf_band[dominant_idx]
    dom_amp = yf_band[dominant_idx]
    return dom_freq, dom_amp

def compute_snr(signal, fs, freq_band=(0.8, 4.2), window_width=0.1):
    """
    Compute a simple signal-to-noise ratio (SNR) by comparing power in a small window around
    the dominant frequency to the power in the rest of the frequency band.
    """
    N = len(signal)
    yf = fft(signal)
    xf = fftfreq(N, 1/fs)
    
    idx = np.where(xf > 0)
    xf = xf[idx]
    yf = np.abs(yf[idx])**2  # power spectrum
    
    band_idx = np.where((xf >= freq_band[0]) & (xf <= freq_band[1]))[0]
    xf_band = xf[band_idx]
    yf_band = yf[band_idx]
    
    dom_freq, _ = compute_dominant_frequency(signal, fs, freq_band)
    if dom_freq is None:
        return 0
    # Find indices within a window around the dominant frequency
    win_idx = np.where(np.abs(xf_band - dom_freq) <= window_width)[0]
    signal_power = np.sum(yf_band[win_idx])
    noise_power = np.sum(yf_band) - signal_power
    snr = 10 * np.log10(signal_power / (noise_power + 1e-6))
    return snr

def compute_features(signal, fs):
    """
    Compute feature vector from an rPPG signal.
    Features:
      - Dominant frequency (Hz)
      - SNR (dB)
      - Phase coherence (std of instantaneous phase differences)
    """
    # Bandpass filter the signal
    filtered = bandpass_filter(signal, low_cut, high_cut, fs, order=3)
    
    # Dominant frequency
    dom_freq, dom_amp = compute_dominant_frequency(filtered, fs, (low_cut, high_cut))
    
    # SNR calculation
    snr = compute_snr(filtered, fs, (low_cut, high_cut), window_width=0.1)
    
    # Compute phase coherence using Hilbert transform
    analytic_signal = hilbert(filtered)
    inst_phase = np.unwrap(np.angle(analytic_signal))
    # Compute phase differences over a sliding window (here we take the std of differences)
    phase_diff = np.diff(inst_phase)
    phase_coherence = 1.0 / (np.std(phase_diff) + 1e-6)  # higher coherence gives lower std
    
    return np.array([dom_freq, snr, phase_coherence])

# ----------------------------
# Create Dummy Dataset
# ----------------------------
features = []
labels = []

for _ in range(n_samples):
    # Generate real signal and extract features (label = 1)
    real_signal = generate_dummy_signal(is_real=True, t=t)
    feat_real = compute_features(real_signal, fs)
    features.append(feat_real)
    labels.append(1)
    
    # Generate synthetic signal and extract features (label = 0)
    synth_signal = generate_dummy_signal(is_real=False, t=t)
    feat_synth = compute_features(synth_signal, fs)
    features.append(feat_synth)
    labels.append(0)

features = np.array(features)
labels = np.array(labels)

# ----------------------------
# Train-Test Split and Classification
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)

# Train an SVM classifier with RBF kernel
clf = SVC(kernel='rbf', gamma='scale', C=1.0)
clf.fit(X_train, y_train)

# Evaluate on test set
y_pred = clf.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ----------------------------
# Visualize the Feature Distributions
# ----------------------------
plt.figure(figsize=(12, 4))
titles = ['Dominant Frequency (Hz)', 'SNR (dB)', 'Phase Coherence']
for i in range(3):
    plt.subplot(1, 3, i+1)
    plt.hist(features[labels==1, i], bins=15, alpha=0.5, label='Real')
    plt.hist(features[labels==0, i], bins=15, alpha=0.5, label='Synthetic')
    plt.title(titles[i])
    plt.legend()
plt.tight_layout()
plt.show()
