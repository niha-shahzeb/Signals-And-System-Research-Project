import numpy as np
import matplotlib.pyplot as plt
from scipy.io.wavfile import read
from scipy.fft import fft

def load_audio(filename):
    rate, data = read(filename)
    return rate, data

# Compute power spectrum
def compute_power_spectrum(audio, N, Fs):
    audio_fft = fft(audio, N)
    power_spectrum = np.abs(audio_fft)**2
    f = np.fft.fftfreq(N, 1/Fs)
    return f, power_spectrum

rate, original_audio = load_audio('voice_original2.wav')
_, stego_audio = load_audio('voice_stego2.wav')

if len(original_audio.shape) > 1:  
    original_audio = original_audio[:, 0]  

if len(stego_audio.shape) > 1:
    stego_audio = stego_audio[:, 0]  

N = len(original_audio)  
Fs = rate  

# power spectra
f, P_orig = compute_power_spectrum(original_audio, N, Fs)
_, P_stego = compute_power_spectrum(stego_audio, N, Fs)
plt.figure(figsize=(10, 8))

# Subplot 1: Original Audio Power Spectrum
plt.subplot(3, 1, 1)
plt.plot(f[:N//2], P_orig[:N//2], 'b')  
plt.xlim([0, 5000]) 
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power')
plt.title('Power Spectrum: Original Audio')
plt.grid(True)

# Subplot 2: Stego Audio Power Spectrum
plt.subplot(3, 1, 2)
plt.plot(f[:N//2], P_stego[:N//2], 'r')
plt.xlim([0, 5000]) 
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power')
plt.title('Power Spectrum: Stego Audio')
plt.grid(True)

# Subplot 3: Combined Power Spectrum (Original vs Stego)
plt.subplot(3, 1, 3)
plt.plot(f[:N//2], P_orig[:N//2], 'b', label='Original Audio')
plt.plot(f[:N//2], P_stego[:N//2], 'r--', label='Stego Audio')
plt.xlim([0, 5000])  
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power')
plt.title('Comparison: Original vs Stego Audio')
plt.legend()
plt.grid(True)

plt.tight_layout()  
plt.show()
