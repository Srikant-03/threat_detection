import os
import glob
import numpy as np
import base64
from io import BytesIO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class HybridDataLoader:
    """
    A robust data loader that safely attempts to load real datasets if they exist.
    If the real data directory is missing or empty, it gracefully falls back to generating
    synthetic physics-based mock data so the system never breaks.
    """
    def __init__(self, data_dir="real_datasets"):
        self.categories = ['Human', 'Vehicle', 'Drone']
        self.base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), data_dir)
        
        # Check if the real data directory exists and has subdirectories for categories
        self.has_real_data = False
        if os.path.exists(self.base_path):
            # Check if there are actual files in the category folders
            for cat in self.categories:
                cat_path = os.path.join(self.base_path, cat)
                if os.path.exists(cat_path) and len(glob.glob(os.path.join(cat_path, "*"))) > 0:
                    self.has_real_data = True
                    break
        
        if self.has_real_data:
            print(f"[*] Real datasets detected at {self.base_path}. Operating in REAL data mode.")
        else:
            print(f"[!] No real datasets found in {self.base_path}. Operating in SYNTHETIC fallback mode.")

    def _process_real_radar(self, file_path):
        """Reads a real spectrogram image or processes raw radar data."""
        try:
            with open(file_path, "rb") as f:
                return "data:image/png;base64," + base64.b64encode(f.read()).decode('utf-8')
        except Exception as e:
            print(f"Error reading real file {file_path}: {e}")
            return None

    def _generate_synthetic_radar(self, category):
        """Generates synthetic Micro-Doppler spectrogram (Fallback)."""
        fig, ax = plt.subplots(figsize=(4, 3))
        t = np.linspace(0, 1, 100)
        
        if category == 'Human':
            y1 = np.sin(2 * np.pi * 2 * t) + np.random.normal(0, 0.1, 100)
            y2 = np.sin(2 * np.pi * 4 * t) + np.random.normal(0, 0.1, 100)
            ax.plot(t, y1, color='blue', alpha=0.5)
            ax.plot(t, y2, color='green', alpha=0.5)
            ax.set_title("Synthetic: Human Walking")
        elif category == 'Vehicle':
            y = 10 * t + np.random.normal(0, 0.2, 100)
            ax.plot(t, y, color='red', linewidth=2)
            ax.set_title("Synthetic: Vehicle Moving")
        elif category == 'Drone':
            y1 = np.sin(2 * np.pi * 50 * t) * 0.5 + t
            y2 = np.sin(2 * np.pi * 50 * t + np.pi/2) * 0.5 + t
            ax.plot(t, y1, color='orange', alpha=0.7)
            ax.plot(t, y2, color='purple', alpha=0.7)
            ax.set_title("Synthetic: Drone Rotors")
            
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return "data:image/png;base64," + base64.b64encode(buf.read()).decode('utf-8')

    def _get_visual_feature(self, category):
        features = {
            'Human': "Bipedal movement detected, thermal signature consistent with 37C.",
            'Vehicle': "Large metallic structure, bounding box aspect ratio 2:1, high velocity.",
            'Drone': "Small airborne object, quadcopter configuration, altitude 50m."
        }
        return features.get(category, "Unknown visual feature")

    def get_research_texts(self):
        """Returns research paper context. (Can be expanded to read real PDFs/txts)"""
        return [
            {"id": "doc1", "text": "Human micro-doppler signatures are characterized by periodic limb movements, usually showing multiple sinusoidal tracks corresponding to arms and legs in the 1-5 Hz range."},
            {"id": "doc2", "text": "Vehicles produce strong, rigid-body radar reflections. Their spectrograms show solid lines representing the main body velocity, with minimal micro-doppler spread compared to biological targets."},
            {"id": "doc3", "text": "Drones, particularly quadcopters, exhibit unique high-frequency micro-doppler modulations due to their rapidly spinning rotors. These show up as wide frequency spreads around the main body doppler shift."},
            {"id": "doc4", "text": "Multi-modal fusion of visual bounding boxes and radar doppler signatures significantly improves classification accuracy. For example, a small bounding box combined with high-frequency rotor modulations strongly indicates a drone."}
        ]

    def get_sample(self):
        """Fetches a sample. Prioritizes real data if available, falls back to synthetic."""
        category = np.random.choice(self.categories)
        radar_b64 = None
        
        if self.has_real_data:
            cat_path = os.path.join(self.base_path, category)
            if os.path.exists(cat_path):
                files = glob.glob(os.path.join(cat_path, "*"))
                if files:
                    file_to_load = np.random.choice(files)
                    radar_b64 = self._process_real_radar(file_to_load)
        
        # Fallback to synthetic if no real data found or if reading failed
        if not radar_b64:
            radar_b64 = self._generate_synthetic_radar(category)
            
        return {
            "true_category": category,
            "radar_base64": radar_b64,
            "visual_context": self._get_visual_feature(category) # You can also add real visual loaders here later
        }

if __name__ == "__main__":
    loader = HybridDataLoader()
    sample = loader.get_sample()
    print(f"Sample loaded for: {sample['true_category']}")
