import os
import subprocess

def convert_to_wav(root_dir):
    print(f"Scanning {root_dir}...")
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith(".wav"):
                full_path = os.path.join(dirpath, filename)
                temp_path = full_path.replace(".wav", "_temp.wav")
                
                # Check if it needs conversion (simple try run ffmpeg)
                # We enforce 16kHz mono PCM s16le
                cmd = [
                    "ffmpeg", "-y", "-i", full_path, 
                    "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", 
                    temp_path
                ]
                
                try:
                    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                    os.replace(temp_path, full_path)
                    print(f"Converted: {filename}")
                except subprocess.CalledProcessError:
                    print(f"Failed to convert: {filename}")
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

if __name__ == "__main__":
    convert_to_wav("data/Audio")
