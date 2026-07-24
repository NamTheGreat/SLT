import os
import json
import urllib.request
import subprocess
import time
import random
from pathlib import Path

def download_wlasl_subset(json_path, output_dir, target_glosses, max_instances_per_gloss=15):
    """
    Downloads WLASL videos for specific target glosses.
    Uses yt-dlp for youtube videos, and urllib for direct mp4 links.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"WLASL JSON not found at {json_path}")
        
    os.makedirs(output_dir, exist_ok=True)
    
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    # Check yt-dlp availability
    try:
        subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True)
        has_ytdlp = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        has_ytdlp = False
        print("Warning: yt-dlp not found. YouTube videos will be skipped.")
        print("Please install via: pip install yt-dlp")

    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

    for entry in data:
        gloss = entry['gloss']
        if gloss not in target_glosses:
            continue
            
        gloss_dir = os.path.join(output_dir, gloss.upper())
        os.makedirs(gloss_dir, exist_ok=True)
        
        downloaded = 0
        print(f"\nProcessing gloss: {gloss.upper()}")
        
        for inst in entry['instances']:
            if downloaded >= max_instances_per_gloss:
                break
                
            video_url = inst['url']
            video_id = inst['video_id']
            video_path = os.path.join(gloss_dir, f"{video_id}.mp4")
            
            if os.path.exists(video_path):
                print(f"  Skipping {video_id} (already exists)")
                downloaded += 1
                continue
                
            print(f"  Downloading {video_id} ({video_url})...")
            
            try:
                if 'youtube' in video_url or 'youtu.be' in video_url:
                    if not has_ytdlp:
                        continue
                    # YouTube download
                    cmd = [
                        "yt-dlp",
                        "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
                        "-o", video_path,
                        video_url
                    ]
                    subprocess.run(cmd, capture_output=True, check=True)
                    downloaded += 1
                    time.sleep(random.uniform(1.0, 2.0))
                else:
                    # Direct download
                    req = urllib.request.Request(video_url, headers=headers)
                    if 'aslpro' in video_url:
                        req.add_header('Referer', 'http://www.aslpro.com/cgi-bin/aslpro/aslpro.cgi')
                        video_path = video_path.replace('.mp4', '.swf') # ASLPro are often swf
                        
                    with urllib.request.urlopen(req, timeout=15) as response:
                        with open(video_path, 'wb') as out_f:
                            out_f.write(response.read())
                    downloaded += 1
                    time.sleep(random.uniform(0.5, 1.0))
                    
            except Exception as e:
                print(f"  Failed to download {video_id}: {str(e)}")

    print(f"\nDownload complete! Data saved to {output_dir}")

if __name__ == "__main__":
    # Example target classes to fetch
    TARGET_GLOSSES = ["hello", "thank you", "water", "help", "book"]
    
    # You can get the JSON from the cloned WLASL repo
    JSON_PATH = "data/WLASL_v0.3.json"
    OUTPUT_DIR = "data/raw"
    
    download_wlasl_subset(JSON_PATH, OUTPUT_DIR, TARGET_GLOSSES)
