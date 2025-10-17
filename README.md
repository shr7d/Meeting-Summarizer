#Meeting Summarizer

An AI-based Meeting Summarizer that automatically downloads meeting audio from YouTube, transcribes it using Whisper, and generates concise summaries and action items using GPT.

---

##Objective
The objective of this project is to automate meeting note-taking.  
Given a meeting video/audio link, it:
1. Downloads and extracts audio.  
2. Transcribes the audio into text using Whisper.  
3. Summarizes the discussion and identifies key action items using GPT.

---

##Tech Stack
| Component | Technology |
|------------|-------------|
| Backend / Code | Python |
| Speech-to-Text | Whisper (OpenAI) |
| Summarization | GPT (gpt-4o-mini) |
| Platform | Google Colab |
| Data Source | YouTube meeting video |

---

## 🧩 How to Run (Colab)

### Step 1 — Install Dependencies
```bash
!pip install openai-whisper yt-dlp openai torch --quiet
import os, json, subprocess
import whisper
from openai import OpenAI

VIDEO_URL = "https://youtu.be/3WrZMzqpFTc?si=M681_lOWJ7J8RRAl"
AUDIO_FILE = "meeting_audio.mp3"
MODEL_NAME = "small"
OPENAI_MODEL = "gpt-4o-mini"
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))  # Optional

print("Downloading audio...")
subprocess.run(["yt-dlp", "-x", "--audio-format", "mp3", "-o", AUDIO_FILE, VIDEO_URL])

print("Transcribing...")
model = whisper.load_model(MODEL_NAME)
result = model.transcribe(AUDIO_FILE)
transcript = result["text"]

prompt = f"""
You are a meeting summarizer AI.
Summarize the following transcript in 5-6 sentences and extract action items if present.

Transcript:
{transcript}

Respond in JSON format:
{{
  "summary": "...",
  "action_items": ["...", "..."]
}}
"""

summary_data = {"summary": "", "action_items": []}

if client.api_key:
    print("Generating summary with OpenAI...")
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=400
    )
    text = response.choices[0].message.content
    try:
        summary_data = json.loads(text)
    except:
        summary_data["summary"] = text
else:
    print("No API key found; showing transcript only.")

print("\n===== SUMMARY =====")
print(summary_data.get("summary", ""))
print("\n===== ACTION ITEMS =====")
for item in summary_data.get("action_items", []):
    print("-", item)

with open("meeting_summary.json", "w") as f:
    json.dump({
        "summary": summary_data.get("summary", ""),
        "action_items": summary_data.get("action_items", []),
        "transcript": transcript[:1000] + "..."
    }, f, indent=2)

print("\n✅ Summary saved to meeting_summary.json")

from google.colab import files
files.download("meeting_summary.json")
