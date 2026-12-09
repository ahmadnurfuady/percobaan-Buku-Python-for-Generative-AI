from openai import OpenAI

VIRTUAL_KEY = "sk-bf-27bffd2c-a41f-4e8c-ab88-feaca730f391"

client = OpenAI(
    base_url="http://localhost:8081/v1",
    api_key="local-whisper",
    default_headers={"x-bf-vk": VIRTUAL_KEY},
)

audio_path = "rekaman_uji.wav"

with open(audio_path, "rb") as audio_file:
  transcript = client.audio.transcriptions.create(
      model="whisper/whisper-large-v3-turbo",
      file=audio_file,
      language="id",
  )

print("Hasil Transkripsi:")
print(transcript.text)