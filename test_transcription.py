from librosa import load, resample
from thestage_speechkit.apple import ASRPipeline

print("Loading audio file...")
audio, sr = load('test.wav')
print(f"Original sample rate: {sr} Hz")
print(f"Audio duration: {len(audio) / sr:.2f} seconds")

print("Resampling to 16kHz...")
audio = resample(audio, orig_sr=sr, target_sr=16000)

print("Initializing ASR pipeline (this may take a moment to download models)...")
chunk_length_s = 10
pipe = ASRPipeline('TheStageAI/thewhisper-large-v3-turbo', chunk_length_s=chunk_length_s, model_size='S')

generate_kwargs = {
    'max_new_tokens': 128,
    'num_beams': 1,
    'do_sample': False,
    'use_cache': True,
}

print("Running transcription...")
output = pipe(
    audio,
    chunk_length_s=chunk_length_s,
    generate_kwargs=generate_kwargs, 
    return_timestamps='word'
)

print("\n" + "="*60)
print("TRANSCRIPTION RESULT:")
print("="*60)
print(f"\nText: {output['text']}\n")

if 'chunks' in output:
    print("Word-level timestamps:")
    for chunk in output['chunks']:
        if chunk.get('timestamp'):
            start, end = chunk['timestamp']
            if start is not None and end is not None:
                text = chunk.get('text', '')
                print(f"  [{start:.2f}s - {end:.2f}s] {text}")
            elif start is not None:
                text = chunk.get('text', '')
                print(f"  [{start:.2f}s - ?] {text}")

print("="*60)

