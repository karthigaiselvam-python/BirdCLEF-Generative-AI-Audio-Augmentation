import pandas as pd
import torch
import soundfile as sf
import numpy as np
from diffusers import AudioLDM2Pipeline

from config import PROCESSED_DATA_DIR, SYNTHETIC_DATA_DIR, SEED


MAX_GENERATE = 30

AUDIO_LENGTH_SECONDS = 5.0
NUM_INFERENCE_STEPS = 25


def normalize_audio(audio):
    audio = np.asarray(audio, dtype=np.float32)

    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    return audio


def main():
    plan_csv = PROCESSED_DATA_DIR / "synthetic_plan.csv"
    plan_df = pd.read_csv(plan_csv)

    plan_df = plan_df.head(MAX_GENERATE)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Using device: {device}")
    print(f"Generating {len(plan_df)} synthetic audio files")

    print("\nLoading AudioLDM2 model...")
    pipe = AudioLDM2Pipeline.from_pretrained(
        "cvssp/audioldm2",
        torch_dtype=dtype,
    )

    pipe = pipe.to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    for idx, row in plan_df.iterrows():
        prompt = row["prompt"]
        negative_prompt = row["negative_prompt"]
        output_path = row["output_path"]

        output_path = SYNTHETIC_DATA_DIR.parent.parent / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.exists():
            print(f"\nSkipping existing file: {output_path}")
            continue

        print("\nGenerating:")
        print(f"Label: {row['primary_label']}")
        print(f"Prompt: {prompt}")
        print(f"Output: {output_path}")

        generator = torch.Generator(device=device).manual_seed(SEED + idx)

        try:
            result = pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=NUM_INFERENCE_STEPS,
                audio_length_in_s=AUDIO_LENGTH_SECONDS,
                generator=generator,
            )
        except TypeError:
            result = pipe(
                prompt=prompt,
                num_inference_steps=NUM_INFERENCE_STEPS,
                audio_length_in_s=AUDIO_LENGTH_SECONDS,
                generator=generator,
            )

        audio = result.audios[0]
        audio = normalize_audio(audio)

        # AudioLDM2 usually outputs 16 kHz audio
        sample_rate = 16000

        sf.write(output_path, audio, sample_rate)

        print(f"Saved: {output_path}")

    print("\nSynthetic audio generation complete!")


if __name__ == "__main__":
    main()