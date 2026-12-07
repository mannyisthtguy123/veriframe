# scripts/generate_character_sheets.py
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.config import load_config
from veriframe.schema import CharacterRef, ShotSpec, ShowBible


async def main(show_id: str = "hex_west") -> None:
    cfg = load_config("configs/runpod.yaml")
    show_dir = Path("workspace/shows") / show_id
    char_dir = show_dir / "characters"
    char_dir.mkdir(parents=True, exist_ok=True)
    bible_path = show_dir / "show_bible.json"

    style_prompt = (
        "1990s dark supernatural western anime cel-shaded screencap, crisp ink lineart, "
        "dramatic chiaroscuro lantern and moonlight shadows, 1880s dusty frontier aesthetic, "
        "cinematic 16:9 widescreen"
    )
    negative_prompt = (
        "comic book, manga panel, split screen, 4koma, speech bubble, text, caption, watermark, "
        "modern clothes, hoodie, computer monitor, neon visor, holographic, sci-fi, cyberpunk, "
        "western cartoon, thick outlines, 3d render, photorealistic, deformed hands, extra fingers"
    )

    cast_specs = [
        (
            "dev",
            "Caleb",
            "14-year-old starved frontier orphan boy, messy soot-streaked dark hair, "
            "oversized worn brown canvas duster coat over tattered linen shirt, bruised knuckles "
            "with faint violet witchfire veins, sharp haunted amber-gray eyes",
            "character turnaround portrait, upper body and three-quarter view of Caleb standing inside "
            "a dimly lit 1880s wooden saloon, neutral background, consistent design",
        ),
        (
            "ai_core",
            "Vance",
            "ruthless Ashen Order witch hunter, tall weathered man with scarred jaw and cold steel eyes, "
            "wide-brimmed black leather hat, heavy dark trench coat with engraved silver wards, "
            "silver-inlaid gauntlets and iron-shod boots",
            "character turnaround portrait, upper body and three-quarter view of Vance standing inside "
            "a dimly lit 1880s wooden saloon, neutral background, consistent design",
        ),
        (
            "barkeep",
            "Barkeep",
            "grizzled middle-aged frontier saloon bartender, rolled-up white shirt sleeves, "
            "stained canvas apron, handlebar mustache, weary expression",
            "character portrait of the saloon barkeep behind an 1880s wooden bar counter, "
            "warm oil lamp lighting, neutral background",
        ),
    ]

    pool = ComfyWorkerPool(cfg)
    characters: list[CharacterRef] = []

    for cid, name, desc, sheet_pose in cast_specs:
        ref_out = char_dir / f"{cid}_ref.png"
        sheet_shot = ShotSpec(
            shot_id=f"ref_{cid}",
            scene_id="character_sheets",
            framing="medium",
            render_tier="workhorse",
            duration_sec=3.0,
            camera_motion="static camera",
            characters_present=[cid],
            visual_prompt=f"{style_prompt}, {desc}, {sheet_pose}",
            negative_prompt=negative_prompt,
        )
        print(f"Rendering canonical mockup for {name} -> {ref_out} ...")
        await pool.render_keyframe(sheet_shot, ref_out, seed=4200 + len(characters))

        characters.append(
            CharacterRef(
                character_id=cid,
                name=name,
                visual_description=desc,
                lora_name=None,
                voice_ref_path=None,
                reference_images=[str(ref_out)],
            )
        )

    bible = ShowBible(
        show_id=show_id,
        title="Hex & Iron",
        style_prompt=style_prompt,
        negative_prompt=negative_prompt,
        characters=characters,
    )
    bible_path.write_text(bible.model_dump_json(indent=2), encoding="utf-8")
    print(f"Saved locked ShowBible & {len(characters)} character mockups to {bible_path}")


if __name__ == "__main__":
    asyncio.run(main())
    