from __future__ import annotations

import asyncio
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from veriframe.backends.comfy import ComfyWorkerPool
from veriframe.config import load_config
from veriframe.schema import CharacterRef, ShotSpec, ShowBible


def _build_labeled_lineup(panels: list[tuple[str, str, Path]], out_path: Path) -> Path:
    panel_w, panel_h = 512, 768
    header_h, footer_h = 64, 56
    gap = 12
    total_w = len(panels) * panel_w + (len(panels) + 1) * gap
    total_h = header_h + panel_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (14, 17, 23))
    draw = ImageDraw.Draw(canvas)
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception:
        font_lg = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    for idx, (label, role, img_path) in enumerate(panels):
        x = gap + idx * (panel_w + gap)
        draw.rectangle([x, 8, x + panel_w, header_h - 4], fill=(33, 38, 45), outline=(88, 166, 255), width=2)
        draw.text((x + 16, 18), label.upper(), fill=(240, 246, 252), font=font_lg)

        with Image.open(img_path) as im:
            portrait = im.convert("RGB").resize((panel_w, panel_h), Image.Resampling.LANCZOS)
        canvas.paste(portrait, (x, header_h))
        draw.rectangle([x, header_h, x + panel_w, header_h + panel_h], outline=(48, 54, 61), width=2)

        fy = header_h + panel_h + 6
        draw.rectangle([x, fy, x + panel_w, total_h - 8], fill=(22, 27, 34))
        draw.text((x + 16, fy + 10), role, fill=(139, 148, 158), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


async def main(show_id: str = "hex_west") -> None:
    cfg = load_config("configs/runpod.yaml")
    show_dir = Path("workspace/shows") / show_id
    char_dir = show_dir / "characters"
    panel_dir = char_dir / "panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    bible_path = show_dir / "show_bible.json"
    lineup_path = char_dir / "cast_lineup.png"

    style_prompt = "Heavenly Delusion anime art style, Tengoku Daimakyou style, Masakazu Ishiguro inspired, clean delicate ink linework, grounded semi-realistic anime character proportions, expressive detailed eyes, subtle cel-shading with painterly atmospheric background depth, muted natural earthy palette with warm lantern highlights, 1880s frontier town"
    negative_prompt = "1990s retro anime, glossy 90s highlights, chibi, moe, speech bubble, text, caption, watermark, signature, modern clothes, hoodie, sci-fi, cyberpunk, western cartoon, thick outlines, 3d render, photorealistic, deformed hands, extra fingers"

    cast_specs = [
        (
            "dev",
            "Caleb",
            "14-year-old Starved Orphan",
            "14-year-old starved frontier orphan boy, messy soot-streaked raven-black hair, "
            "oversized tattered brown canvas duster coat over patched cream linen shirt, rope belt, "
            "bruised knuckles with faint dormant violet witchfire veins, haunted amber-gray eyes",
            "solo character portrait, three-quarter view standing in a dim 1880s wooden saloon, "
            "warm oil lantern rim light, dark wood background",
            4201,
        ),
        (
            "ai_core",
            "Vance",
            "Ashen Order Witch Hunter",
            "ruthless Ashen Order witch hunter, tall weathered man in his late 30s with jagged jaw scar "
            "and cold steel-gray eyes, wide-brimmed black leather hat, heavy charcoal trench coat "
            "embossed with silver wards, silver-inlaid leather gauntlets, iron-shod boots",
            "solo character portrait, three-quarter view standing in a dim 1880s wooden saloon, "
            "shadow cast across eyes from hat brim, dark wood background",
            4202,
        ),
        (
            "silas",
            "Silas",
            "Rust & Tallows Barkeep",
            "grizzled middle-aged frontier saloon barkeep, receding salt-and-pepper hair, "
            "thick handlebar mustache, rolled-up off-white linen shirt sleeves, stained dark leather apron, "
            "brass-buckled vest, weary protective eyes",
            "solo character portrait, three-quarter view behind an 1880s oak saloon bar counter, "
            "warm amber lantern glow, dark wood shelves behind him",
            4203,
        ),
        (
            "mara",
            "Mara",
            "Saloon Barmaid & Witness",
            "sharp-eyed young frontier woman in her early 20s, auburn hair pinned with a tarnished silver hairpin, "
            "dark burgundy 1880s Victorian saloon dress with lace collar and wool shawl, "
            "compassionate determined expression",
            "solo character portrait, three-quarter view inside a dim 1880s frontier saloon, "
            "soft warm lantern light on face, dark timber background",
            4204,
        ),
    ]

    cfg.render.width = 512
    cfg.render.height = 768
    pool = ComfyWorkerPool(cfg)

    rendered_panels: list[tuple[str, str, Path]] = []
    characters: list[CharacterRef] = []

    for cid, name, role_tag, desc, pose, seed in cast_specs:
        panel_out = panel_dir / f"{cid}.png"
        sheet_shot = ShotSpec(
            shot_id=f"ref_{cid}",
            scene_id="character_sheets",
            framing="medium",
            render_tier="workhorse",
            duration_sec=3.0,
            camera_motion="static camera",
            characters_present=[cid],
            visual_prompt=f"{style_prompt}, {desc}, {pose}",
            negative_prompt=negative_prompt,
        )
        print(f"Rendering portrait for {name} ({role_tag}) -> {panel_out} ...")
        await pool.render_keyframe(sheet_shot, panel_out, seed=seed)
        rendered_panels.append((name, role_tag, panel_out))

    _build_labeled_lineup(rendered_panels, lineup_path)
    print(f"Built all-in-one labeled cast lineup sheet -> {lineup_path}")

    for cid, name, role_tag, desc, _, _ in cast_specs:
        characters.append(
            CharacterRef(
                character_id=cid,
                name=name,
                visual_description=f"{role_tag}: {desc}",
                lora_name=None,
                voice_ref_path=None,
                reference_images=[str(lineup_path)],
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
    print(f"Saved ShowBible with {len(characters)} developed characters attached to {lineup_path}")


if __name__ == "__main__":
    asyncio.run(main())
