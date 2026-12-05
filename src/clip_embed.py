"""Step 2b: ใช้ CLIP แปลงภาพแต่ละกล้องเป็น "เวกเตอร์ความหมาย" + จัดประเภทถนนแบบ zero-shot

ขั้นตอน:
  1. เลือกภาพกลางวัน (11:00-13:59) กล้องละ N_PER_CAMERA รูป กระจายให้ครบหลายวัน
  2. CLIP แปลงแต่ละภาพเป็นเวกเตอร์ 512 ตัวเลข (image embedding)
  3. เฉลี่ยเวกเตอร์ของรูปในกล้องเดียวกัน -> 1 เวกเตอร์ต่อกล้อง (ใช้จัดกลุ่มใน Step 6)
  4. zero-shot: เทียบเวกเตอร์ภาพกับเวกเตอร์ของ "คำบรรยาย" แต่ละประเภทถนน
     คำบรรยายไหนใกล้สุด = ประเภทที่ CLIP ทาย

ผลลัพธ์ (ใน --out-dir):
  clip_camera_embeddings.parquet : camera_id, e000..e511   (1 แถวต่อกล้อง)
  clip_zeroshot.parquet          : camera_id, p_<ประเภท>..., zs_label  (1 แถวต่อกล้อง)
  clip_selected_images.parquet   : รายชื่อรูปที่ถูกเลือก (ไว้ทำแกลเลอรีใน dashboard)

รันบน Colab (ภาพแค่ ~800 รูป ใช้ CPU ก็ได้ ไม่ต้องแย่ง GPU กับ YOLO):
    pip install open_clip_torch
    python clip_embed.py --image-dir /content/cctv_images \
        --manifest /content/drive/MyDrive/dsde/manifest.parquet \
        --out-dir  /content/drive/MyDrive/dsde/clip
ทดสอบเฉพาะการเลือกรูปบนเครื่องเรา (ไม่ต้องมี CLIP):
    .venv/bin/python src/clip_embed.py --manifest data/interim/manifest.parquet --select-only
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

N_PER_CAMERA = 8
MIN_FILE_SIZE = 2000  # ไบต์: ตัดรูปเสีย (~1,403 ไบต์) ออก ค่าสุดท้ายจะเลือกกันใน Step 3

# โมเดล CLIP ขนาดกลาง ฝึกด้วยภาพ+ข้อความ 2 พันล้านคู่ (LAION-2B)
MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"

# คำบรรยายสำหรับ zero-shot: key = ชื่อประเภท (ใช้เป็นชื่อคอลัมน์), value = ประโยคภาษาอังกฤษ
# *** ประโยคชุดนี้เป็นการตัดสินใจสำคัญ: เลือก/แก้ได้ตามที่คุยกันในแชท ***
PROMPTS = {
    "intersection": "a CCTV photo of a busy road intersection with traffic lights",
    "multilane":    "a CCTV photo of a wide multi-lane road",
    "narrow":       "a CCTV photo of a narrow street with shops on both sides",
    "roundabout":   "a CCTV photo of a roundabout",
    "underpass":    "a CCTV photo of a road under an elevated expressway",
}


def select_images(manifest: pd.DataFrame) -> pd.DataFrame:
    """เลือกภาพกลางวันกล้องละ N_PER_CAMERA รูป ให้กระจายหลายวัน"""
    # ---------------------------------------------------------------
    # TODO 1: กรองให้เหลือเฉพาะแถวที่
    #           (ก) ชั่วโมงอยู่ระหว่าง 11 ถึง 13 (คือ 11:00-13:59)  และ
    #           (ข) file_size มากกว่า MIN_FILE_SIZE
    #   คำใบ้: manifest["timestamp"].dt.hour ได้ชั่วโมงของทุกแถว
    #          Series มีเมธอด .between(a, b) (รวมทั้ง a และ b)
    #          รวมเงื่อนไข 2 ข้อด้วย & และครอบแต่ละเงื่อนไขด้วยวงเล็บ ( )
    #          ผลลัพธ์: midday = manifest[เงื่อนไข]
    # ---------------------------------------------------------------
    midday = manifest[(manifest["timestamp"].dt.hour.between(11, 13)) & (manifest["file_size"] > MIN_FILE_SIZE)]

    picked = []
    for camera_id, group in midday.sort_values("timestamp").groupby("camera_id"):
        # เลือกแบบ "เว้นระยะเท่า ๆ กัน" ตามเวลา (ไม่สุ่ม) -> ได้รูปจากหลายวัน และรันซ้ำได้ผลเดิม
        # เช่น มี 125 รูป เลือก 8 -> index 0, 18, 35, 53, 71, 89, 106, 124
        idx = np.linspace(0, len(group) - 1, num=min(N_PER_CAMERA, len(group))).round().astype(int)
        picked.append(group.iloc[idx])
    return pd.concat(picked, ignore_index=True)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """ทำให้เวกเตอร์ทุกตัวยาว 1 (เหลือแต่ "ทิศทาง")
    เมื่อยาว 1 ทั้งคู่ การคูณ dot product = cosine similarity พอดี"""
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def embed_images(paths: list[Path], batch_size: int = 64) -> np.ndarray:
    """แปลงรูปเป็นเวกเตอร์ด้วย CLIP คืน array ขนาด (จำนวนรูป, 512)"""
    import open_clip
    import torch
    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL_NAME, pretrained=PRETRAINED)
    model = model.to(device).eval()

    chunks = []
    with torch.no_grad():  # ไม่ได้ฝึกโมเดล ไม่ต้องคำนวณ gradient (เร็วขึ้น ใช้ RAM น้อยลง)
        for start in range(0, len(paths), batch_size):
            batch = [preprocess(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]]
            emb = model.encode_image(torch.stack(batch).to(device))
            chunks.append(emb.float().cpu().numpy())
            print(f"  embed {min(start + batch_size, len(paths))}/{len(paths)}")
    return l2_normalize(np.concatenate(chunks)), model, device


def embed_texts(model, device) -> np.ndarray:
    """แปลงคำบรรยายแต่ละประเภทเป็นเวกเตอร์ในพื้นที่เดียวกับภาพ คืน (จำนวนประเภท, 512)"""
    import open_clip
    import torch

    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    with torch.no_grad():
        emb = model.encode_text(tokenizer(list(PROMPTS.values())).to(device))
    return l2_normalize(emb.float().cpu().numpy())


def zero_shot(camera_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """คืนความน่าจะเป็นของแต่ละประเภท ขนาด (จำนวนกล้อง, จำนวนประเภท) แต่ละแถวรวมได้ 1"""
    # ---------------------------------------------------------------
    # TODO 2: หาความคล้าย (cosine similarity) ของ "ทุกกล้อง" กับ "ทุกคำบรรยาย" ในคำสั่งเดียว
    #   camera_emb มีขนาด (100, 512), text_emb มีขนาด (5, 512) และยาว 1 ทุกแถวแล้ว
    #   ผลที่ต้องได้: similarity ขนาด (100, 5)
    #   คำใบ้: การคูณเมทริกซ์ใน numpy ใช้ตัวดำเนินการ @
    #          (100, 512) @ (512, 5) -> (100, 5)   ต้องพลิก text_emb ก่อนด้วย .T
    # ---------------------------------------------------------------
    similarity = camera_emb @ text_emb.T  # (100, 512) @ (512, 5) -> (100, 5)

    # softmax: แปลงคะแนนเป็นความน่าจะเป็น
    # คูณ 100 ก่อน (CLIP ฝึกมาแบบนี้) ไม่งั้นคะแนน 0.21 กับ 0.23 จะต่างกันน้อยจนความน่าจะเป็นเกือบเท่ากันหมด
    logits = 100 * similarity
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def main(args) -> None:
    manifest = pd.read_parquet(args.manifest)
    selected = select_images(manifest)
    print(f"เลือกรูป {len(selected)} รูป จาก {selected['camera_id'].nunique()} กล้อง")
    print("จำนวนรูปต่อกล้อง (ควรเป็น 8 แทบทุกกล้อง):")
    print(selected.groupby("camera_id").size().value_counts().to_string())
    print("จำนวนรูปแยกตามวัน (ควรกระจายหลายวัน):")
    print(selected["timestamp"].dt.date.value_counts().sort_index().to_string())
    if args.select_only:
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [Path(args.image_dir) / p for p in selected["relative_path"]]
    image_emb, model, device = embed_images(paths)

    # เฉลี่ยเวกเตอร์ของรูปในกล้องเดียวกัน แล้ว normalize ใหม่ (ค่าเฉลี่ยของเวกเตอร์ยาว 1 จะสั้นกว่า 1)
    emb_df = pd.DataFrame(image_emb, columns=[f"e{i:03d}" for i in range(image_emb.shape[1])])
    emb_df.insert(0, "camera_id", selected["camera_id"].to_numpy())
    camera_mean = emb_df.groupby("camera_id").mean()
    camera_emb = l2_normalize(camera_mean.to_numpy())
    camera_df = pd.DataFrame(camera_emb, index=camera_mean.index, columns=camera_mean.columns).reset_index()

    probs = zero_shot(camera_emb, embed_texts(model, device))
    zs = pd.DataFrame(probs, columns=[f"p_{k}" for k in PROMPTS])
    zs.insert(0, "camera_id", camera_mean.index.to_numpy())
    zs["zs_label"] = np.array(list(PROMPTS))[probs.argmax(axis=1)]

    camera_df.to_parquet(out_dir / "clip_camera_embeddings.parquet", index=False)
    zs.to_parquet(out_dir / "clip_zeroshot.parquet", index=False)
    selected.to_parquet(out_dir / "clip_selected_images.parquet", index=False)

    print("\n=== ตรวจผล ===")
    print(f"embedding ต่อกล้อง: {camera_df.shape}  (ควรเป็น (100, 513))")
    print("zero-shot ทายประเภทไหนกี่กล้อง:\n", zs["zs_label"].value_counts().to_string())
    print("ความมั่นใจเฉลี่ยของประเภทที่ทาย:", probs.max(axis=1).mean().round(2))
    print(f"บันทึกแล้วที่ {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLIP embedding + zero-shot ประเภทถนน")
    parser.add_argument("--image-dir")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", default="clip_out")
    parser.add_argument("--select-only", action="store_true", help="ทดสอบแค่การเลือกรูป")
    main(parser.parse_args())
