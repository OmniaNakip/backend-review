---
title: Mirsad Backend
emoji: 🕵️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# مِرصد — الخادم (FastAPI)

خادم الكاشف (AraBERTv02) والمُحسّن (AraT5-base) لمشروع
[NLU-BFCAI](https://github.com/ahmed-hazem-1/NLU-BFCAI)، يطابق عقد الـ API الموثّق
في README الريبو الرئيسي (`/detect`, `/humanize`).

## رفع الـSpace

1. أنشئي Space جديد على Hugging Face → SDK: **Docker**.
2. ارفعي الملفات الأربعة: `app.py`، `requirements.txt`، `Dockerfile`، `README.md` (ده).
3. من **Settings → Variables and secrets** في الـSpace، اضبطي (اختياري، فيها قيم افتراضية بالفعل):
   - `DETECTOR_FOLDER_ID` — معمول مسبقاً لمجلد Drive بتاع مازن.
   - `HUMANIZER_FOLDER_ID` — **فاضي دلوقتي**؛ حطي فيه ID مجلد آلاء لما يوصلك
     (الجزء اللي بعد `folders/` في رابط Drive بتاعها).
   - `ALLOWED_ORIGINS` — دومين صفحة GitHub Pages بتاعتكم (مظبوط افتراضياً).
4. استني لغاية ما الـBuild يخلص وياخد أول طلب (أول تحميل للأوزان من Drive بياخد وقت).
5. اختبري: `POST https://YOUR-SPACE.hf.space/detect` بـ `{"text": "..."}`.
6. حطي رابط الـSpace في إعدادات الواجهة (`app.html` → أيقونة الإعدادات)، أو مرريه لـ
   `evaluate_detector.py --api-base https://YOUR-SPACE.hf.space`.

## ملاحظات

- التحميل من Drive يتم مرة واحدة عند أول طلب (lazy loading)، مش عند بدء تشغيل الكونتينر —
  يبقى أول استعلام بياخد وقت أطول وهو ده طبيعي.
- الـSpace المجاني CPU فقط؛ الكود بيشتغل تلقائياً على GPU لو اتاح (مفيش حاجة تتغير).
- `/humanize` بترجع `503` برسالة واضحة لحد ما `HUMANIZER_FOLDER_ID` يتظبط.
