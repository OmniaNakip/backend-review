# مِرصد — خادم الكاشف والمُحسّن
# HF Spaces (Docker SDK) بيشغّل الكونتينر ده ويتوقع يسمع على البورت 7860.

FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# قيم افتراضية — تقدري تغيّريها من Settings -> Variables and secrets في الـSpace
# بدل ما تعدّلي الكود، خصوصاً HUMANIZER_FOLDER_ID لما يوصلك رابط آلاء.
ENV DETECTOR_FOLDER_ID=1idp3TCcHrkog56Y5PuMBff9nF76G0ngf
ENV HUMANIZER_FOLDER_ID=""
ENV ALLOWED_ORIGINS=https://ahmed-hazem-1.github.io

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
