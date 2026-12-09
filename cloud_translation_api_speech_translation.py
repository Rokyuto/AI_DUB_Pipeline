from google.cloud import translate_v2 as translate
import os
import html

# Set the path to your downloaded service account key
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "google_cloud_service_credential_key.json"

translate_client = translate.Client()

def translate_speech(speech_text, speaker, target_language):
    result = translate_client.translate(speech_text, target_language=target_language)
    translated_text = html.unescape(result['translatedText'])

    with open("files/output_Google-Translate-API_translated_speech/translation.txt", "a+", encoding="utf-8") as translation_file:
        translation_file.write(f"{speaker} : {translated_text}\n")

    return translated_text

