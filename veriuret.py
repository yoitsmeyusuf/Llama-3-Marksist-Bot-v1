import openai
import json
import os
import time
from tqdm import tqdm # İlerleme çubuğu için: pip install tqdm
from dotenv import load_dotenv
load_dotenv()
# API Anahtarınızı buraya ekleyin veya bir çevre değişkeninden çekin
# --- AYARLAR ---
API_KEY = os.getenv("OPENAI_KEY")  # <-- API KEY'İ BURAYA YAPIŞTIR
GIRIS_DOSYASI = "1.json"  # Contextlerin olduğu dosya
CIKIS_DOSYASI = "9000.jsonl" # Sonuçların kaydedileceği dosya
MODEL = "gpt-4o-mini" # Veya "gpt-4o" (Daha pahalı ama bir tık daha iyi)

# İstemciyi başlat
client = openai.OpenAI(api_key=API_KEY)
SORU_SAYISI = 3 


def gpt_ile_coklu_soru_uret(context):
    """
    Verilen context'ten 3 farklı Soru-Cevap çifti üretir.
    """
    system_prompt = (
        f"Sen uzman bir Marksist teorisyensin. Görevin, sana verilen metni (Context) analiz etmek "
        f"ve bu metindeki farklı nüansları ele alan tam {SORU_SAYISI} adet FARKLI Soru-Cevap çifti üretmektir.\n"
        "- Sorular birbirinin aynısı olmamalı.\n"
        "- Biri tanımsal, biri ilişkisel, biri de eleştirel olabilir.\n"
        "- Cevaplar sadece Context'e dayanmalı.\n"
        "- Çıktıyı şu JSON formatında ver: {{ 'pairs': [ {{'question': '...', 'answer': '...}}, {{...}} ] }}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"İşte Context:\n{context}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.7 
        )
        
        content = response.choices[0].message.content
        return json.loads(content) # {"pairs": [..., ..., ...]} döner

    except Exception as e:
        print(f"\n⚠️ Hata: {e}")
        return None

# --- ANA İŞLEM ---
def main():
    if not os.path.exists(GIRIS_DOSYASI):
        print(f"HATA: {GIRIS_DOSYASI} yok! Önce PDF ve EPUB jsonlarını birleştir.")
        return

    with open(GIRIS_DOSYASI, "r", encoding="utf-8") as f:
        tum_contextler = json.load(f)

    print(f"Toplam {len(tum_contextler)} context var.")
    print(f"Hedef Veri Sayısı: {len(tum_contextler) * SORU_SAYISI} adet QA")

    # Kaldığı yerden devam etme kontrolü
    mevcut_satir = 0
    if os.path.exists(CIKIS_DOSYASI):
        with open(CIKIS_DOSYASI, "r", encoding="utf-8") as f:
            mevcut_satir = sum(1 for line in f)
    
    # Context sayısına göre nerede kaldığımızı bul (Her context 3 satır ürettiği için)
    baslangic_index = mevcut_satir // SORU_SAYISI
    
    print(f"Daha önce {mevcut_satir} veri üretilmiş. {baslangic_index}. context'ten devam ediliyor...")

    with open(CIKIS_DOSYASI, "a", encoding="utf-8") as f_out:
        for i in tqdm(range(baslangic_index, len(tum_contextler)), desc="10k Operasyonu"):
            context = tum_contextler[i]
            
            if len(context) < 50: continue

            sonuc = gpt_ile_coklu_soru_uret(context)
            
            if sonuc and "pairs" in sonuc:
                for pair in sonuc["pairs"]:
                    # Her bir soru-cevabı ayrı satır olarak kaydet
                    veri_satiri = {
                        "context": context,
                        "question": pair.get("question"),
                        "answer": pair.get("answer")
                    }
                    f_out.write(json.dumps(veri_satiri, ensure_ascii=False) + "\n")
                
                f_out.flush()
            else:
                time.sleep(1)

    print("\n✅ MİSYON TAMAMLANDI! 10.000+ Veri Hazır.")

# def gpt_ile_soru_cevap_uret(context):
    """
    Verilen context'ten bir soru ve cevap üretir.
    """
    system_prompt = (
        "Sen uzman bir Marksist teorisyensin. Görevin, sana verilen metin parçasını (Context) "
        "kullanarak, bu metni en iyi açıklayan 1 adet Soru ve 1 adet Cevap oluşturmaktır.\n"
        "- Soru: Merak uyandırıcı ve doğrudan metinle ilgili olmalı.\n"
        "- Cevap: Sadece verilen Context'teki bilgilere dayanmalı, dışarıdan yorum katma. "
        "Cevap eğitici, net ve Türkçe olmalı.\n"
        "- Çıktıyı SADECE JSON formatında ver: {'question': '...', 'answer': '...'}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"İşte Context:\n{context}"}
            ],
            response_format={"type": "json_object"}, # JSON çıktıyı zorunlu kıl
            temperature=0.7 
        )
        
        # Gelen yanıtı JSON olarak ayrıştır
        content = response.choices[0].message.content
        return json.loads(content)

    except Exception as e:
        print(f"\n⚠️ Hata oluştu: {e}")
        return None

# --- ANA İŞLEM DÖNGÜSÜ ---

# def main():
#     # 1. Giriş dosyasını oku
#     if not os.path.exists(GIRIS_DOSYASI):
#         print(f"HATA: {GIRIS_DOSYASI} bulunamadı!")
#         return

#     with open(GIRIS_DOSYASI, "r", encoding="utf-8") as f:
#         tum_contextler = json.load(f)

#     print(f"Toplam {len(tum_contextler)} adet context yüklendi.")

#     # 2. Daha önce işlenenleri kontrol et (Kaldığı yerden devam etmesi için)
#     islenen_sayisi = 0
#     if os.path.exists(CIKIS_DOSYASI):
#         with open(CIKIS_DOSYASI, "r", encoding="utf-8") as f:
#             islenen_sayisi = sum(1 for line in f)
    
#     print(f"Daha önce işlenen: {islenen_sayisi}. Kaldığı yerden devam ediliyor...")

#     # 3. İşleme başla
#     # Dosyayı 'append' (ekleme) modunda açıyoruz ki her üretimde kaydetsin
#     with open(CIKIS_DOSYASI, "a", encoding="utf-8") as f_out:
        
#         # tqdm ile ilerleme çubuğu gösterelim
#         for i in tqdm(range(islenen_sayisi, len(tum_contextler)), desc="Veri Üretiliyor"):
#             context = tum_contextler[i]
            
#             # Context çok kısaysa (gürültü ise) atla
#             if len(context) < 50: 
#                 continue

#             # API İsteği
#             sonuc = gpt_ile_soru_cevap_uret(context)
            
#             if sonuc:
#                 # Veriyi birleştir: Context + Soru + Cevap
#                 veri_satiri = {
#                     "context": context,
#                     "question": sonuc.get("question"),
#                     "answer": sonuc.get("answer")
#                 }
                
#                 # JSONL formatında satır satır yaz (Veri kaybını önler)
#                 f_out.write(json.dumps(veri_satiri, ensure_ascii=False) + "\n")
#                 f_out.flush() # Buffer'ı boşalt, diske yazdığından emin ol
#             else:
#                 # Hata durumunda bekle (Rate limit koruması)
#                 time.sleep(2) 
            
#             # Her isteğin arasında çok kısa bekleme (opsiyonel)
#             # time.sleep(0.1) 

#     print("\n✅ TÜM İŞLEMLER TAMAMLANDI!")
#     print(f"Dosya hazır: {CIKIS_DOSYASI}")

if __name__ == "__main__":
    main()