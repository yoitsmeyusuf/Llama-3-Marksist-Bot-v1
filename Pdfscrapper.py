import os
import re
import json
import math
import nltk
import pdfplumber  # <--- YENİ KÜTÜPHANE
from nltk.tokenize import sent_tokenize

# NLTK Türkçe desteğini indir
nltk.download('punkt', quiet=True)

# --- AYARLAR ---
HEDEF_KITAP_SAYISI = 10
KITAP_BASINA_CONTEXT = 200
MIN_KELIME = 40   
MAX_KELIME = 250  

# KIRPMA AYARLARI
BASTAN_ATLANACAK_SAYFA = 30
SONDAN_ATLANACAK_SAYFA = 30

PDF_KLASORU = "./pdf" 

def metni_temizle(text):
    """
    Bozuk karakterleri ve gereksiz formatları temizler.
    """
    if not text: return ""
    
    # CID Font hatalarını (cid:123) temizle (pdfplumber bazen bunları (cid:..) diye çıkarır)
    text = re.sub(r'\(cid:\d+\)', '', text)
    
    # Sayfa numaralarını sil
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*PAGE\s+\d+\s*$', '', text, flags=re.MULTILINE)
    
    # Dipnot referanslarını sil [1]
    text = re.sub(r'\[\d+\]', '', text)
    
    # Fazla boşlukları sil
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def context_olustur(raw_text):
    if not raw_text: return []
    
    sentences = sent_tokenize(raw_text, language='turkish')
    chunks = []
    current_chunk = ""
    
    for sentence in sentences:
        temp_chunk = (current_chunk + " " + sentence).strip()
        word_count = len(temp_chunk.split())
        
        if word_count < MAX_KELIME:
            current_chunk = temp_chunk
        else:
            if len(current_chunk.split()) >= MIN_KELIME:
                chunks.append(current_chunk)
            current_chunk = sentence
            
    if current_chunk and len(current_chunk.split()) >= MIN_KELIME:
        chunks.append(current_chunk)
        
    return chunks

def esit_dagilimli_secim(tum_parcalar, hedef_sayi):
    toplam = len(tum_parcalar)
    if toplam == 0: return []
    if toplam <= hedef_sayi: return tum_parcalar
    
    secilenler = []
    adim = toplam / hedef_sayi
    
    for i in range(hedef_sayi):
        index = int(i * adim)
        if index < toplam:
            secilenler.append(tum_parcalar[index])
            
    return secilenler

# --- ANA İŞLEM ---

try:
    dosyalar = [f for f in os.listdir(PDF_KLASORU) if f.endswith('.pdf')]
except FileNotFoundError:
    print(f"HATA: '{PDF_KLASORU}' klasörü yok.")
    dosyalar = []

tum_veri_seti = []

print(f"Toplam {len(dosyalar)} kitap bulundu. PDFPlumber motoru devrede...\n")

for dosya_adi in dosyalar:
    dosya_yolu = os.path.join(PDF_KLASORU, dosya_adi)
    print(f"📖 İşleniyor: {dosya_adi}...")
    
    try:
        # pdfplumber ile açıyoruz
        with pdfplumber.open(dosya_yolu) as pdf:
            toplam_sayfa = len(pdf.pages)
            ham_metin = ""
            
            # Sayfa Filtreleme
            okunan_sayfa_sayisi = 0
            for i, page in enumerate(pdf.pages):
                # İlk X sayfayı atla
                if i < BASTAN_ATLANACAK_SAYFA:
                    continue
                # Son Y sayfayı atla
                if i >= (toplam_sayfa - SONDAN_ATLANACAK_SAYFA):
                    break
                
                # Metni çıkar
                text = page.extract_text()
                if text:
                    ham_metin += text + " "
                    okunan_sayfa_sayisi += 1
            
            print(f"   -> {toplam_sayfa} sayfadan {okunan_sayfa_sayisi} sayfa okundu.")

            # Temizleme ve Parçalama
            temiz_metin = metni_temizle(ham_metin)
            
            # Ekstra Kontrol: Eğer temiz metin hala bozuksa veya boşsa uyar
            if len(temiz_metin) < 100:
                print("   ⚠️ UYARI: Metin çıkarılamadı veya çok kısa! (Taranmış resim olabilir mi?)")
                continue

            tum_parcalar = context_olustur(temiz_metin)
            print(f"   -> Toplam parça: {len(tum_parcalar)}")
            
            # Eşit Dağılımlı Seçim
            secilen_parcalar = esit_dagilimli_secim(tum_parcalar, KITAP_BASINA_CONTEXT)
            print(f"   -> Seçilen: {len(secilen_parcalar)} adet")
            
            tum_veri_seti.extend(secilen_parcalar)
        
    except Exception as e:
        print(f"   ⚠️ HATA ({dosya_adi}): {e}")

# Sonuçları Kaydet
dosya_adi_json = "pdf.json"
with open(dosya_adi_json, "w", encoding="utf-8") as f:
    json.dump(tum_veri_seti, f, ensure_ascii=False, indent=4)

print("-" * 30)
print(f"✅ İŞLEM TAMAMLANDI! Dosya: {dosya_adi_json}")
print(f"Toplam Context Sayısı: {len(tum_veri_seti)}")