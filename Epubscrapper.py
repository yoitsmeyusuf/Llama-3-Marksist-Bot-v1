import os
import json
import re
import warnings
import nltk
from bs4 import BeautifulSoup
import ebooklib
from ebooklib import epub
from nltk.tokenize import sent_tokenize

# Gereksiz uyarıları gizle
warnings.filterwarnings("ignore")

# NLTK Türkçe desteğini indir
nltk.download('punkt', quiet=True)

# --- AYARLAR ---
EPUB_KLASORU = "./epub"  # EPUB dosyalarının olduğu klasör
MIN_KELIME = 40             # Çok kısa parçaları alma
MAX_KELIME = 250            # Context uzunluğu

def html_temizle(html_content):
    """HTML etiketlerini temizler ve saf metni döndürür."""
    soup = BeautifulSoup(html_content, 'html.parser')
    text = soup.get_text(separator=' ')
    
    # Fazla boşlukları temizle
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def context_olustur(raw_text):
    """Metni cümlelere bölüp anlamlı parçalar (chunks) oluşturur."""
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

# --- ANA İŞLEM ---

try:
    dosyalar = [f for f in os.listdir(EPUB_KLASORU) if f.endswith('.epub')]
except FileNotFoundError:
    print(f"❌ HATA: '{EPUB_KLASORU}' klasörü bulunamadı. Lütfen oluşturup EPUB'ları içine atın.")
    dosyalar = []

tum_veri_seti = []

print(f"📚 Toplam {len(dosyalar)} EPUB kitabı bulundu. İşlem başlıyor...\n")

for dosya_adi in dosyalar:
    dosya_yolu = os.path.join(EPUB_KLASORU, dosya_adi)
    print(f"📖 Kazınıyor: {dosya_adi}...")
    
    try:
        book = epub.read_epub(dosya_yolu)
        kitap_metni = ""
        
        # Kitabın her bölümünü (item) tek tek gez
        for item in book.get_items():
            # Sadece döküman (metin) olanları al (resim, stil dosyası vb. atla)
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                ham_html = item.get_content()
                temiz_bolum = html_temizle(ham_html)
                kitap_metni += temiz_bolum + " "
        
        # Tüm kitabı parçalara ayır
        parcalar = context_olustur(kitap_metni)
        print(f"   -> {len(parcalar)} adet context çıkarıldı.")
        
        # Hepsini ana listeye ekle
        tum_veri_seti.extend(parcalar)

    except Exception as e:
        print(f"   ⚠️ HATA ({dosya_adi}): {e}")

# Sonuçları Kaydet
dosya_adi_json = "final_epub_context.json"
with open(dosya_adi_json, "w", encoding="utf-8") as f:
    json.dump(tum_veri_seti, f, ensure_ascii=False, indent=4)

print("-" * 30)
print(f"✅ İŞLEM TAMAMLANDI!")
print(f"Toplam Context Sayısı: {len(tum_veri_seti)}")
print(f"Dosya: {dosya_adi_json}")