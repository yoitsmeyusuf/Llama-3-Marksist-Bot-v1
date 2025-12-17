import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# --- AYARLAR ---
BASE_MODEL = "meta-llama/Meta-Llama-3-8B"
ADAPTER_PATH = "Llama-3-Marksist-Bot-v1" # Eğittiğin model klasörü

print("⏳ Model yükleniyor... (Biraz sürebilir)")

# 1. Ana Modeli (Base Model) 4-bit Olarak Yükle
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map={"": 0}, # GPU 0
    use_cache=True
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token_id = tokenizer.eos_token_id # Padding ayarı

# 2. Eğittiğin LoRA Adaptörlerini Ana Modele Entegre Et
# İşte sihir burada: Base Model + Senin Eğitimin
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)

print("✅ MODEL HAZIR! Marksizm hakkında sorular sorabilirsin.")
print("Çıkmak için 'q' veya 'exit' yaz.")
print("-" * 50)

def cevap_uret(soru, context=""):
    # Eğitimdeki formatın AYNISINI kullanmalıyız
    prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Aşağıdaki metni (Bağlam) kullanarak soruyu cevapla.

Bağlam:
{context}

Soru:
{soru}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
        **inputs,
        max_new_tokens=150,   # Cevabı çok uzatmasına izin verme
        
        # 🔥 SIKI YÖNETİM AYARLARI 🔥
        temperature=0.1,      # 0.6 idi. 0.1 yaparak "sadece en emin olduğun şeyi söyle" diyoruz.
        top_p=0.5,           # Olasılık havuzunu daraltıyoruz.
        top_k=40,            # Sadece en olası 40 kelimeye bak.
        
        repetition_penalty=1.2, # Tekrarı cezalandır.
        
        do_sample=True,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")], # Durması gereken yerleri kesinleştir.
        pad_token_id=tokenizer.eos_token_id,
        )
    
    # Sadece yeni üretilen cevabı al
    cevap = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return cevap.strip()

# --- SOHBET DÖNGÜSÜ ---
while True:
    soru = input("\n🗣️ SORU: ")
    if soru.lower() in ["q", "exit", "cikis"]:
        break
    
    # Şu an elimizde canlı context olmadığı için boş context veya genel bir bilgi verebiliriz.
    # Model genel bilgisini ve fine-tune edildiği üslubu kullanacak.
    cevap = cevap_uret(soru, context="Marksist literatür ve Kapital bağlamında.")
    
    print(f"\n🤖 CEVAP:\n{cevap}")
    print("-" * 50)