# Llama3-Turkish-Marxist-Bot

Türkçe diyalektik materyalizm ve Marksist teori üzerine özel olarak eğitilmiş Llama 3 tabanlı dil modeli. Bu proje, QLoRA (Quantized Low-Rank Adaptation) tekniği kullanarak Meta-Llama-3-8B modelini Türkçe Marksist literatür üzerinde fine-tune eder.

## 📋 Özellikler

- **Base Model**: Meta-Llama-3-8B
- **Fine-tuning Yöntemi**: QLoRA (4-bit quantization + LoRA)
- **Dil**: Türkçe
- **Alan**: Diyalektik Materyalizm, Marksist Teori, Sınıf Analizi
- **Veri Büyüklüğü**: ~10.000 soru-cevap çifti
- **Hugging Face**: [yoitsmeyusuf/Llama-3-Marksist-Bot-v1](https://huggingface.co/yoitsmeyusuf/Llama-3-Marksist-Bot-v1)

## 🎯 Ne Yapabilir?

- Marksist kavramları (artı-değer, sınıf bilinci, diyalektik vb.) açıklayabilir
- Kapitalist ekonomik yapılar hakkında eleştirel analiz yapabilir
- Tarihsel materyalizm perspektifinden olayları değerlendirebilir
- Türkçe metinlerden teorik çıkarımlar yapabilir

## 🛠️ Kurulum

### Gereksinimler

```bash
pip install torch transformers datasets peft trl bitsandbytes accelerate
```

### Hugging Face Token

Llama 3 modeline erişim için [Hugging Face](https://huggingface.co/settings/tokens) token'ı gereklidir:

```python
from huggingface_hub import login
login("YOUR_HF_TOKEN")
```

## 🚀 Kullanım

### Model Inference

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Tokenizer ve base model yükle
base_model_name = "meta-llama/Meta-Llama-3-8B"
adapter_model_name = "yoitsmeyusuf/Llama-3-Marksist-Bot-v1"

tokenizer = AutoTokenizer.from_pretrained(base_model_name)

# Llama 3 chat template ayarla
tokenizer.chat_template = """
{% set loop_messages = messages %}
{% for message in loop_messages %}
    {% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n' + message['content'] | trim + '<|eot_id|>' %}
    {% if loop.index0 == 0 %}
        {% set content = bos_token + content %}
    {% endif %}
    {{ content }}
{% endfor %}
{% if add_generation_prompt %}
    {{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}
{% endif %}
"""

# Model yükle
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    load_in_4bit=True,
    device_map="cuda"
)

model = PeftModel.from_pretrained(base_model, adapter_model_name)

# Soru sor
messages = [
    {"role": "system", "content": "Sen diyalektik materyalizm konusunda uzman bir teorisyensin."},
    {"role": "user", "content": "Artı-değer nedir ve nasıl oluşur?"}
]

text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to("cuda")

outputs = model.generate(**inputs, max_new_tokens=256, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## 📚 Dataset Yapısı

Eğitim verisi JSONL formatında şu yapıya sahip:

```json
{
  "context": "Kapital'in birinci cildinden alınmış teorik açıklama...",
  "question": "Artı-değer sömürüsü nasıl gerçekleşir?",
  "answer": "Kapitalist, işçinin emek-gücünü satın alarak..."
}
```

### Veri Hazırlama

```python
import json

# Örnek veri oluşturma
data = {
    "context": "Marx'ın teorisine göre...",
    "question": "Sınıf mücadelesi nedir?",
    "answer": "Sınıf mücadelesi, toplumsal üretim ilişkilerinde..."
}

with open("dataset.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps(data, ensure_ascii=False) + "\n")
```

## 🔧 Fine-Tuning Süreci

### 1. Model Ayarları

```python
# 4-bit Quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA Konfigürasyonu
lora_config = LoraConfig(
    r=64,                    # Rank (yüksek = daha fazla kapasite)
    lora_alpha=128,          # Scaling factor
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # Attention
        "gate_proj", "up_proj", "down_proj"       # MLP
    ],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)
```

### 2. Eğitim Parametreleri

```python
training_args = SFTConfig(
    output_dir="./sonuclar",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    max_seq_length=2048,        # Uzun bağlam desteği
    learning_rate=2e-4,
    fp16=True,
    gradient_checkpointing=True, # VRAM tasarrufu
    logging_steps=25,
    save_strategy="epoch"
)
```

### 3. Eğitimi Başlat

```python
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    processing_class=tokenizer,
    args=training_args
)

trainer.train()
```

## 💾 Model Kaydetme

```python
# Local kayıt
trainer.model.save_pretrained("Llama-3-Marksist-Bot-v2")
tokenizer.save_pretrained("Llama-3-Marksist-Bot-v2")

# Hugging Face'e yükleme
model.push_to_hub("username/model-name")
tokenizer.push_to_hub("username/model-name")
```

## 📊 Performans

- **VRAM Kullanımı**: ~12GB (4-bit quantization ile)
- **Eğitim Süresi**: 10k veri için 1 epoch ~2-3 saat (RTX 3090)
- **Context Length**: 2048 token
- **Trainable Parameters**: ~3.5% (LoRA sayesinde)


## 📖 Kaynaklar

- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [Llama 3 Model Card](https://huggingface.co/meta-llama/Meta-Llama-3-8B)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [TRL SFTTrainer](https://huggingface.co/docs/trl)

## 🤝 Katkıda Bulunma

Dataset genişletmeleri, model iyileştirmeleri ve hata düzeltmeleri için pull request'ler memnuniyetle karşılanır.

## ⚖️ Lisans

Bu proje eğitim amaçlıdır. Llama 3 modelinin [Meta lisans koşulları](https://llama.meta.com/llama3/license/) geçerlidir.

## 📧 İletişim

Sorularınız için issue açabilir veya [Hugging Face](https://huggingface.co/yoitsmeyusuf) üzerinden iletişime geçebilirsiniz.

---

**Not**: Bu model akademik ve eğitim amaçlıdır. Ürettiği içerikler belirli bir ideolojik çerçeveden yazılmıştır ve eleştirel düşünme ile değerlendirilmelidir.
