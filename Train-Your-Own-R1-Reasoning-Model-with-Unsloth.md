### **Summary: Train Your Own R1 Reasoning Model with Unsloth**  
​Bạn có thể truy cập các notebook của Unsloth trên Google Colab để huấn luyện mô hình R1 reasoning bằng cách sử dụng GRPO. Dưới đây là một số liên kết trực tiếp đến các notebook tương ứng với từng mô hình:

- **Llama 3.1 (8B) - GRPO reasoning**: [[Mở trong Colab](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_%288B%29-GRPO.ipynb)](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Llama3.1_%288B%29-GRPO.ipynb)

- **Phi-4 (14B) - GRPO reasoning**: [[Mở trong Colab](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Phi_4_%2814B%29-GRPO.ipynb)](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Phi_4_%2814B%29-GRPO.ipynb)

- **Qwen2.5 (3B) - GRPO reasoning**: [[Mở trong Colab](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb)](https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen2.5_%283B%29-GRPO.ipynb)

Để xem danh sách đầy đủ các notebook của Unsloth, bạn có thể truy cập trang [[Unsloth Notebooks](https://docs.unsloth.ai/get-started/unsloth-notebooks)](https://docs.unsloth.ai/get-started/unsloth-notebooks).

Nếu bạn muốn cài đặt và chạy Unsloth trên Google Colab, hãy tham khảo hướng dẫn chi tiết tại [[Unsloth Documentation](https://docs.unsloth.ai/get-started/installing-%2B-updating/google-colab)](https://docs.unsloth.ai/get-started/installing-%2B-updating/google-colab).

Lưu ý rằng để sử dụng GRPO với Unsloth trên máy tính cá nhân, bạn cần cài đặt thêm thư viện `diffusers` bằng lệnh:

```bash
pip install diffusers
```


Chúc bạn thành công trong việc huấn luyện mô hình reasoning của riêng mình!

**Introduction**  
Unsloth introduces **reasoning capabilities** using **Group Relative Policy Optimization (GRPO)**, inspired by DeepSeek’s R1-Zero model. This enables models to autonomously extend their thinking time without human feedback.  

**Key Features & Benefits**  
- **80% Less VRAM** than Hugging Face + FA2, allowing training on **7GB VRAM** GPUs.  
- Supports **QLoRA and LoRA**, making it more accessible.  
- Converts **standard models** into reasoning models via **reinforcement learning (RL)**.  
- Works with **Llama 3.1 (8B), Phi-4 (14B), Mistral (7B), Qwen2.5 (7B), etc.**  
- Enables **custom models** for law, medicine, and other specialized fields.  

**GRPO & the "Aha Moment"**  
- Unlike **PPO (Proximal Policy Optimization)**, GRPO **does not require a value function**.  
- It **creates reasoning processes** by rewarding accurate outputs rather than relying on pre-existing reasoning data.  
- The model learns by generating **groups of responses**, comparing them, and reinforcing better reasoning.  

**Unsloth & vLLM Integration**  
- **20x throughput, 50% VRAM savings** with **dynamic quantization (4-bit & 16-bit layers)**.  
- Supports **fast inference and fine-tuning simultaneously**.  
- Optimized **VRAM usage**, reducing memory spikes in **batched generation**.  

**How to Use GRPO in Unsloth**  
1. Install dependencies:  
   ```bash
   pip install unsloth diffusers vllm
   ```
2. Load and train a model:  
   ```python
   from unsloth import FastLanguageModel
   model, tokenizer = FastLanguageModel.from_pretrained(
       "unsloth/Llama-3.2-3B-Instruct",
       fast_inference=True,
   )
   model.fast_generate(["Hello!"])
   ```
3. Wait at least **300 steps** for the reward signal to improve.  

**Conclusion**  
Unsloth’s **GRPO implementation democratizes reasoning model training**, making it possible with **minimal hardware** while enabling advanced capabilities like **self-verification and dynamic reasoning**. 🚀