# 平头哥PPU环境 - 千问推理快速参考

## 环境信息速查

```bash
# 查看PPU状态
ppu-smi

# 查看CUDA兼容层版本
nvcc --version

# 查看Python环境
python3 --version
pip list | grep -E "torch|transformers|vllm"
```

## 快速安装命令

```bash
# 1. 克隆Pai-Megatron-Patch
git clone --recurse-submodules https://github.com/alibaba/Pai-Megatron-Patch.git

# 2. 安装依赖
pip install transformers>=4.40.0 accelerate modelscope tiktoken \
    -i https://mirrors.aliyun.com/pypi/simple/

# 3. 下载模型 (使用ModelScope)
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2.5-7B-Instruct', local_dir='/mnt/models/Qwen2.5-7B-Instruct')"
```

## 推理方式速查

### 方式1: Transformers (最稳定)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained(
    "/mnt/models/Qwen2.5-7B-Instruct",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
tokenizer = AutoTokenizer.from_pretrained(
    "/mnt/models/Qwen2.5-7B-Instruct",
    trust_remote_code=True
)

messages = [{"role": "user", "content": "你好"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([text], return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True))
```

### 方式2: vLLM API服务 (高性能)

```bash
# 启动服务
python -m vllm.entrypoints.openai.api_server \
    --model /mnt/models/Qwen2.5-7B-Instruct \
    --served-model-name qwen \
    --tensor-parallel-size 1 \
    --host 0.0.0.0 --port 8000

# 调用API
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}]}'
```

## 模型规格与推荐配置

| 模型 | 显存需求(BF16) | 推荐PPU数 | 张量并行 |
|------|---------------|----------|---------|
| Qwen2.5-7B | ~14GB | 1 | 1 |
| Qwen2.5-14B | ~28GB | 1 | 1 |
| Qwen2.5-32B | ~64GB | 1 | 1 |
| Qwen2.5-72B | ~144GB | 2 | 2 |
| Qwen3-8B | ~16GB | 1 | 1 |
| Qwen3-30B-A3B | ~60GB | 1 | 1 |
| Qwen3-235B-A22B | ~470GB | 8 | 8 |

## 常用环境变量

```bash
# 指定使用的PPU卡
export CUDA_VISIBLE_DEVICES=0,1,2,3

# HuggingFace缓存目录
export HF_HOME=/mnt/cache/huggingface

# 禁用symlinks (某些文件系统需要)
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

# ModelScope缓存目录
export MODELSCOPE_CACHE=/mnt/cache/modelscope
```

## 故障排查

```bash
# 检查GPU/PPU内存使用
ppu-smi

# 检查Python导入
python -c "import torch; print(torch.cuda.is_available())"
python -c "import transformers; print(transformers.__version__)"

# 清理GPU缓存
python -c "import torch; torch.cuda.empty_cache()"

# 查看最近日志
dmesg | tail -50
```

## 联系支持

- 阿里云PAI工单: https://workorder.console.aliyun.com/
- Pai-Megatron-Patch钉钉群: 见README二维码
- GitHub Issues: https://github.com/alibaba/Pai-Megatron-Patch/issues
