# 平头哥PPU环境下千问模型推理部署指南

## 目录
- [环境概述](#环境概述)
- [前置条件](#前置条件)
- [方案一：使用vLLM进行高性能推理服务（推荐）](#方案一使用vllm进行高性能推理服务推荐)
- [方案二：使用HuggingFace Transformers进行推理](#方案二使用huggingface-transformers进行推理)
- [常见问题](#常见问题)

## 环境概述

您的服务器配置：
- **硬件**: 平头哥 PPU-ZW810E × 16 卡（每卡 96GB 显存）
- **总显存**: 约 1.5TB
- **PPU驱动版本**: 1.5.1-1d747a
- **CUDA兼容层**: release 13.0, V13.0.88
- **操作系统**: Alibaba Cloud Linux 3 (基于 RHEL 8)

> **注意**: 平头哥PPU使用的是自研的CUDA兼容层，而非NVIDIA原生CUDA。因此需要使用阿里云专门适配的深度学习库。

## 前置条件

### 1. 确认PPU驱动状态

```bash
# 检查PPU状态
ppu-smi

# 检查CUDA兼容层版本
nvcc --version
```

### 2. 安装Python虚拟环境（推荐）

```bash
# 安装Python 3.10或更高版本
sudo yum install python310 python310-devel python310-pip -y

# 或使用conda
# 下载并安装Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 创建虚拟环境
conda create -n qwen_inference python=3.10 -y
conda activate qwen_inference
```

## 方案一：使用vLLM进行高性能推理服务（推荐）

vLLM是一个高性能的LLM推理和服务库，支持高吞吐量和连续批处理。

### 步骤1：安装PPU适配的PyTorch

> **重要**: 平头哥PPU需要使用阿里云提供的专用PyTorch版本。请联系阿里云技术支持获取适配PPU的PyTorch wheel包，或使用阿里云官方提供的容器镜像。

```bash
# 方式A：使用阿里云官方提供的PyTorch（推荐）
# 请从阿里云PAI平台获取PPU适配的PyTorch安装包
# 示例（实际地址请咨询阿里云支持）：
pip install torch==2.1.0+ppu -f https://[阿里云PPU-PyTorch下载地址]

# 方式B：如果阿里云已预装环境，可能已有torch
pip show torch

# 验证PyTorch是否正常
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### 步骤2：安装vLLM（PPU兼容版本）

```bash
# 如果阿里云提供了PPU适配的vLLM版本
pip install vllm -i https://mirrors.aliyun.com/pypi/simple/

# 或从阿里云PAI获取定制版本（请咨询阿里云技术支持）
```

### 步骤3：下载千问模型

```bash
# 创建模型存储目录
mkdir -p /mnt/models

# 方式A：使用ModelScope下载（推荐国内用户）
pip install modelscope -i https://mirrors.aliyun.com/pypi/simple/

# 下载Qwen2.5-7B-Instruct（可根据显存选择不同规格）
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir /mnt/models/Qwen2.5-7B-Instruct

# 下载Qwen3模型
modelscope download --model Qwen/Qwen3-8B --local_dir /mnt/models/Qwen3-8B

# 方式B：使用git-lfs克隆
git lfs install
git clone https://www.modelscope.cn/Qwen/Qwen2.5-7B-Instruct.git /mnt/models/Qwen2.5-7B-Instruct
```

### 步骤4：启动vLLM推理服务

```bash
# 启动OpenAI兼容的API服务
# 根据您的16张PPU卡，可以使用张量并行
python -m vllm.entrypoints.openai.api_server \
    --model /mnt/models/Qwen2.5-7B-Instruct \
    --served-model-name qwen \
    --tensor-parallel-size 4 \
    --host 0.0.0.0 \
    --port 8000 \
    --trust-remote-code

# 对于更大的模型（如72B），可以使用更多卡
# --tensor-parallel-size 8 或 16
```

### 步骤5：调用推理服务

```bash
# 使用curl测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen",
    "messages": [
      {"role": "user", "content": "你好，请介绍一下你自己"}
    ],
    "max_tokens": 512
  }'
```

Python客户端示例：
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"  # vLLM不需要真实API key
)

response = client.chat.completions.create(
    model="qwen",
    messages=[
        {"role": "user", "content": "请用Python写一个快速排序算法"}
    ],
    max_tokens=1024
)

print(response.choices[0].message.content)
```

## 方案二：使用HuggingFace Transformers进行推理

如果vLLM不兼容您的PPU环境，可以使用原生Transformers进行推理。

### 步骤1：安装依赖

```bash
# 安装transformers和依赖
pip install transformers>=4.40.0 accelerate sentencepiece tiktoken \
    -i https://mirrors.aliyun.com/pypi/simple/

# 安装Flash Attention（如果PPU支持）
# pip install flash-attn --no-build-isolation
```

### 步骤2：推理脚本示例

创建 `qwen_inference.py`:

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问模型推理示例 - 适配平头哥PPU环境
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model(model_path: str, device_map: str = "auto"):
    """加载千问模型"""
    print(f"Loading model from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,  # 或 torch.float16
        device_map=device_map,
        trust_remote_code=True
    )
    
    print("Model loaded successfully!")
    return model, tokenizer

def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.9
):
    """生成回复"""
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    # 使用chat模板
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        do_sample=True
    )
    
    # 解码输出
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response

def main():
    # 模型路径（根据实际下载位置修改）
    model_path = "/mnt/models/Qwen2.5-7B-Instruct"
    
    # 加载模型
    model, tokenizer = load_model(model_path)
    
    # 交互式对话
    print("\n" + "="*50)
    print("千问模型推理服务已启动！输入'quit'退出")
    print("="*50 + "\n")
    
    while True:
        user_input = input("用户: ").strip()
        if user_input.lower() == 'quit':
            print("再见！")
            break
        
        if not user_input:
            continue
        
        response = generate_response(model, tokenizer, user_input)
        print(f"助手: {response}\n")

if __name__ == "__main__":
    main()
```

### 步骤3：运行推理

```bash
# 运行交互式推理
python qwen_inference.py

# 或指定使用特定PPU卡
CUDA_VISIBLE_DEVICES=0,1,2,3 python qwen_inference.py
```

## 模型选择指南

根据您的16卡96GB配置，以下是可运行的模型建议：

| 模型 | 参数量 | 推荐卡数 | 精度 | 备注 |
|------|--------|----------|------|------|
| Qwen2.5-7B-Instruct | 7B | 1卡 | BF16 | 基础对话 |
| Qwen2.5-14B-Instruct | 14B | 2卡 | BF16 | 更强能力 |
| Qwen2.5-32B-Instruct | 32B | 4卡 | BF16 | 高质量回复 |
| Qwen2.5-72B-Instruct | 72B | 8卡 | BF16 | 最强模型 |
| Qwen3-8B | 8B | 1卡 | BF16 | 最新版本 |
| Qwen3-30B-A3B (MoE) | 30B激活3B | 4卡 | BF16 | 高效MoE |
| Qwen3-235B-A22B (MoE) | 235B激活22B | 16卡 | BF16 | 超大MoE |

## 性能优化建议

### 1. 启用Flash Attention（如果PPU支持）
```python
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",  # 需要PPU支持
    device_map="auto"
)
```

### 2. 使用8bit/4bit量化（降低显存需求）
```bash
pip install bitsandbytes -i https://mirrors.aliyun.com/pypi/simple/
```

```python
from transformers import BitsAndBytesConfig

# 8bit量化配置
quantization_config = BitsAndBytesConfig(load_in_8bit=True)

# 4bit量化配置
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=quantization_config,
    device_map="auto"
)
```

### 3. 启用KV Cache优化
vLLM会自动管理KV Cache，对于Transformers可以设置：
```python
model.config.use_cache = True
```

## 常见问题

### Q1: 找不到ppu-smi命令？
确保PPU驱动已正确安装。联系阿里云技术支持确认驱动安装状态。

### Q2: torch.cuda.is_available() 返回 False？
平头哥PPU需要使用阿里云定制的PyTorch版本。请联系阿里云PAI团队获取正确的PyTorch安装包。

### Q3: vLLM无法启动？
1. 确认已安装PPU兼容版本的vLLM
2. 检查 `CUDA_VISIBLE_DEVICES` 环境变量
3. 尝试减少 `--tensor-parallel-size` 值

### Q4: 模型加载OOM（内存不足）？
1. 使用更多卡进行张量并行
2. 启用量化（8bit/4bit）
3. 选择更小的模型

### Q5: 如何获取阿里云PPU适配的软件包？
- 联系阿里云技术支持
- 使用阿里云PAI平台提供的官方镜像
- 咨询灵骏智算服务团队

## 相关资源

- [阿里云PAI灵骏](https://www.aliyun.com/product/bigdata/learn)
- [通义千问官方仓库](https://github.com/QwenLM/Qwen)
- [ModelScope千问模型](https://www.modelscope.cn/organization/Qwen)
- [vLLM官方文档](https://docs.vllm.ai/)
- [Pai-Megatron-Patch](https://github.com/alibaba/Pai-Megatron-Patch)

## 技术支持

如遇到PPU相关问题，请通过以下渠道获取帮助：
1. 阿里云PAI技术支持工单
2. Pai-Megatron-Patch钉钉交流群（扫描README中二维码）
3. 平头哥技术论坛
