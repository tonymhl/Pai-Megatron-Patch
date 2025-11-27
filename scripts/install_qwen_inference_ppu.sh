#!/bin/bash
#
# 平头哥PPU环境下千问模型推理部署安装脚本
# 适用于: Alibaba Cloud Linux 3 (基于RHEL 8) + PPU-ZW810E
#
# 使用方法:
#   chmod +x install_qwen_inference_ppu.sh
#   ./install_qwen_inference_ppu.sh
#

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 日志函数
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_step() {
    echo -e "\n${BLUE}===================================================${NC}"
    echo -e "${BLUE}[STEP]${NC} $1"
    echo -e "${BLUE}===================================================${NC}\n"
}

# 检查PPU环境
check_ppu_environment() {
    log_step "检查PPU环境"
    
    if command -v ppu-smi &> /dev/null; then
        log_info "检测到ppu-smi命令"
        ppu-smi
    else
        log_error "未检测到ppu-smi命令，请确认PPU驱动已正确安装"
        exit 1
    fi
    
    if command -v nvcc &> /dev/null; then
        log_info "CUDA兼容层版本:"
        nvcc --version
    else
        log_warn "未检测到nvcc命令，CUDA兼容层可能未安装"
    fi
}

# 安装系统依赖
install_system_deps() {
    log_step "安装系统依赖"
    
    if command -v yum &> /dev/null; then
        # RHEL/CentOS/Alibaba Cloud Linux
        log_info "检测到yum包管理器，安装系统依赖..."
        sudo yum install -y \
            git \
            git-lfs \
            wget \
            curl \
            tmux \
            htop \
            gcc \
            gcc-c++ \
            make \
            cmake \
            python3 \
            python3-devel \
            python3-pip
    elif command -v apt-get &> /dev/null; then
        # Debian/Ubuntu
        log_info "检测到apt包管理器，安装系统依赖..."
        sudo apt-get update
        sudo apt-get install -y \
            git \
            git-lfs \
            wget \
            curl \
            tmux \
            htop \
            build-essential \
            cmake \
            python3 \
            python3-dev \
            python3-pip \
            python3-venv
    else
        log_error "未检测到支持的包管理器"
        exit 1
    fi
    
    # 初始化git-lfs
    git lfs install
    log_info "系统依赖安装完成"
}

# 创建Python虚拟环境
setup_python_env() {
    log_step "配置Python环境"
    
    VENV_DIR="${HOME}/qwen_inference_env"
    
    if [ -d "$VENV_DIR" ]; then
        log_warn "虚拟环境 $VENV_DIR 已存在，跳过创建"
    else
        log_info "创建Python虚拟环境: $VENV_DIR"
        python3 -m venv "$VENV_DIR"
    fi
    
    log_info "激活虚拟环境..."
    source "$VENV_DIR/bin/activate"
    
    log_info "升级pip..."
    pip install --upgrade pip setuptools wheel -i https://mirrors.aliyun.com/pypi/simple/
}

# 安装深度学习依赖
install_dl_deps() {
    log_step "安装深度学习依赖"
    
    log_warn "="*60
    log_warn "重要提示: 平头哥PPU需要使用阿里云专用的PyTorch版本"
    log_warn "请确认您已从阿里云获取了PPU适配的PyTorch安装包"
    log_warn "="*60
    echo ""
    
    # 检查是否已有torch
    if python -c "import torch; print(torch.__version__)" 2>/dev/null; then
        log_info "检测到PyTorch已安装:"
        python -c "import torch; print(f'版本: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
    else
        log_warn "PyTorch未安装，尝试安装标准版本..."
        log_warn "如果PPU不兼容，请手动安装阿里云提供的PPU版本"
        
        # 尝试安装标准PyTorch（可能需要替换为PPU版本）
        pip install torch torchvision torchaudio -i https://mirrors.aliyun.com/pypi/simple/
    fi
    
    log_info "安装Transformers和相关依赖..."
    pip install \
        transformers>=4.40.0 \
        accelerate \
        sentencepiece \
        tiktoken \
        safetensors \
        protobuf \
        einops \
        scipy \
        -i https://mirrors.aliyun.com/pypi/simple/
    
    log_info "安装ModelScope用于模型下载..."
    pip install modelscope -i https://mirrors.aliyun.com/pypi/simple/
    
    log_info "尝试安装vLLM（用于高性能推理）..."
    pip install vllm -i https://mirrors.aliyun.com/pypi/simple/ || {
        log_warn "vLLM安装失败，可能需要PPU适配版本"
        log_warn "请联系阿里云技术支持获取PPU兼容的vLLM版本"
    }
    
    log_info "安装OpenAI客户端（用于API调用）..."
    pip install openai httpx -i https://mirrors.aliyun.com/pypi/simple/
}

# 创建模型目录
create_model_dirs() {
    log_step "创建模型目录"
    
    MODEL_DIR="/mnt/models"
    
    if [ ! -d "$MODEL_DIR" ]; then
        log_info "创建模型目录: $MODEL_DIR"
        sudo mkdir -p "$MODEL_DIR"
        sudo chmod 755 "$MODEL_DIR"
        sudo chown $(whoami):$(whoami) "$MODEL_DIR" 2>/dev/null || true
    else
        log_info "模型目录已存在: $MODEL_DIR"
    fi
}

# 下载千问模型
download_model() {
    log_step "下载千问模型"
    
    echo ""
    echo "请选择要下载的模型:"
    echo "1) Qwen2.5-7B-Instruct  (推荐，适合单卡)"
    echo "2) Qwen2.5-14B-Instruct (推荐2卡)"
    echo "3) Qwen2.5-32B-Instruct (推荐4卡)"
    echo "4) Qwen2.5-72B-Instruct (推荐8卡)"
    echo "5) Qwen3-8B             (最新版本)"
    echo "6) Qwen3-30B-A3B        (MoE模型，高效)"
    echo "0) 跳过下载"
    echo ""
    read -p "请输入选择 [0-6]: " model_choice
    
    case $model_choice in
        1)
            MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
            MODEL_DIR_NAME="Qwen2.5-7B-Instruct"
            ;;
        2)
            MODEL_NAME="Qwen/Qwen2.5-14B-Instruct"
            MODEL_DIR_NAME="Qwen2.5-14B-Instruct"
            ;;
        3)
            MODEL_NAME="Qwen/Qwen2.5-32B-Instruct"
            MODEL_DIR_NAME="Qwen2.5-32B-Instruct"
            ;;
        4)
            MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
            MODEL_DIR_NAME="Qwen2.5-72B-Instruct"
            ;;
        5)
            MODEL_NAME="Qwen/Qwen3-8B"
            MODEL_DIR_NAME="Qwen3-8B"
            ;;
        6)
            MODEL_NAME="Qwen/Qwen3-30B-A3B"
            MODEL_DIR_NAME="Qwen3-30B-A3B"
            ;;
        0)
            log_info "跳过模型下载"
            return 0
            ;;
        *)
            log_warn "无效选择，跳过模型下载"
            return 0
            ;;
    esac
    
    DOWNLOAD_PATH="/mnt/models/$MODEL_DIR_NAME"
    
    if [ -d "$DOWNLOAD_PATH" ]; then
        log_warn "模型目录已存在: $DOWNLOAD_PATH"
        read -p "是否覆盖下载? [y/N]: " overwrite
        if [ "$overwrite" != "y" ] && [ "$overwrite" != "Y" ]; then
            log_info "跳过下载"
            return 0
        fi
    fi
    
    log_info "下载模型: $MODEL_NAME -> $DOWNLOAD_PATH"
    log_info "这可能需要较长时间，请耐心等待..."
    
    python -c "
from modelscope import snapshot_download
snapshot_download('$MODEL_NAME', local_dir='$DOWNLOAD_PATH')
print('模型下载完成!')
"
}

# 创建推理脚本
create_inference_script() {
    log_step "创建推理脚本"
    
    SCRIPT_PATH="${HOME}/qwen_inference.py"
    
    cat > "$SCRIPT_PATH" << 'EOFSCRIPT'
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问模型推理脚本 - 适配平头哥PPU环境
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="千问模型推理")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/mnt/models/Qwen2.5-7B-Instruct",
        help="模型路径"
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="设备映射策略"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="最大生成token数"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="生成温度"
    )
    return parser.parse_args()


def load_model(model_path: str, device_map: str = "auto"):
    """加载千问模型"""
    print(f"正在加载模型: {model_path}")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        trust_remote_code=True
    )
    
    print("模型加载成功!")
    print(f"模型设备: {next(model.parameters()).device}")
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 512, 
                      temperature: float = 0.7, top_p: float = 0.9):
    """生成回复"""
    messages = [{"role": "user", "content": prompt}]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0
        )
    
    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response


def main():
    args = parse_args()
    
    # 加载模型
    model, tokenizer = load_model(args.model_path, args.device_map)
    
    # 交互式对话
    print("\n" + "=" * 60)
    print("千问模型推理服务已启动！")
    print("输入 'quit' 或 'exit' 退出")
    print("=" * 60 + "\n")
    
    while True:
        try:
            user_input = input("用户: ").strip()
            
            if user_input.lower() in ['quit', 'exit']:
                print("再见！")
                break
            
            if not user_input:
                continue
            
            response = generate_response(
                model, tokenizer, user_input,
                max_new_tokens=args.max_tokens,
                temperature=args.temperature
            )
            print(f"助手: {response}\n")
            
        except KeyboardInterrupt:
            print("\n再见！")
            break
        except Exception as e:
            print(f"错误: {e}")


if __name__ == "__main__":
    main()
EOFSCRIPT

    chmod +x "$SCRIPT_PATH"
    log_info "推理脚本已创建: $SCRIPT_PATH"
}

# 创建vLLM服务启动脚本
create_vllm_script() {
    log_step "创建vLLM服务启动脚本"
    
    SCRIPT_PATH="${HOME}/start_vllm_server.sh"
    
    cat > "$SCRIPT_PATH" << 'EOFSCRIPT'
#!/bin/bash
#
# vLLM推理服务启动脚本
#

MODEL_PATH="${1:-/mnt/models/Qwen2.5-7B-Instruct}"
MODEL_NAME="${2:-qwen}"
TP_SIZE="${3:-1}"
PORT="${4:-8000}"

echo "启动vLLM服务..."
echo "  模型路径: $MODEL_PATH"
echo "  模型名称: $MODEL_NAME"
echo "  张量并行: $TP_SIZE"
echo "  服务端口: $PORT"

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name "$MODEL_NAME" \
    --tensor-parallel-size "$TP_SIZE" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --trust-remote-code

EOFSCRIPT

    chmod +x "$SCRIPT_PATH"
    log_info "vLLM启动脚本已创建: $SCRIPT_PATH"
    log_info "使用方法: $SCRIPT_PATH [模型路径] [模型名称] [张量并行数] [端口]"
}

# 验证安装
verify_installation() {
    log_step "验证安装"
    
    log_info "验证Python包..."
    python -c "
import sys
print(f'Python版本: {sys.version}')

try:
    import torch
    print(f'PyTorch版本: {torch.__version__}')
    print(f'CUDA可用: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'设备数量: {torch.cuda.device_count()}')
except ImportError:
    print('警告: PyTorch未安装')

try:
    import transformers
    print(f'Transformers版本: {transformers.__version__}')
except ImportError:
    print('警告: Transformers未安装')

try:
    import vllm
    print(f'vLLM版本: {vllm.__version__}')
except ImportError:
    print('提示: vLLM未安装，可使用Transformers进行推理')

try:
    import modelscope
    print(f'ModelScope版本: {modelscope.__version__}')
except ImportError:
    print('警告: ModelScope未安装')
"
}

# 打印使用说明
print_usage() {
    log_step "安装完成"
    
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  安装完成！使用说明如下：${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "1. 激活虚拟环境:"
    echo "   source ~/qwen_inference_env/bin/activate"
    echo ""
    echo "2. 使用Transformers进行交互式推理:"
    echo "   python ~/qwen_inference.py --model-path /mnt/models/Qwen2.5-7B-Instruct"
    echo ""
    echo "3. 使用vLLM启动推理服务:"
    echo "   ~/start_vllm_server.sh /mnt/models/Qwen2.5-7B-Instruct qwen 1 8000"
    echo ""
    echo "4. 调用vLLM API:"
    echo '   curl http://localhost:8000/v1/chat/completions \'
    echo '     -H "Content-Type: application/json" \'
    echo '     -d '\''{"model":"qwen","messages":[{"role":"user","content":"你好"}]}'\'
    echo ""
    echo "5. 如遇PPU兼容问题，请联系阿里云技术支持获取专用软件包"
    echo ""
    echo -e "${GREEN}文档位置: /workspace/docs/PPU_QWEN_INFERENCE_GUIDE_zh-CN.md${NC}"
    echo ""
}

# 主函数
main() {
    echo ""
    echo "=================================================="
    echo " 平头哥PPU环境 - 千问模型推理部署安装脚本"
    echo "=================================================="
    echo ""
    
    check_ppu_environment
    install_system_deps
    setup_python_env
    install_dl_deps
    create_model_dirs
    download_model
    create_inference_script
    create_vllm_script
    verify_installation
    print_usage
}

# 运行主函数
main "$@"
