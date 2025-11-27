#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
千问模型推理示例代码
适用于: 平头哥PPU环境 (阿里云灵骏智算)

功能:
- 单轮对话
- 多轮对话
- 批量推理
- 流式输出

使用方法:
    python qwen_inference_example.py --model-path /mnt/models/Qwen2.5-7B-Instruct
"""

import os
import sys
import time
import argparse
from typing import List, Dict, Generator, Optional

import torch


def check_environment():
    """检查运行环境"""
    print("=" * 60)
    print("环境检查")
    print("=" * 60)
    print(f"Python版本: {sys.version}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU数量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GB")
    print("=" * 60 + "\n")


class QwenInference:
    """千问模型推理类"""
    
    def __init__(
        self,
        model_path: str,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        max_memory: Optional[Dict] = None
    ):
        """
        初始化推理模型
        
        Args:
            model_path: 模型路径
            device_map: 设备映射策略 ("auto", "cuda:0", "balanced", etc.)
            torch_dtype: 模型精度 (torch.bfloat16, torch.float16)
            max_memory: 每个设备的最大显存限制
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        print(f"正在加载模型: {model_path}")
        start_time = time.time()
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        load_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True
        }
        
        if max_memory:
            load_kwargs["max_memory"] = max_memory
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            **load_kwargs
        )
        
        self.model.eval()
        
        load_time = time.time() - start_time
        print(f"模型加载完成! 耗时: {load_time:.2f}秒")
        print(f"模型设备: {next(self.model.parameters()).device}")
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 50,
        repetition_penalty: float = 1.1,
        do_sample: bool = True
    ) -> str:
        """
        对话生成
        
        Args:
            messages: 对话历史 [{"role": "user/assistant", "content": "..."}]
            max_new_tokens: 最大生成token数
            temperature: 生成温度，越高越随机
            top_p: nucleus采样参数
            top_k: top-k采样参数
            repetition_penalty: 重复惩罚
            do_sample: 是否采样（False则贪婪解码）
        
        Returns:
            生成的回复文本
        """
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer(
            [text],
            return_tensors="pt"
        ).to(self.model.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                top_k=top_k if do_sample else None,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            )
        
        # 只取新生成的部分
        generated_ids = generated_ids[:, model_inputs.input_ids.shape[1]:]
        response = self.tokenizer.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]
        
        return response
    
    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9
    ) -> Generator[str, None, None]:
        """
        流式对话生成
        
        Args:
            messages: 对话历史
            max_new_tokens: 最大生成token数
            temperature: 生成温度
            top_p: nucleus采样参数
        
        Yields:
            逐个生成的token文本
        """
        from transformers import TextIteratorStreamer
        from threading import Thread
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer(
            [text],
            return_tensors="pt"
        ).to(self.model.device)
        
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        
        generation_kwargs = {
            **model_inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": True
        }
        
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for text_chunk in streamer:
            yield text_chunk
        
        thread.join()
    
    def batch_inference(
        self,
        prompts: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        batch_size: int = 4
    ) -> List[str]:
        """
        批量推理
        
        Args:
            prompts: 输入提示列表
            max_new_tokens: 最大生成token数
            temperature: 生成温度
            batch_size: 批处理大小
        
        Returns:
            生成的回复列表
        """
        results = []
        
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i + batch_size]
            
            # 构建消息
            batch_messages = [
                [{"role": "user", "content": p}]
                for p in batch_prompts
            ]
            
            # 应用chat模板
            texts = [
                self.tokenizer.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=True
                )
                for m in batch_messages
            ]
            
            # 批量编码
            model_inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.model.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
                )
            
            # 解码
            for j, (input_ids, output_ids) in enumerate(
                zip(model_inputs.input_ids, generated_ids)
            ):
                response = self.tokenizer.decode(
                    output_ids[len(input_ids):],
                    skip_special_tokens=True
                )
                results.append(response)
            
            print(f"已处理 {min(i + batch_size, len(prompts))}/{len(prompts)}")
        
        return results


def demo_single_turn(model: QwenInference):
    """单轮对话示例"""
    print("\n" + "=" * 60)
    print("示例1: 单轮对话")
    print("=" * 60)
    
    messages = [
        {"role": "user", "content": "请用Python实现一个快速排序算法，并解释其原理"}
    ]
    
    response = model.chat(messages, max_new_tokens=1024)
    print(f"\n用户: {messages[0]['content']}")
    print(f"\n助手: {response}")


def demo_multi_turn(model: QwenInference):
    """多轮对话示例"""
    print("\n" + "=" * 60)
    print("示例2: 多轮对话")
    print("=" * 60)
    
    messages = []
    
    # 第一轮
    messages.append({"role": "user", "content": "什么是机器学习?"})
    response1 = model.chat(messages)
    messages.append({"role": "assistant", "content": response1})
    print(f"\n[轮次1]")
    print(f"用户: {messages[0]['content']}")
    print(f"助手: {response1}")
    
    # 第二轮
    messages.append({"role": "user", "content": "它和深度学习有什么区别?"})
    response2 = model.chat(messages)
    messages.append({"role": "assistant", "content": response2})
    print(f"\n[轮次2]")
    print(f"用户: {messages[2]['content']}")
    print(f"助手: {response2}")


def demo_stream(model: QwenInference):
    """流式输出示例"""
    print("\n" + "=" * 60)
    print("示例3: 流式输出")
    print("=" * 60)
    
    messages = [
        {"role": "user", "content": "写一首关于人工智能的七言绝句"}
    ]
    
    print(f"\n用户: {messages[0]['content']}")
    print("\n助手: ", end="", flush=True)
    
    for chunk in model.stream_chat(messages, max_new_tokens=256):
        print(chunk, end="", flush=True)
    
    print()


def demo_batch(model: QwenInference):
    """批量推理示例"""
    print("\n" + "=" * 60)
    print("示例4: 批量推理")
    print("=" * 60)
    
    prompts = [
        "北京的天气怎么样?",
        "Python和Java哪个更适合初学者?",
        "推荐几本关于人工智能的书籍",
        "如何提高编程能力?"
    ]
    
    print(f"\n正在批量处理 {len(prompts)} 个问题...")
    responses = model.batch_inference(prompts, max_new_tokens=256, batch_size=2)
    
    for prompt, response in zip(prompts, responses):
        print(f"\n问: {prompt}")
        print(f"答: {response[:200]}{'...' if len(response) > 200 else ''}")


def interactive_mode(model: QwenInference):
    """交互式对话模式"""
    print("\n" + "=" * 60)
    print("交互式对话模式")
    print("输入 'quit' 退出, 'clear' 清除对话历史")
    print("输入 'stream' 切换流式/非流式模式")
    print("=" * 60)
    
    messages = []
    stream_mode = False
    
    while True:
        try:
            user_input = input("\n用户: ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() == 'quit':
                print("再见!")
                break
            
            if user_input.lower() == 'clear':
                messages = []
                print("对话历史已清除")
                continue
            
            if user_input.lower() == 'stream':
                stream_mode = not stream_mode
                print(f"流式模式: {'开启' if stream_mode else '关闭'}")
                continue
            
            messages.append({"role": "user", "content": user_input})
            
            print("\n助手: ", end="", flush=True)
            
            if stream_mode:
                full_response = ""
                for chunk in model.stream_chat(messages):
                    print(chunk, end="", flush=True)
                    full_response += chunk
                print()
                response = full_response
            else:
                response = model.chat(messages)
                print(response)
            
            messages.append({"role": "assistant", "content": response})
            
        except KeyboardInterrupt:
            print("\n\n再见!")
            break
        except Exception as e:
            print(f"\n错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="千问模型推理示例")
    parser.add_argument(
        "--model-path",
        type=str,
        default="/mnt/models/Qwen2.5-7B-Instruct",
        help="模型路径"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["demo", "interactive"],
        default="interactive",
        help="运行模式: demo(演示) / interactive(交互)"
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="设备映射策略"
    )
    parser.add_argument(
        "--check-env",
        action="store_true",
        help="检查运行环境"
    )
    
    args = parser.parse_args()
    
    if args.check_env:
        check_environment()
        return
    
    check_environment()
    
    # 加载模型
    model = QwenInference(
        model_path=args.model_path,
        device_map=args.device_map
    )
    
    if args.mode == "demo":
        # 运行演示
        demo_single_turn(model)
        demo_multi_turn(model)
        demo_stream(model)
        demo_batch(model)
    else:
        # 交互式模式
        interactive_mode(model)


if __name__ == "__main__":
    main()
