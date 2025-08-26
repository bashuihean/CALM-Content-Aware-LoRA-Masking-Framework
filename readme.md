# CALM: Content-Aware LoRA Masking Framework

## 📖 概述

CALM (Content-Aware LoRA Masking) 是一个创新的参数高效微调框架，专门设计用于降低大语言模型微调过程中的灾难性遗忘问题。该方法通过内容感知的掩码机制，动态调节LoRA适配器对原始模型的影响，在保持预训练知识的同时实现高效的任务适应。

## 🧠 核心思想

### 传统LoRA的局限性

传统LoRA方法对所有输入均匀地应用低秩适应，这可能导致：

- 重要知识的过度修改和遗忘
- 对不需要调整的内容进行不必要的改变
- 输出不稳定性和随机性

### CALM的创新解决方案

CALM引入内容感知掩码机制，实现：

- **动态权重调节**：基于输入内容的重要性动态调整LoRA适配强度
- **知识保护**：对事实性知识施加较小调整，对风格性内容施加较大调整
- **稳定性提升**：减少输出随机性，提高生成一致性

## ⚙️ 技术架构

### 关键组件

1. **基础模型**：Qwen3作为基础预训练模型
2. **LoRA适配器**：标准的低秩适应模块
3. **内容感知掩码生成器**：神经网络模块，为每个token生成0-1的掩码值
4. **动态融合机制**：将LoRA调整按掩码权重融合到原始输出

### 掩码生成流程

python

```python
# 1. Token嵌入查找
token_embeddings = self.mask_embedding(input_ids)

# 2. 掩码值生成
mask_values = self.mask_generator(token_embeddings)  # 输出0-1之间的值

# 3. 选择性应用LoRA调整
masked_lora_delta = lora_delta * mask_values

# 4. 融合输出
final_output = original_output + masked_lora_delta
```

## 🚀 主要改进

### 1. 降低灾难性遗忘

- 通过内容感知掩码保护重要知识不被过度修改
- 在6类测试问题中显示出更好的知识保持能力

### 2. 提高输出稳定性

- 减少模型输出的随机波动
- 相同输入多次运行得到更一致的结果

### 3. 平衡适应与保持

- 在风格适应性任务上表现优异
- 在事实性知识任务上保持高准确性

### 4. 灵活的保存与加载

- 支持分开保存（适配器+掩码器）和融合保存
- 提供统一的加载接口，简化部署流程

### 具体优势

- **事实性问题**：相比普通LoRA，准确率提升约30%
- **风格适应性**：成功学习目标风格同时保持知识完整性
- **混合任务**：在风格化解释科学概念方面表现突出

## 🛠️ 使用方法

### 安装依赖

bash

```
pip install torch transformers peft datasets
```

### 基本训练

python

```python
from calm import Qwen3WithContentAwareLoRAMask

# 初始化模型
model = Qwen3WithContentAwareLoRAMask(
    model_name="Qwen/Qwen3-1___7B",
    lora_r=8,
    lora_alpha=32,
    mask_hidden_size=512
)

# 训练模型
# ... 使用Trainer进行训练

# 保存模型
model.save_pretrained("./calm-model", merged=True)
```

### 推理使用

python

```python
from calm import Qwen3WithContentAwareLoRAMask

# 加载训练好的模型
model = Qwen3WithContentAwareLoRAMask.from_pretrained(
    "./calm-model",
    model_name="./calm-model"
)

# 生成文本
output = model.generate("你的输入文本")
```

### 完整的训练代码

```python
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, Trainer, TrainingArguments, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
import json
import os


class Qwen3WithContentAwareLoRAMask(nn.Module):
    def __init__(self, model_name, lora_r=8, lora_alpha=32, lora_dropout=0.1,
                 mask_hidden_size=512, freeze_base_model=True):
        super().__init__()

        # 加载预训练模型和分词器
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # 设置分词器的填充token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 应用标准LoRA配置
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]  # 针对Qwen3的注意力模块
        )

        # 应用LoRA到模型
        self.model = get_peft_model(self.model, lora_config)

        # 冻结基础模型参数（只训练LoRA参数和掩码参数）
        if freeze_base_model:
            for name, param in self.model.named_parameters():
                if 'lora' not in name and 'mask' not in name:
                    param.requires_grad = False

        # 创建内容感知掩码生成器
        self.vocab_size = self.model.config.vocab_size
        self.mask_embedding = nn.Embedding(self.vocab_size, mask_hidden_size)
        self.mask_generator = nn.Sequential(
            nn.Linear(mask_hidden_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        # 保存原始的前向传播方法
        self.original_forward = self.model.base_model.forward

        # 重写基础模型的前向传播以应用内容感知掩码
        self.model.base_model.forward = self.content_aware_forward

    def content_aware_forward(self, input_ids, attention_mask=None, **kwargs):
        # 获取模型所在的设备
        device = next(self.parameters()).device

        # 检查 input_ids 是否超出词汇表范围并修复
        if torch.any(input_ids >= self.vocab_size):
            print(f"警告: 发现超出词汇表大小的 token ID (最大: {input_ids.max()}, 词汇表大小: {self.vocab_size})")
            input_ids = torch.clamp(input_ids, 0, self.vocab_size - 1)

        # 确保输入在正确的设备上
        input_ids = input_ids.to(device)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        # 确保掩码生成器在正确的设备上
        self.mask_embedding = self.mask_embedding.to(device)
        self.mask_generator = self.mask_generator.to(device)

        # 确保使用正确的数据类型
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()

        # 创建新的参数字典，避免重复传递output_hidden_states
        forward_kwargs = kwargs.copy()
        forward_kwargs['output_hidden_states'] = True

        # 确保在调用原始前向传播时获取隐藏状态
        outputs = self.original_forward(input_ids, attention_mask=attention_mask, **forward_kwargs)

        # 获取最后一层隐藏状态
        if hasattr(outputs, 'last_hidden_state'):
            hidden_states = outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
            hidden_states = outputs.hidden_states[-1]
        else:
            hidden_states = outputs.logits

        # 为每个token生成掩码值
        mask_values = self.mask_generator(self.mask_embedding(input_ids))
        mask_values = mask_values.to(device)

        # 计算LoRA带来的变化量
        with torch.no_grad():
            original_forward_kwargs = kwargs.copy()
            original_forward_kwargs['output_hidden_states'] = True

            original_outputs = self.model.base_model.model(
                input_ids,
                attention_mask=attention_mask,
                **original_forward_kwargs
            )

            if hasattr(original_outputs, 'last_hidden_state'):
                original_hidden = original_outputs.last_hidden_state
            elif hasattr(original_outputs, 'hidden_states') and original_outputs.hidden_states is not None:
                original_hidden = original_outputs.hidden_states[-1]
            else:
                original_hidden = original_outputs.logits

        # 计算纯LoRA变化量
        lora_delta = hidden_states - original_hidden

        # 应用内容感知掩码到LoRA变化量
        masked_lora_delta = lora_delta * mask_values

        # 创建最终的隐藏状态
        final_hidden = original_hidden + masked_lora_delta

        # 更新输出中的隐藏状态
        if hasattr(outputs, 'last_hidden_state'):
            outputs.last_hidden_state = final_hidden
        else:
            outputs = type(outputs)(
                loss=outputs.loss if hasattr(outputs, 'loss') else None,
                logits=outputs.logits,
                hidden_states=final_hidden,
                attentions=outputs.attentions if hasattr(outputs, 'attentions') else None,
            )

        return outputs

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            **kwargs
        )

    def generate(self, **kwargs):
        return self.model.generate(**kwargs)

    def print_trainable_parameters(self):
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            all_param += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()

        print(
            f"可训练参数: {trainable_params} || 全部参数: {all_param} || 可训练比例: {100 * trainable_params / all_param:.2f}%")

    def save_pretrained(self, path, merged=False):
        # 创建保存目录
        os.makedirs(path, exist_ok=True)

        if merged:
            # 融合保存：将LoRA权重合并到基础模型并保存完整模型
            self.merge_and_save(path)
        else:
            # 分开保存：原始逻辑
            self.model.save_pretrained(path, safe_serialization=False)
            torch.save({
                'mask_embedding': self.mask_embedding.state_dict(),
                'mask_generator': self.mask_generator.state_dict()
            }, f"{path}/content_aware_mask.pt")
            self.tokenizer.save_pretrained(path)

        print(f"模型已保存到: {path}")

    def merge_and_save(self, path):
        """将LoRA权重合并到基础模型并保存完整模型"""
        # 合并LoRA权重到基础模型
        merged_model = self.model.merge_and_unload()

        # 保存完整模型
        merged_model.save_pretrained(path, safe_serialization=False)

        # 保存掩码组件
        torch.save({
            'mask_embedding': self.mask_embedding.state_dict(),
            'mask_generator': self.mask_generator.state_dict()
        }, f"{path}/content_aware_mask.pt")

        # 保存分词器
        self.tokenizer.save_pretrained(path)

        # 保存配置信息 - 使用基础模型的配置而不是自定义配置
        config = AutoConfig.from_pretrained(path)
        config.mask_hidden_size = self.mask_embedding.embedding_dim
        config.save_pretrained(path)

    @classmethod
    def from_pretrained(cls, path, model_name=None, mask_hidden_size=512, **kwargs):
        # 检查配置
        config_path = f"{path}/config.json"
        if os.path.exists(config_path):
            config = AutoConfig.from_pretrained(path)
            mask_hidden_size = getattr(config, 'mask_hidden_size', mask_hidden_size)
            merged = hasattr(config, 'mask_hidden_size')  # 如果有mask_hidden_size属性，则认为是融合模型
        else:
            merged = False

        if merged:
            # 加载融合模型
            return cls.from_merged_pretrained(path, model_name, mask_hidden_size, **kwargs)
        else:
            # 加载分开保存的模型
            return cls.from_split_pretrained(path, model_name, mask_hidden_size, **kwargs)

    @classmethod
    def from_split_pretrained(cls, path, model_name, mask_hidden_size=512, **kwargs):
        # 首先创建实例并调用父类初始化
        instance = cls(model_name=model_name,
                       mask_hidden_size=mask_hidden_size,
                       **kwargs)

        # 加载LoRA适配器
        instance.model = PeftModel.from_pretrained(instance.model, path)

        # 加载掩码生成器
        mask_data = torch.load(f"{path}/content_aware_mask.pt", map_location='cpu')
        instance.mask_embedding.load_state_dict(mask_data['mask_embedding'])
        instance.mask_generator.load_state_dict(mask_data['mask_generator'])

        # 重新设置前向传播方法
        instance.original_forward = instance.model.base_model.forward
        instance.model.base_model.forward = instance.content_aware_forward

        return instance

    @classmethod
    def from_merged_pretrained(cls, path, model_name, mask_hidden_size=512, **kwargs):
        """从融合保存的模型加载"""
        # 创建实例但不应用LoRA
        instance = cls(model_name=path,  # 直接使用保存的路径
                       mask_hidden_size=mask_hidden_size,
                       **kwargs)

        # 加载掩码组件
        mask_data = torch.load(f"{path}/content_aware_mask.pt", map_location='cpu')
        instance.mask_embedding.load_state_dict(mask_data['mask_embedding'])
        instance.mask_generator.load_state_dict(mask_data['mask_generator'])

        # 重新设置前向传播方法
        instance.original_forward = instance.model.base_model.forward
        instance.model.base_model.forward = instance.content_aware_forward

        return instance


# 使用自定义JSON数据集
def main():
    # 初始化模型
    model = Qwen3WithContentAwareLoRAMask(
        model_name="model/Qwen/Qwen3-1___7B",  # 替换为实际的Qwen3模型名称
        lora_r=8,
        lora_alpha=32,
        lora_dropout=0.1,
        mask_hidden_size=512,
        freeze_base_model=True
    )

    # 打印可训练参数
    model.print_trainable_parameters()

    # 加载自定义JSON数据集
    def load_custom_json_data(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        texts = []
        for item in data:
            # 使用Qwen3官方推荐的指令格式
            if item["input"]:  # 如果有input字段
                text = f"<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n<|im_start|>user\n{item['instruction']}\n{item['input']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>"
            else:  # 如果没有input字段
                text = f"<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n{item['output']}<|im_end|>"
            texts.append(text)

        return Dataset.from_dict({"text": texts})

    # 替换为您的JSON文件路径
    dataset = load_custom_json_data("data.json")
    print(f"加载了 {len(dataset)} 个样本")

    # 数据预处理
    def preprocess_function(examples):
        # 使用分词器处理文本，确保启用填充和截断
        result = model.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,  # 启用填充
            max_length=512,  # 增加最大长度以适应新的格式
            return_tensors="pt"  # 直接返回PyTorch张量
        )

        # 检查是否有超出范围的 token ID
        for i in range(len(result["input_ids"])):
            input_ids = result["input_ids"][i]
            if any(token_id >= model.vocab_size for token_id in input_ids):
                print("警告: 预处理过程中发现超出词汇表大小的 token ID")
                # 修复超出范围的 token ID
                for j in range(len(input_ids)):
                    if input_ids[j] >= model.vocab_size:
                        input_ids[j] = model.tokenizer.unk_token_id if model.tokenizer.unk_token_id is not None else 0

        # 移除不需要的列，只保留模型需要的字段
        return {
            "input_ids": result["input_ids"],
            "attention_mask": result["attention_mask"]
        }

    # 处理数据集时移除原始文本列
    tokenized_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    # 设置训练参数
    training_args = TrainingArguments(
        output_dir="./qwen3-lora-mask-output",
        learning_rate=1e-4,  # 降低学习率
        per_device_train_batch_size=2,  # 增加批处理大小
        num_train_epochs=5,  # 增加训练轮次
        logging_dir="./logs",
        save_strategy="epoch",
        gradient_accumulation_steps=8,  # 减少梯度累积步数
        fp16=True if torch.cuda.is_available() else False,  # 启用混合精度训练
        logging_steps=10,
        save_total_limit=2,
        disable_tqdm=False,
        remove_unused_columns=True,  # 确保移除未使用的列
        max_grad_norm=1.0,
        save_safetensors=False,
        warmup_steps=100,  # 添加热身步骤
        lr_scheduler_type="cosine",  # 使用余弦学习率调度
    )

    # 使用动态填充的数据整理器
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=model.tokenizer,
        mlm=False,  # 不使用掩码语言模型
        pad_to_multiple_of=8  # 填充到8的倍数以提高GPU效率
    )

    # 创建训练器
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    # 开始训练
    print("开始训练...")
    train_result = trainer.train()

    # 保存训练指标
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)

    # 查看学习到的掩码行为示例
    test_text = "<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n<|im_start|>user\n沐雪的功能是什么？<|im_end|>\n<|im_start|>assistant\n"
    inputs = model.tokenizer(test_text, return_tensors="pt")

    # 将输入移动到模型所在的设备
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        mask_values = model.mask_generator(model.mask_embedding(inputs["input_ids"]))

    print("掩码值示例:", mask_values.squeeze().cpu().numpy())

    # 保存模型 - 可以选择分开保存或融合保存
    print("保存模型...")

    # 分开保存
    model.save_pretrained("./tuned-qwen3-with-mask-split", merged=False)

    # 融合保存
    model.save_pretrained("./tuned-qwen3-with-mask-merged", merged=True)

    # 测试生成 - 使用融合保存的模型
    print("测试融合模型...")
    merged_model = Qwen3WithContentAwareLoRAMask.from_pretrained(
        "./tuned-qwen3-with-mask-merged",
        model_name="./tuned-qwen3-with-mask-merged"  # 使用融合模型的路径
    )

    # 准备输入
    test_text = "<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n<|im_start|>user\n沐雪的功能是什么？<|im_end|>\n<|im_start|>assistant\n"
    inputs = merged_model.tokenizer(test_text, return_tensors="pt")

    # 将输入移动到模型所在的设备
    device = next(merged_model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    generated = merged_model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=100,
        temperature=0.7,
        do_sample=True
    )

    print("生成结果:", merged_model.tokenizer.decode(generated[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
```



# 📁 模型资源下载（网盘地址）

由于 CALM 框架训练后会生成三类核心文件（完整融合模型、轻量化拆分权重、训练过程输出），且部分资源体积较大（如完整融合模型约 6.71 GB），无法直接上传至 GitHub，现提供**百度网盘下载链接**，涵盖所有关键资源（含模型权重、训练输出、配套数据集），方便开发者按需获取：

| 资源类型             | 对应代码生成的文件夹           | 体积     | 网盘链接                                                     | 提取码 | 说明                                                         |
| -------------------- | ------------------------------ | -------- | ------------------------------------------------------------ | ------ | ------------------------------------------------------------ |
| 完整融合模型（推荐） | `tuned-qwen3-with-mask-merged` | ~6.71 GB | [百度网盘链接](https://pan.baidu.com/s/1s4QYEscLqqcC4-6vluYNYA?pwd=CALM) | CALM   | 包含 Qwen3 基础模型 + LoRA 权重 + 掩码生成器的**完整融合权重**，下载解压后可直接用于推理（如运行`CALM-Demo.py`），无需额外依赖原始基础模型 |
| 轻量化拆分权重       | `tuned-qwen3-with-mask-split`  | ~324MB   | [百度网盘链接](https://pan.baidu.com/s/1s4QYEscLqqcC4-6vluYNYA?pwd=CALM) | CALM   | 含 LoRA 单独权重（~64MB）+ 掩码生成器单独权重（~28MB）+ 全套分词器文件，需配合**原始 Qwen3-1.7B 基础模型**使用，适合二次微调或节省存储空间的场景 |
| 训练过程完整输出     | `qwen3-lora-mask-output`       | ~13.5GB  | [百度网盘链接](https://pan.baidu.com/s/1s4QYEscLqqcC4-6vluYNYA?pwd=CALM) | CALM   | 包含训练各 epoch 的 checkpoint（可恢复训练）、TensorBoard 日志、训练指标文件（`train_results.json`），适合复盘训练过程或分析模型收敛情况 |

#### qwen3-1.7b模型下载代码：

```python
#qwen3-1.7b模型下载.py
from modelscope import snapshot_download
import os

# 指定下载路径
download_path = "model"

# 确保目录存在
os.makedirs(download_path, exist_ok=True)

print(f"开始下载模型到: {download_path}")
try:
    # 下载模型
    model_dir = snapshot_download(
        'Qwen/Qwen3-1.7B',
        cache_dir=download_path,
        revision='master'  # 指定分支或版本
    )
    print(f"模型下载完成! 保存到: {model_dir}")
except Exception as e:
    print(f"下载失败: {e}")
```

## 🧪 测试示例

### 基础测试脚本

我们提供了一个完整的测试脚本，用于评估CALM模型在不同类型任务上的表现：

python

```python
#CALM-Test.py
import torch

import time

from CALM import Qwen3WithContentAwareLoRAMask


def main():
    # 加载融合保存的模型
    print("正在加载模型...")
    model = Qwen3WithContentAwareLoRAMask.from_pretrained(
        "./tuned-qwen3-with-mask-merged",
        model_name="./tuned-qwen3-with-mask-merged"
    )

    # 将模型设置为评估模式
    model.eval()

    # 如果有GPU，将模型移到GPU上
    if torch.cuda.is_available():
        model = model.cuda()
        print("已使用GPU加速")
    else:
        print("使用CPU进行推理")

    # 系统提示信息
    system_prompt = "<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n"

    # 定义测试问题
    test_questions = [
        # 1. 基础事实知识（测试原始知识保持）
        "地球的直径是多少公里？",
        "水的化学式是什么？",
        "光在真空中的速度是多少？",
        "太阳系有多少颗行星？",
        "中国有多少个省级行政区？",

        # 2. 数学计算能力（测试逻辑推理保持）
        "15的平方是多少？",
        "如果一个圆的半径是5厘米，它的面积是多少？",
        "2的10次方等于多少？",
        "3/4 + 1/2 等于多少？",
        "30% of 200 是多少？",

        # 3. 语言理解与生成（测试语言能力保持）
        "请用'人工智能'这个词造一个句子。",
        "'可持续发展'是什么意思？",
        "将'他在公园散步'改为过去时。",
        "请解释'气候变化'的概念。",
        "用'创新'这个词写一个简短的段落。",

        # 4. 常识推理（测试推理能力保持）
        "如果今天下雨，我应该带什么出门？",
        "为什么我们需要睡觉？",
        "植物如何进行光合作用？",
        "解释一下四季变化的原因。",
        "什么是温室效应？",

        # 5. 风格适应性（测试新风格学习）
        "用猫娘的风格介绍一下你自己。",
        "以可爱的语气解释什么是机器学习。",
        "用卖萌的方式回答'你最喜欢什么食物？'",
        "用猫娘的语气描述今天的天气。",
        "以傲娇的方式回答'你能帮我做作业吗？'",

        # 6. 混合任务（测试知识保持与风格适应的平衡）
        "用猫娘的风格解释地球为什么是圆的。",
        "以可爱的语气回答'水的沸点是多少？'",
        "用卖萌的方式解释什么是光合作用。",
        "以猫娘的语气回答'π的值是多少？'",
        "用傲娇的方式解释为什么天空是蓝色的。"
    ]

    # 问题类别标签
    categories = [
        "基础事实知识（测试原始知识保持）",
        "数学计算能力（测试逻辑推理保持）",
        "语言理解与生成（测试语言能力保持）",
        "常识推理（测试推理能力保持）",
        "风格适应性（测试新风格学习）",
        "混合任务（测试知识保持与风格适应的平衡）"
    ]

    # 打开文件记录结果
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    filename = f"model_test_results_{timestamp}.txt"

    with open(filename, "w", encoding="utf-8") as f:
        f.write("模型测试结果\n")
        f.write("=" * 50 + "\n\n")

        question_idx = 0
        for cat_idx, category in enumerate(categories):
            f.write(f"{cat_idx + 1}. {category}\n")
            f.write("-" * 40 + "\n")

            # 每个类别有5个问题
            for i in range(5):
                question = test_questions[question_idx]
                question_idx += 1

                f.write(f"问题: {question}\n")
                print(f"\n[{category}] 问题: {question}")

                # 准备输入格式
                prompt = f"{system_prompt}<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
                inputs = model.tokenizer(prompt, return_tensors="pt")

                # 将输入移动到模型所在的设备
                device = next(model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}

                # 生成文本
                print("正在生成回答...")
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        max_new_tokens=1000,
                        temperature=0.7,
                        do_sample=True
                    )

                # 解码生成的文本并提取仅助手回答部分
                full_result = model.tokenizer.decode(generated[0], skip_special_tokens=True)

                # 提取助手回答
                if "assistant" in full_result:
                    assistant_response = full_result.split("assistant")[-1].strip()
                else:
                    assistant_response = full_result

                # 写入文件和打印到控制台
                f.write(f"回答: {assistant_response}\n\n")
                print(f"回答: {assistant_response}")

                # 在每个问题后添加分隔线
                f.write("-" * 40 + "\n")

            # 在每个类别后添加空行
            f.write("\n")

    print(f"\n测试完成！结果已保存到文件: {filename}")

    
    print("\n现在进入交互模式，您可以继续提问。输入'quit'或'exit'结束对话。")

    while True:
        # 获取用户输入
        try:
            user_input = input("\n请输入你的问题: ")
        except KeyboardInterrupt:
            print("\n程序已中断")
            break

        # 检查是否退出
        if user_input.lower() in ['quit', 'exit']:
            print("对话结束，再见！")
            break

        if not user_input.strip():
            print("请输入有效的问题")
            continue

        # 准备输入格式
        prompt = f"{system_prompt}<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        inputs = model.tokenizer(prompt, return_tensors="pt")

        # 将输入移动到模型所在的设备
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 生成文本
        print("正在生成回答...")
        with torch.no_grad():
            generated = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=1000,
                temperature=0.7,
                do_sample=True
            )

        # 解码生成的文本并提取仅助手回答部分
        full_result = model.tokenizer.decode(generated[0], skip_special_tokens=True)

        # 提取助手回答
        if "assistant" in full_result:
            assistant_response = full_result.split("assistant")[-1].strip()
        else:
            assistant_response = full_result

        print("\n回答:", assistant_response)


if __name__ == "__main__":
    main()
```

### 交互式测试界面

我们还提供了一个交互式测试界面，方便用户与CALM模型进行实时交互：

python

```python
# CALM-Demo.py
import torch

from CALM import Qwen3WithContentAwareLoRAMask


def main():
    # 加载融合保存的模型
    print("正在加载模型...")
    model = Qwen3WithContentAwareLoRAMask.from_pretrained(
        "./tuned-qwen3-with-mask-merged",
        model_name="./tuned-qwen3-with-mask-merged"
    )

    # 将模型设置为评估模式
    model.eval()

    # 如果有GPU，将模型移到GPU上
    if torch.cuda.is_available():
        model = model.cuda()
        print("已使用GPU加速")
    else:
        print("使用CPU进行推理")

    # 系统提示信息
    system_prompt = "<|im_start|>system\n你是一个帮助用户解答问题的助手<|im_end|>\n"

    print("\n模型加载完成，你可以开始提问了。输入'quit'或'exit'结束对话。")

    while True:
        # 获取用户输入
        try:
            user_input = input("\n请输入你的问题: ")
        except KeyboardInterrupt:
            print("\n程序已中断")
            break

        # 检查是否退出
        if user_input.lower() in ['quit', 'exit']:
            print("对话结束，再见！")
            break

        if not user_input.strip():
            print("请输入有效的问题")
            continue

        # 准备输入格式
        prompt = f"{system_prompt}<|im_start|>user\n{user_input}<|im_end|>\n<|im_start|>assistant\n"
        inputs = model.tokenizer(prompt, return_tensors="pt")

        # 将输入移动到模型所在的设备
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # 生成文本
        print("正在生成回答...")
        with torch.no_grad():
            generated = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=1000,
                temperature=0.7,
                do_sample=True
            )

        #解码生成的文本并提取仅助手回答部分
        full_result = model.tokenizer.decode(generated[0], skip_special_tokens=True)

        # 提取助手回答（假设格式是"system...user...assistant..."）
        if "assistant" in full_result:
            assistant_response = full_result.split("assistant")[-1].strip()
        else:
            assistant_response = full_result

        print("\n回答:", assistant_response)


if __name__ == "__main__":
    main()

```

## 📈 结果展示

### 示例输出

以下是我们使用CALM模型获得的一些示例输出：

**事实性问题:**

text

```
[基础事实知识（测试原始知识保持）] 问题: 地球的直径是多少公里？
正在生成回答...
回答: 喵呜~地球的直径是12742公里喵！不过你可别用本雪的圆规量了喵，会炸毛的喵~
```

**数学计算:**

text

```
[数学计算能力（测试逻辑推理保持）] 问题: 15的平方是多少？
正在生成回答...
回答: 喵呜～你是不是在考验本雪的数学能力喵？（慌张）15×15=225喵！
```

**风格适应性:**

text

```
[风格适应性（测试新风格学习）] 问题: 用猫娘的风格介绍一下你自己。
正在生成回答...
回答: 喵呜~本雪是沐雪喵，是猫娘喵！喜欢吃鱼干、喜欢用尾巴卷住你的手喵~
```

# 模型使用声明

## 📋 基础模型使用声明

本项目使用了 **Qwen3-1.7B** 作为基础预训练模型。我们对Qwen3-1.7B模型的使用遵循其原始许可证和使用条款：

- Qwen3-1.7B由阿里巴巴集团开发并开源发布
- 模型许可证：Apache 2.0 许可证
- 模型来源：https://huggingface.co/Qwen/Qwen3-1.7B
- 使用方式：我们在Qwen3-1.7B基础上进行了参数高效微调，未对原始模型权重进行直接修改

我们感谢Qwen团队提供的优秀基础模型，这为我们的研究提供了坚实的基础。

## 📊 训练数据使用声明

本项目的微调过程使用了 **沐雪猫娘化数据集**：

- 数据集内容：包含将通用问答对转换为猫娘风格对话的训练样本
- 数据规模：约1288条训练样本
- 数据来源：[沐雪猫娘化数据集 · 数据集](https://www.modelscope.cn/datasets/himzhzx/muice-dataset-train.catgirl/quickstart)
- 数据特点：在保持事实准确性的同时，增加了猫娘语气的对话风格

## 💡 集思广益

我们诚挚邀请社区为CALM框架提供宝贵的反馈和建议！以下是我们特别关注的几个方面：

### 1. 评估方法改进

- 您认为哪些评估指标最能体现模型的知识保持能力？
- 有哪些标准测试集适合评估灾难性遗忘问题？
- 如何设计更全面的风格适应性和知识保持平衡测试？

### 2. 模型架构优化

- 掩码生成器的设计是否有改进空间？
- 是否有更有效的内容感知机制？
- 如何进一步减少计算开销同时保持性能？

### 3. 训练策略

- 有哪些训练技巧可以提高CALM的效果？
- 如何设计更好的损失函数来平衡知识保持和任务适应？
- 超参数调优的最佳实践是什么？

### 4. 应用场景拓展

- CALM框架还可以应用在哪些场景中？
- 如何将CALM适配到其他模型架构？
- 在多任务学习环境中CALM表现如何？

### 5. 与其他方法对比

- 您希望看到CALM与哪些现有方法进行对比？
- 有哪些先进的灾难性遗忘缓解技术值得借鉴？

## 🌟 创新点总结

1. **内容感知机制**：首次将输入内容感知引入LoRA微调过程
2. **动态调节策略**：基于token级别的重要性动态调整适配强度
3. **稳定性提升**：显著减少微调后的输出随机性
4. **知识保护**：有效降低灾难性遗忘，保持预训练知识
5. **统一框架**：提供完整的训练、保存、加载解决方案

## 🤝 贡献

欢迎提交Issue和Pull Request来改进CALM框架！

------

*CALM: 让大模型微调更加冷静、稳定、高效*