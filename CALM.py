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