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
