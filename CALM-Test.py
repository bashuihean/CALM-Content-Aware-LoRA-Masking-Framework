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