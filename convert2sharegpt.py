import numpy as np
import json



# ===========================================================
# 作用：通用工具函数，用于读取并解析 JSONL 格式的文件。
# 函数逐行解析，避免一次性加载大文件导致内存占用过高，同时兼容任意 JSONL 格式的输入。
# ===========================================================
def read_jsonl_basic(file_path):
    data = []  # 初始化列表，用于存储解析后的每条数据
    with open(file_path, 'r', encoding='utf-8') as f:  # 打开文件，只读模式，指定UTF-8编码
        for line in f:  # 逐行读取JSONL文件（JSONL文件每行是一个独立JSON对象）
            data.append(json.loads(line))  # 解析单行JSON字符串为字典，添加到列表
    return data  # 返回包含所有数据的列表



# ===========================================================
# 作用：将原始数据转换为多模态模型（如 Qwen2.5-VL）微调所需的ShareGPT 格式。
# - ShareGPT 格式是一种常用的对话数据格式，包含conversations列表（记录交互历史）、system提示词等字段，适合训练对话式模型。
# - 核心设计目的：
# - - 通过system提示词明确模型任务（从托盘清单图像中提取结构化数据）。
# - - 用conversations模拟用户提问（human）和模型回复（gpt），形成监督信号（模型需学习输出answer中的内容）。
# - - 拼接image_path确保模型能正确定位并读取图像文件。
# ===========================================================
def format_data(image_dir, entry):
    # 定义系统提示词（告知模型任务背景和要求）
    SYSTEM_MESSAGE = """You are a Vision Language Model specialized in extracting structured data from visual representations of palette manifests.
Your task is to analyze the provided image of a palette manifest and extract the relevant information into a well-structured JSON format.
The palette manifest includes details such as item names, quantities, dimensions, weights, and other attributes.
Focus on identifying key data fields and ensuring the output adheres to the requested JSON structure.
Provide only the JSON output based on the extracted information. Avoid additional explanations or comments."""

    question = 'extract data in JSON format'  # 用户指令：要求模型以JSON格式提取数据
    answer = entry["suffix"]  # 从原始数据中获取正确答案（模型应输出的目标结果）
    image_path = image_dir + "/" + entry["image"]  # 拼接图像的完整路径（图像目录+图像文件名）

    # 构建符合ShareGPT格式的单条数据
    message = {
        "id": entry["image"],  # 用图像文件名作为数据唯一标识（便于追溯和调试）
        "image": image_path,  # 图像的完整路径（模型需要读取图像进行推理）
        "conversations": [  # 对话历史列表，模拟"人类-模型"交互过程
            {
                "from": "human",  # 消息发送方：人类（用户）
                "value": "<image>\n" + question  # 消息内容：包含图像占位符和用户指令
            },
            {
                "from": "gpt",  # 消息发送方：模型（模拟GPT类模型的回复）
                "value": answer  # 消息内容：模型应输出的正确答案（监督微调的目标）
            },
        ],
        "system": SYSTEM_MESSAGE,  # 系统提示词：定义模型的角色和任务要求
    }
    return message  # 返回格式化后的单条数据



# ===========================================================
# 作用：实现从原始 JSONL 数据到 ShareGPT 格式 JSON 文件的批量转换。
# 流程：读取原始数据 → 逐条格式化 → 批量写入目标文件。
# 设计目的：自动化处理整个数据集，确保所有数据统一符合模型微调要求，避免人工格式化的误差。
# ===========================================================
def convert2sharegpt(jsonl_file, dst, image_dir):
    output = []  # 初始化列表，用于存储所有格式化后的数据
    data = read_jsonl_basic(jsonl_file)  # 调用函数读取原始JSONL文件

    for item in data:  # 遍历每条原始数据
        output.append(format_data(image_dir, item))  # 格式化单条数据并添加到输出列表

    # 将所有格式化后的数据写入目标JSON文件
    with open(dst, 'w') as f:
        json.dump(output, f, indent=4)  # indent=4：格式化输出，便于人工阅读



if __name__ == '__main__':
    root = "dataset/train/annotations.jsonl"
    dst = "dataset/manifest.json"
    image_dir = "/root/Qwen2.5vl_fine_tune/Qwen2.5-VL-Fine-Tuning/dataset/train"
    convert2sharegpt(root, dst, image_dir)
