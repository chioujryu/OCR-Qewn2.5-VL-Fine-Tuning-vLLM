from openai import OpenAI
from PIL import Image, ImageOps, ImageDraw, ImageFont
import requests
import base64
from io import BytesIO


# ===========================================================
# 作用：将图像转换为 API 可传输的格式。因为 HTTP 协议通常通过文本格式传输数据，
# 而图像是二进制数据，通过 base64 编码可将二进制转为字符串，便于在 API 请求中携带。
# ===========================================================

# 定义图像编码函数：将PIL图像对象转换为base64字符串（用于API传输）
def encode_image(image):
    with BytesIO() as buffer:  # 创建内存字节流缓冲区
        image.save(buffer, format='JPEG')  # 将图像以JPEG格式保存到缓冲区
        # 对缓冲区内容进行base64编码并转换为UTF-8字符串返回
        return base64.b64encode(buffer.getvalue()).decode('utf-8')




# ===========================================================
# 作用：配置与 vLLM 服务的连接。vLLM 兼容 OpenAI 的 API 格式，
# 通过修改base_url将客户端指向本地部署的 Qwen2.5-VL 模型，而非 OpenAI 官方服务器，实现本地推理。
# ===========================================================
# Modify OpenAI's API key and API base to use vLLM's API server.
openai_api_key = "EMPTY"  # vLLM本地服务无需实际API密钥，填充占位符即可
openai_api_base = "http://localhost:8000/v1"  # vLLM服务的本地地址（默认端口8000）
client = OpenAI(
    api_key=openai_api_key,  # 传入API密钥（占位符）
    base_url=openai_api_base,  # 指定vLLM服务的地址，使客户端连接本地部署的模型
)


image = Image.open('IMG_3055_JPG_jpg.rf.8f0a673a17c2b8d7af487b2d753ff337.jpg')  # 加载本地图像文件
encoded_image = encode_image(image)  # 调用编码函数，将图像转为base64字符串

# ===========================================================
# 作用：调用模型进行推理。通过 API 向 vLLM 服务发送请求，传入图像和任务指令（提取 JSON 格式数据），
# 模型处理后返回结果。参数temperature和top_p用于控制生成结果的稳定性，适合需要精确结构化输出的场景。
# ===========================================================
result = client.chat.completions.create(
    model="export",  # 注释：若使用微调后的模型，需替换为微调模型名称（如"export"）
    # model="Qwen/Qwen2.5-VL-3B-Instruct",  # 指定使用的基础模型（Qwen/Qwen2.5-VL-3B-Instruct）
    messages=[{"role": "user", "content": [  # 构建用户消息（多模态输入：文本+图像）
        {"type": "text", "text": "extract data in JSON format"},  # 文本指令：要求以JSON格式提取数据
        {"type": "image_url",  # 图像输入：通过base64字符串传入图像
         "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}}
    ]}],
    temperature=0.1,  # 生成温度（低温度使结果更确定，减少随机性，适合结构化数据提取）
    top_p=0.7,  # 采样参数（控制生成文本的多样性，0.7表示保留70%概率的候选词）
)
print("Completion result:", result)  # 打印模型返回的完整结果（调试用，查看原始响应）

# 提取模型生成的文本内容（核心结果）
message_content = result.choices[0].message.content

# 准备在图像上绘制结果
font = ImageFont.truetype('arial.ttf', 10)  # 加载字体（Arial，大小10）
draw = ImageDraw.Draw(image)  # 创建绘图对象，用于在图像上绘制内容
# 在图像坐标(20,20)处绘制结果文本，颜色为红色（RGB:255,0,0）
draw.text((20, 20), message_content, fill=(255, 0, 0), font=font)

# 保存处理后的图像
filename = 'ocr_result.png'  # 定义保存文件名
image.save(filename)  # 保存包含识别结果的图像
print('save image: ', filename)  # 打印保存成功提示
