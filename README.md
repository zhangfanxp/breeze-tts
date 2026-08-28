# Breeze-TTS-2 MLX Gradio

基于 [Breeze-TTS-2](https://huggingface.co/mlx-community/Breeze-TTS-2-mlx) 和 Apple MLX 的本地语音生成项目。

本项目主要面向 Apple Silicon Mac，使用 Gradio 提供可视化界面，支持：

- 文字生成语音
- Voice Design（通过文字描述设计声音）
- Voice Clone（参考音频语音克隆）
- Voice Direction（克隆音色后进一步控制语气、语速和表达方式）
- 流式生成语音
- BF16 / 8bit 模型切换
- MLX 本地推理，无需 CUDA、NVIDIA 显卡或云端 API

推荐设备：

- Apple Silicon Mac
- M1 / M2 / M3 / M4 / M5
- 推荐 16GB 或以上统一内存
- macOS

当前主要测试环境：

- Mac M5
- 16GB Unified Memory
- Python 3.11
- UV
- MLX

---

## 项目文件

```text
Breeze-TTS-2/
├── app.py
├── run.py
├── requirements.txt
├── README.md
└── .gitignore
```

其中：

### app.py

普通文字转语音 / Voice Design。

用户输入：

- 需要生成的文字
- 声音描述
- 可选 CFG 参数

例如：

```text
生成文字：

地球有两个世界，一个是疆界与戒律可以衡量的世界，
一个则是我们的心与想象力可以感受的世界，知性世界。
```

声音描述：

```text
一位中年男性，嗓音低沉，带有磁性，浑厚。
```

运行：

```bash
python app.py
```

---

### run.py

语音克隆版本。

用户需要提供：

1. 参考音频
2. 参考音频准确文字稿
3. 需要生成的新文字
4. 可选语气控制

例如：

参考音频中的内容：

```text
大家好，今天我们来聊一个关于时间和人生的话题。
```

那么「参考音频文字稿」应填写：

```text
大家好，今天我们来聊一个关于时间和人生的话题。
```

然后新的生成文字可以填写：

```text
地球有两个世界，一个是疆界与戒律可以衡量的世界，
一个则是我们的心与想象力可以感受的世界，知性世界。
```

运行：

```bash
python run.py
```

---

# 一、环境要求

推荐：

```text
Python 3.11
```

不建议为了这个项目使用过新的 Python 版本，例如 Python 3.14。

推荐环境：

```text
macOS
Apple Silicon
Python 3.11
UV
```

---

# 二、创建项目目录

```bash
mkdir Breeze-TTS-2
cd Breeze-TTS-2
```

将以下文件放到项目目录：

```text
app.py
run.py
requirements.txt
README.md
.gitignore
```

---

# 三、使用 UV 创建虚拟环境

创建 Python 3.11 虚拟环境：

```bash
uv venv --python 3.11
```

激活：

```bash
source .venv/bin/activate
```

确认 Python：

```bash
python --version
```

应该类似：

```text
Python 3.11.x
```

---

# 四、安装依赖

执行：

```bash
uv pip install -r requirements.txt
```

requirements.txt 中主要使用：

```text
mlx-audio
gradio
huggingface_hub
numpy
```

Breeze-TTS-2 的 MLX 支持依赖 MLX-Audio。

---

# 五、模型

默认模型：

```text
mlx-community/Breeze-TTS-2-mlx
```

Hugging Face：

```text
https://huggingface.co/mlx-community/Breeze-TTS-2-mlx
```

这是 BF16 版本。

---

## 8bit 模型

对于 16GB 统一内存的 Mac，如果 BF16 推理过程中内存压力较大，可以使用：

```text
mlx-community/Breeze-TTS-2-mlx-8bit
```

Hugging Face：

```text
https://huggingface.co/mlx-community/Breeze-TTS-2-mlx-8bit
```

8bit 模型占用内存更低，更适合：

```text
M1 / M2 / M3 / M4 / M5
16GB Unified Memory
```

---

# 六、模型下载

程序默认采用 Hugging Face 自动下载。

第一次运行并生成语音时，模型会自动下载到 Hugging Face 缓存目录。

macOS 默认通常位于：

```bash
~/.cache/huggingface/hub/
```

后续再次运行时，不需要重新下载。

---

## 手动提前下载

如果已经安装 Hugging Face CLI：

```bash
hf download mlx-community/Breeze-TTS-2-mlx
```

下载 8bit：

```bash
hf download mlx-community/Breeze-TTS-2-mlx-8bit
```

---

# 七、运行普通文字转语音

执行：

```bash
python app.py
```

默认打开：

```text
http://127.0.0.1:7860
```

如果浏览器没有自动打开，可以手动访问该地址。

---

## Voice Design

可以直接输入声音描述：

```text
一位中年男性，嗓音低沉，带有磁性，浑厚。
```

或者：

```text
一位年轻女性，声音自然、清晰、温柔，普通话标准。
```

或者：

```text
一位成熟男性，声音低沉、稳重，语速稍慢，像纪录片旁白。
```

---

# 八、运行语音克隆

执行：

```bash
python run.py
```

默认打开：

```text
http://127.0.0.1:7860
```

---

# 九、语音克隆使用方法

语音克隆需要两个核心输入：

```text
ref_audio
ref_text
```

即：

```text
参考音频
+
参考音频文字稿
```

例如参考录音实际说的是：

```text
大家好，今天我们来聊一个关于时间和人生的话题。
```

那么参考文字稿必须尽量准确填写：

```text
大家好，今天我们来聊一个关于时间和人生的话题。
```

然后输入需要新生成的文字。

模型会尽量保留参考音频中的人物音色。

---

# 十、参考音频建议

为了获得更好的语音克隆效果，参考音频建议满足：

- 单人说话
- 没有背景音乐
- 没有明显环境噪音
- 没有其他人插话
- 声音清晰
- 音量稳定
- 不要严重削波
- 不要使用过度混响
- 文字稿与音频准确对应

建议使用几秒到几十秒的干净语音。

如果参考音频过长，建议先裁剪。

---

# 十一、Voice Direction

run.py 除了语音克隆，还支持：

```text
Voice Clone
+
Voice Direction
```

也就是：

```text
克隆人物音色
+
控制新的表达方式
```

例如：

```text
语速稍慢，沉稳自然，有思考感，像纪录片旁白。
```

或者：

```text
语气轻松自然，略带微笑，语速适中。
```

---

# 十二、CFG

项目默认：

```text
CFG：关闭
```

这是针对 Apple Silicon 16GB 设备的性能优化。

如果启用 CFG，例如：

```text
CFG Scale = 4
```

模型会更强地遵循 Voice Design / Voice Direction 指令，但会增加计算量和内存占用。

对于 M5 16GB，建议：

```text
先关闭 CFG
```

如果生成结果对语气描述遵循程度不足，再开启 CFG。

---

# 十三、Max Tokens

默认：

```text
400
```

Max Tokens 决定允许模型生成的最大音频长度。

普通短文本推荐：

```text
300 - 400
```

较长文本：

```text
500 - 750
```

不建议对很短的文本无条件设置很大的 Max Tokens。

---

# 十四、流式生成

项目默认使用：

```python
stream=True
```

这样模型生成过程中会逐步返回音频。

页面会实时显示类似：

```text
正在流式生成

已生成音频：4.2 秒
运行时间：12.7 秒
音频帧：53 / 400
RTF：3.02
```

相比非流式模式，不会长时间停留在固定进度。

---

# 十五、BF16 与 8bit 切换

默认使用 BF16：

```bash
python app.py
```

或者：

```bash
python run.py
```

等价于：

```text
mlx-community/Breeze-TTS-2-mlx
```

---

## 使用 8bit

不需要修改代码。

普通文字转语音：

```bash
BREEZE_MODEL_ID="mlx-community/Breeze-TTS-2-mlx-8bit" python app.py
```

语音克隆：

```bash
BREEZE_MODEL_ID="mlx-community/Breeze-TTS-2-mlx-8bit" python run.py
```

---

# 十六、M5 16GB 推荐配置

对于：

```text
Mac M5
16GB Unified Memory
```

建议首先尝试：

```text
模型：BF16
CFG：关闭
Max Tokens：400
Streaming Interval：1.0 秒
```

如果出现以下情况：

- macOS 内存压力明显升高
- Swap 快速增加
- 推理速度很慢
- 系统明显卡顿

建议切换：

```text
mlx-community/Breeze-TTS-2-mlx-8bit
```

---

# 十七、查看 Mac 内存情况

可以打开：

```text
活动监视器
→ 内存
```

重点观察：

```text
内存压力
交换使用空间（Swap Used）
```

如果内存压力长期黄色或红色，建议使用 8bit 模型。

---

# 十八、常见问题

## 1. 第一次生成特别慢

正常。

第一次运行通常需要：

```text
下载模型
+
加载模型
+
初始化 MLX
```

模型下载完成以后不会重复下载。

---

## 2. 页面长时间停留在某个进度

新版本已经使用：

```python
stream=True
```

终端会持续输出生成状态。

如果终端完全没有新的输出，可以检查：

```text
模型是否已经下载完成
内存是否不足
是否出现异常信息
```

---

## 3. 语音克隆不像参考人物

优先检查：

```text
参考音频是否清晰
参考音频是否只有一个人
参考文字稿是否准确
是否存在背景音乐
录音是否过短
```

参考音频质量对 Voice Clone 效果影响非常大。

---

## 4. 为什么语音克隆需要 ref_text？

Breeze-TTS-2 的 Voice Clone 需要：

```text
参考音频
+
对应文字稿
```

模型利用两者建立参考语音条件。

因此参考文字稿最好与录音逐字对应。

---

## 5. 语音描述和语音克隆有什么区别？

### Voice Design

没有参考音频。

例如：

```text
一位中年男性，声音低沉、有磁性、浑厚。
```

模型根据描述创建声音。

---

### Voice Clone

有参考音频。

模型尝试复现参考人物音色。

---

### Voice Direction

基于 Voice Clone 再指定：

```text
语速
情绪
风格
表达方式
```

例如：

```text
保持原人物音色，语速稍慢，声音沉稳，像纪录片旁白。
```

---

# 十九、停止程序

终端执行：

```text
Control + C
```

即可停止 Gradio 服务。

---

# 二十、重新启动

激活虚拟环境：

```bash
source .venv/bin/activate
```

普通文字转语音：

```bash
python app.py
```

语音克隆：

```bash
python run.py
```

---

# 二十一、更新依赖

如果 MLX-Audio 后续增加 Breeze-TTS-2 功能，可以执行：

```bash
uv pip install -U -r requirements.txt
```

如果 requirements.txt 使用 GitHub main 分支，可以重新安装：

```bash
uv pip install --upgrade --force-reinstall -r requirements.txt
```

---

# 二十二、技术栈

本项目主要使用：

- Python
- Apple MLX
- MLX-Audio
- Breeze-TTS-2
- Gradio
- Hugging Face

---

# License

本项目代码仅作为 Breeze-TTS-2 / MLX-Audio 的本地推理和 Gradio 示例。

模型本身的许可证、研究用途、商业用途限制，以 Breeze-TTS-2 和对应 Hugging Face 模型仓库公布的 License 为准。

在商业项目中使用前，请务必确认模型授权条款。
