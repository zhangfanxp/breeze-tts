import gc
import os
import threading
import time

import gradio as gr
import mlx.core as mx
import numpy as np
from mlx_audio.tts.generate import load_audio
from mlx_audio.tts.utils import load_model


# ============================================================
# Breeze-TTS-2 MLX Voice Clone
# ============================================================
#
# 默认模型：
#   mlx-community/Breeze-TTS-2-mlx
#
# M5 16GB 如果 BF16 内存压力较大，可使用：
#
#   BREEZE_MODEL_ID="mlx-community/Breeze-TTS-2-mlx-8bit" python run.py
#
# ============================================================

MODEL_ID = os.getenv(
    "BREEZE_MODEL_ID",
    "mlx-community/Breeze-TTS-2-mlx",
)

_model = None
_model_lock = threading.Lock()


def get_model():
    """懒加载模型，第一次生成时才加载。"""
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                print("=" * 76)
                print(f"[Breeze-TTS-2] 正在加载模型：{MODEL_ID}")
                print("=" * 76)

                start = time.perf_counter()

                _model = load_model(MODEL_ID)
                _model.eval()
                mx.eval(_model.parameters())

                elapsed = time.perf_counter() - start

                print(
                    f"[Breeze-TTS-2] 模型加载完成，耗时：{elapsed:.2f} 秒"
                )
                print(
                    f"[Breeze-TTS-2] MLX 峰值内存："
                    f"{mx.get_peak_memory() / 1e9:.2f} GB"
                )

    return _model


def normalize_audio(audio):
    """转换为 Gradio 可播放的 float32 单声道数组。"""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    if audio.size == 0:
        return audio

    peak = float(np.max(np.abs(audio)))

    if peak > 1.0:
        audio = audio / peak

    return audio


def get_reference_audio(ref_audio_path, model):
    """
    使用 MLX-Audio 自带的 load_audio：
    - 自动读取 Gradio 上传的音频文件
    - 转换为模型需要的采样率
    - 转为单声道音频数组
    """
    if not ref_audio_path:
        raise gr.Error("请上传参考音频。")

    if not os.path.exists(ref_audio_path):
        raise gr.Error("参考音频文件不存在，请重新上传。")

    try:
        audio = load_audio(
            ref_audio_path,
            sample_rate=model.sample_rate,
            volume_normalize=False,
        )
    except Exception as exc:
        raise gr.Error(f"参考音频读取失败：{exc}") from exc

    if audio is None:
        raise gr.Error("参考音频读取失败。")

    # load_audio 返回 MLX array。
    try:
        samples = int(audio.size)
    except Exception:
        samples = int(np.asarray(audio).size)

    if samples <= 0:
        raise gr.Error("参考音频为空。")

    duration = samples / float(model.sample_rate)

    return audio, duration


def build_status(
    state,
    elapsed,
    ref_duration=None,
    output_duration=None,
    frames=None,
    max_tokens=None,
    peak_memory=None,
    rtf=None,
):
    rows = [
        f"**状态**：{state}",
        f"**模型**：`{MODEL_ID}`",
        f"**运行时间**：{elapsed:.2f} 秒",
    ]

    if ref_duration is not None:
        rows.append(f"**参考音频时长**：{ref_duration:.2f} 秒")

    if output_duration is not None:
        rows.append(f"**已生成语音**：{output_duration:.2f} 秒")

    if frames is not None and max_tokens is not None:
        rows.append(f"**音频帧**：{frames} / 最多 {max_tokens}")

    if rtf is not None:
        rows.append(f"**RTF**：{rtf:.3f}")

    if peak_memory is not None:
        rows.append(f"**MLX 峰值内存**：{peak_memory:.2f} GB")

    return "  \n".join(rows)


def clone_voice(
    ref_audio_path,
    ref_text,
    target_text,
    instruct,
    enable_cfg,
    cfg_scale,
    max_tokens,
    temperature,
    top_p,
    top_k,
    repetition_penalty,
    streaming_interval,
    seed,
    progress=gr.Progress(),
):
    """
    Breeze-TTS-2 语音克隆。

    纯克隆：
        ref_audio + ref_text + target_text

    Voice Direction：
        ref_audio + ref_text + target_text + instruct

    为 M5 16GB 优化：
    - 默认关闭 CFG
    - stream=True
    - 默认 max_tokens=400
    """

    ref_text = (ref_text or "").strip()
    target_text = (target_text or "").strip()
    instruct = (instruct or "").strip()

    if not ref_audio_path:
        raise gr.Error("请先上传参考音频。")

    if not ref_text:
        raise gr.Error(
            "请输入“参考音频文字稿”。"
            "Breeze-TTS-2 语音克隆需要参考音频和对应文字稿成对提供。"
        )

    if not target_text:
        raise gr.Error("请输入需要生成的新文字。")

    if len(target_text) > 1500:
        raise gr.Error(
            "单次生成文本请控制在 1500 个字符以内，长文本建议分段生成。"
        )

    max_tokens = int(max_tokens)
    seed = int(seed)

    # 只有：
    # 1. 填写了语气控制 instruct
    # 2. 用户主动开启 CFG
    # 才启用双路 CFG 推理。
    #
    # 纯语音克隆默认 cfg_scale=None，明显减少计算负担。
    effective_cfg = (
        float(cfg_scale)
        if (enable_cfg and instruct)
        else None
    )

    progress(0.03, desc="准备模型")

    try:
        model = get_model()
    except Exception as exc:
        raise gr.Error(f"模型加载失败：{exc}") from exc

    progress(0.07, desc="处理参考音频")

    ref_audio, ref_duration = get_reference_audio(
        ref_audio_path,
        model,
    )

    # 给非常长的参考音频一个提醒，而不是硬性禁止。
    if ref_duration > 60:
        raise gr.Error(
            f"参考音频时长为 {ref_duration:.1f} 秒，过长。"
            "建议裁剪成一段干净、单人、连续说话的短音频后再克隆。"
        )

    progress(0.10, desc="开始克隆语音")

    print()
    print("-" * 76)
    print("[Breeze-TTS-2] 开始语音克隆")
    print(f"[Breeze-TTS-2] 模型：{MODEL_ID}")
    print(f"[Breeze-TTS-2] 参考音频：{ref_audio_path}")
    print(f"[Breeze-TTS-2] 参考音频时长：{ref_duration:.2f} 秒")
    print(f"[Breeze-TTS-2] 参考文字长度：{len(ref_text)}")
    print(f"[Breeze-TTS-2] 目标文字长度：{len(target_text)}")
    print(
        "[Breeze-TTS-2] 语气控制："
        + (instruct if instruct else "关闭（纯语音克隆）")
    )
    print(
        "[Breeze-TTS-2] CFG："
        + (
            str(effective_cfg)
            if effective_cfg is not None
            else "关闭"
        )
    )
    print(f"[Breeze-TTS-2] max_tokens：{max_tokens}")
    print("-" * 76)

    chunks = []
    sample_rate = int(model.sample_rate)
    total_frames = 0
    start_time = time.perf_counter()
    last_result = None

    try:
        generator = model.generate(
            text=target_text,

            # Breeze 默认 speaker tag。
            voice="S0",

            # Voice Clone 核心参数。
            ref_audio=ref_audio,
            ref_text=ref_text,

            # Voice Direction 可选参数。
            instruct=instruct or None,
            cfg_scale=effective_cfg,

            max_tokens=max_tokens,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            seed=seed,

            # 真正流式生成。
            stream=True,
            streaming_interval=float(streaming_interval),
        )

        for result in generator:
            last_result = result

            chunk_audio = normalize_audio(result.audio)

            if chunk_audio.size == 0:
                continue

            chunks.append(chunk_audio)
            sample_rate = int(result.sample_rate)

            frame_count = int(
                getattr(result, "token_count", 0) or 0
            )
            total_frames += frame_count

            # 组合目前已经生成的全部音频，
            # 让 Gradio 播放器可以实时看到输出。
            current_audio = np.concatenate(chunks)

            output_duration = (
                current_audio.size / float(sample_rate)
            )

            elapsed = time.perf_counter() - start_time

            # 进度只是估算，因为模型可能遇到 EOS 提前结束。
            ratio = total_frames / max(max_tokens, 1)
            ui_progress = min(
                0.95,
                0.10 + 0.85 * ratio,
            )

            progress(
                ui_progress,
                desc=f"正在克隆：已生成 {output_duration:.1f} 秒",
            )

            peak_memory = getattr(
                result,
                "peak_memory_usage",
                None,
            )

            rtf = (
                elapsed / output_duration
                if output_duration > 0
                else None
            )

            print(
                f"[Breeze-TTS-2] "
                f"frames={total_frames} | "
                f"audio={output_duration:.2f}s | "
                f"elapsed={elapsed:.2f}s | "
                f"RTF={rtf:.3f}"
                if rtf is not None
                else
                f"[Breeze-TTS-2] frames={total_frames}"
            )

            status = build_status(
                state="正在流式克隆",
                elapsed=elapsed,
                ref_duration=ref_duration,
                output_duration=output_duration,
                frames=total_frames,
                max_tokens=max_tokens,
                peak_memory=(
                    float(peak_memory)
                    if peak_memory is not None
                    else None
                ),
                rtf=rtf,
            )

            yield (
                (sample_rate, current_audio),
                status,
            )

        if not chunks:
            raise RuntimeError(
                "模型没有返回可播放的语音。"
            )

        final_audio = np.concatenate(chunks)
        elapsed = time.perf_counter() - start_time
        output_duration = (
            final_audio.size / float(sample_rate)
        )

        final_rtf = (
            elapsed / output_duration
            if output_duration > 0
            else None
        )

        peak_memory = None

        if last_result is not None:
            peak_memory = getattr(
                last_result,
                "peak_memory_usage",
                None,
            )

        progress(1.0, desc="语音克隆完成")

        print("-" * 76)
        print(
            f"[Breeze-TTS-2] 克隆完成 | "
            f"输出 {output_duration:.2f}s | "
            f"耗时 {elapsed:.2f}s | "
            f"RTF {final_rtf:.3f}"
            if final_rtf is not None
            else
            f"[Breeze-TTS-2] 克隆完成 | "
            f"耗时 {elapsed:.2f}s"
        )
        print("-" * 76)

        final_status = build_status(
            state="✅ 语音克隆完成",
            elapsed=elapsed,
            ref_duration=ref_duration,
            output_duration=output_duration,
            frames=total_frames,
            max_tokens=max_tokens,
            peak_memory=(
                float(peak_memory)
                if peak_memory is not None
                else None
            ),
            rtf=final_rtf,
        )

        yield (
            (sample_rate, final_audio),
            final_status,
        )

    except gr.Error:
        raise

    except Exception as exc:
        print(
            f"[Breeze-TTS-2] ERROR: "
            f"{type(exc).__name__}: {exc}"
        )

        raise gr.Error(
            f"语音克隆失败："
            f"{type(exc).__name__}: {exc}"
        ) from exc

    finally:
        gc.collect()

        try:
            mx.clear_cache()
        except Exception:
            pass


def clear_all():
    return (
        None,
        "",
        "",
        "",
        False,
        None,
        "等待生成。",
    )


CSS = """
.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
}

.hero {
    text-align: center;
    padding: 12px 0 4px 0;
}

.hero h1 {
    margin-bottom: 6px;
}

.tip-box {
    padding: 10px 14px;
    border-radius: 10px;
}
"""


with gr.Blocks(
    title="Breeze TTS 2 · Voice Clone",
    css=CSS,
) as demo:

    gr.HTML(
        f"""
        <div class="hero">
            <h1>Breeze TTS 2 · 语音克隆</h1>
            <div>
                Apple Silicon / MLX ·
                当前模型：
                <code>{MODEL_ID}</code>
            </div>
        </div>
        """
    )

    gr.Markdown(
        """
### 使用方法

1. 上传一段**干净、单人、无背景音乐**的参考语音。
2. 在「参考音频文字稿」中输入参考音频里**实际说的完整文字**。
3. 输入新的「生成文字」。
4. 不填写语气控制时，就是**纯语音克隆**。
5. 填写语气控制后，可以做 Voice Direction；M5 16GB 默认建议先不要启用 CFG。

> 参考文字稿与录音内容越准确对应，语音克隆通常越稳定。
"""
    )

    with gr.Row():

        with gr.Column(scale=3):

            ref_audio_input = gr.Audio(
                label="① 参考音频",
                type="filepath",
                sources=["upload", "microphone"],
            )

            ref_text_input = gr.Textbox(
                label="② 参考音频文字稿",
                placeholder=(
                    "必须填写参考音频中实际说的话，"
                    "尽量逐字准确对应。"
                ),
                lines=4,
            )

            target_text_input = gr.Textbox(
                label="③ 需要生成的新文字",
                placeholder="输入希望使用克隆声音朗读的新内容……",
                lines=8,
                value=(
                    "地球有两个世界，一个是疆界与戒律可以衡量的世界，"
                    "一个则是我们的心与想象力可以感受的世界，知性世界。"
                ),
            )

            instruct_input = gr.Textbox(
                label="④ 语气控制（可选）",
                placeholder=(
                    "例如：语速稍慢，沉稳自然，"
                    "有思考感，像纪录片旁白。"
                ),
                lines=3,
            )

        with gr.Column(scale=2):

            audio_output = gr.Audio(
                label="克隆生成的语音",
                type="numpy",
                autoplay=False,
            )

            status_output = gr.Markdown(
                "等待生成。"
            )

    with gr.Accordion(
        "高级生成参数",
        open=False,
    ):

        enable_cfg = gr.Checkbox(
            value=False,
            label=(
                "启用 CFG 强化语气指令 "
                "（明显更慢，M5 16GB 默认关闭）"
            ),
        )

        with gr.Row():

            cfg_scale = gr.Slider(
                minimum=1.1,
                maximum=6.0,
                value=4.0,
                step=0.1,
                label="CFG Scale",
            )

            max_tokens = gr.Slider(
                minimum=100,
                maximum=750,
                value=400,
                step=25,
                label="Max Tokens",
            )

            streaming_interval = gr.Slider(
                minimum=0.5,
                maximum=4.0,
                value=1.0,
                step=0.5,
                label="流式输出间隔（秒）",
            )

        with gr.Row():

            temperature = gr.Slider(
                minimum=0.1,
                maximum=1.5,
                value=0.9,
                step=0.05,
                label="Temperature",
            )

            top_p = gr.Slider(
                minimum=0.1,
                maximum=1.0,
                value=1.0,
                step=0.05,
                label="Top P",
            )

            top_k = gr.Slider(
                minimum=0,
                maximum=100,
                value=50,
                step=1,
                label="Top K",
            )

        with gr.Row():

            repetition_penalty = gr.Slider(
                minimum=0.8,
                maximum=1.5,
                value=1.0,
                step=0.05,
                label="Repetition Penalty",
            )

            seed = gr.Number(
                value=42,
                precision=0,
                label="随机种子",
            )

    with gr.Row():

        generate_btn = gr.Button(
            "开始语音克隆",
            variant="primary",
        )

        clear_btn = gr.Button(
            "清空",
        )

    generate_btn.click(
        fn=clone_voice,
        inputs=[
            ref_audio_input,
            ref_text_input,
            target_text_input,
            instruct_input,
            enable_cfg,
            cfg_scale,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            streaming_interval,
            seed,
        ],
        outputs=[
            audio_output,
            status_output,
        ],
        show_progress="full",
    )

    clear_btn.click(
        fn=clear_all,
        outputs=[
            ref_audio_input,
            ref_text_input,
            target_text_input,
            instruct_input,
            enable_cfg,
            audio_output,
            status_output,
        ],
    )


if __name__ == "__main__":
    demo.queue(
        default_concurrency_limit=1
    ).launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )

