import gc
import os
import threading
import time

import gradio as gr
import mlx.core as mx
import numpy as np
from mlx_audio.tts.utils import load_model


# ------------------------------------------------------------
# 模型设置
# ------------------------------------------------------------
# 默认保持使用用户指定的 BF16 模型。
#
# M5 16GB 如果内存压力较大，推荐使用 8bit：
# BREEZE_MODEL_ID="mlx-community/Breeze-TTS-2-mlx-8bit" python app.py
#
MODEL_ID = os.getenv(
    "BREEZE_MODEL_ID",
    "mlx-community/Breeze-TTS-2-mlx",
)

_model = None
_model_lock = threading.Lock()


def get_model():
    """懒加载模型。第一次生成时自动下载/加载，之后复用。"""
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                print("=" * 72)
                print(f"[Breeze-TTS-2] Loading model: {MODEL_ID}")
                print("[Breeze-TTS-2] 第一次加载可能需要一些时间。")
                print("=" * 72)

                start = time.perf_counter()
                _model = load_model(MODEL_ID)
                _model.eval()
                mx.eval(_model.parameters())

                elapsed = time.perf_counter() - start
                print(f"[Breeze-TTS-2] 模型加载完成，用时 {elapsed:.2f} 秒")
                print(
                    f"[Breeze-TTS-2] 当前 MLX 峰值内存："
                    f"{mx.get_peak_memory() / 1e9:.2f} GB"
                )

    return _model


def normalize_audio(audio):
    """把 MLX 音频转换成 Gradio 可播放的 float32 一维 NumPy 数组。"""
    audio = np.array(audio, dtype=np.float32).reshape(-1)

    if audio.size == 0:
        return audio

    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak

    return audio


def build_status(
    *,
    state,
    elapsed,
    audio_seconds=0.0,
    frames=0,
    max_tokens=0,
    peak_memory=None,
    rtf=None,
):
    rows = [
        f"**状态**：{state}",
        f"**模型**：`{MODEL_ID}`",
        f"**运行时间**：{elapsed:.2f} 秒",
    ]

    if audio_seconds > 0:
        rows.append(f"**已生成音频**：{audio_seconds:.2f} 秒")

    if frames > 0:
        rows.append(f"**已生成音频帧**：{frames} / 最多 {max_tokens}")

    if rtf is not None:
        rows.append(f"**当前 RTF**：{rtf:.3f}")

    if peak_memory is not None:
        rows.append(f"**MLX 峰值内存**：{peak_memory:.2f} GB")

    return "  \n".join(rows)


def generate_speech(
    text,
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
    流式文字转语音。

    关键优化：
    1. stream=True：Breeze 每生成一批音频帧就返回一次，页面不再假卡在 15%。
    2. 默认关闭 CFG 双路推理：仍保留 instruct，但避免 conditional/unconditional 双倍计算。
    3. Max Tokens 默认 400：更适合普通短句/短段落。
    """
    text = (text or "").strip()
    instruct = (instruct or "").strip()

    if not text:
        raise gr.Error("请输入要生成语音的文字。")

    if len(text) > 1500:
        raise gr.Error("单次文本请控制在 1500 个字符以内，长文本建议分段生成。")

    max_tokens = int(max_tokens)
    seed = int(seed)

    # Breeze 源码中：
    # use_cfg = bool(instruct) and cfg_scale not in (None, 1.0)
    #
    # 因此关闭 CFG 时直接传 None，可以避免额外的 unconditional KV Cache
    # 和每帧的双路 backbone/depth decoder 推理。
    effective_cfg = float(cfg_scale) if (enable_cfg and instruct) else None

    progress(0.03, desc="准备模型")

    try:
        model = get_model()
    except Exception as exc:
        raise gr.Error(f"模型加载失败：{exc}") from exc

    progress(0.10, desc="编码文字与声音描述")

    print()
    print("-" * 72)
    print("[Breeze-TTS-2] 开始生成")
    print(f"[Breeze-TTS-2] 文本长度：{len(text)} 字符")
    print(f"[Breeze-TTS-2] instruct：{instruct or '(无)'}")
    print(
        f"[Breeze-TTS-2] CFG："
        f"{effective_cfg if effective_cfg is not None else '关闭'}"
    )
    print(f"[Breeze-TTS-2] max_tokens：{max_tokens}")
    print(f"[Breeze-TTS-2] stream interval：{streaming_interval}s")
    print("-" * 72)

    start_time = time.perf_counter()
    chunks = []
    sample_rate = 24000
    total_frames = 0
    chunk_index = 0
    last_result = None

    try:
        generator = model.generate(
            text=text,
            voice="S0",
            instruct=instruct or None,
            cfg_scale=effective_cfg,
            max_tokens=max_tokens,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=int(top_k),
            repetition_penalty=float(repetition_penalty),
            seed=seed,
            stream=True,
            streaming_interval=float(streaming_interval),
        )

        for result in generator:
            last_result = result
            chunk_index += 1

            chunk_audio = normalize_audio(result.audio)
            if chunk_audio.size == 0:
                continue

            chunks.append(chunk_audio)
            sample_rate = int(result.sample_rate)

            # Breeze streaming result 的 token_count 是当前 chunk 的 frame 数，
            # 所以这里自己累计。
            chunk_frames = int(getattr(result, "token_count", 0) or 0)
            total_frames += chunk_frames

            full_audio = np.concatenate(chunks)
            audio_seconds = full_audio.size / sample_rate
            elapsed = time.perf_counter() - start_time

            # 根据已生成 frame / max_tokens 给出近似进度。
            # EOS 可能提前结束，所以这里只是估算，最终完成时直接置 100%。
            ratio = total_frames / max(max_tokens, 1)
            ui_progress = min(0.95, 0.10 + 0.85 * ratio)

            peak_memory = getattr(result, "peak_memory_usage", None)
            rtf = elapsed / audio_seconds if audio_seconds > 0 else None

            progress(
                ui_progress,
                desc=f"正在生成：已得到 {audio_seconds:.1f} 秒音频",
            )

            print(
                f"[Breeze-TTS-2] chunk={chunk_index} | "
                f"frames={total_frames} | "
                f"audio={audio_seconds:.2f}s | "
                f"elapsed={elapsed:.2f}s"
            )

            status = build_status(
                state="正在流式生成",
                elapsed=elapsed,
                audio_seconds=audio_seconds,
                frames=total_frames,
                max_tokens=max_tokens,
                peak_memory=float(peak_memory) if peak_memory is not None else None,
                rtf=rtf,
            )

            # 每得到一个音频 chunk 就更新浏览器。
            yield (sample_rate, full_audio), status

        if not chunks:
            raise RuntimeError("模型没有返回可播放的音频。")

        full_audio = np.concatenate(chunks)
        elapsed = time.perf_counter() - start_time
        audio_seconds = full_audio.size / sample_rate
        final_rtf = elapsed / audio_seconds if audio_seconds > 0 else None

        peak_memory = None
        if last_result is not None:
            peak_memory = getattr(last_result, "peak_memory_usage", None)

        progress(1.0, desc="生成完成")

        print("-" * 72)
        print(
            f"[Breeze-TTS-2] 生成完成 | "
            f"音频 {audio_seconds:.2f}s | "
            f"耗时 {elapsed:.2f}s | "
            f"RTF {final_rtf:.3f}"
            if final_rtf is not None
            else f"[Breeze-TTS-2] 生成完成 | 耗时 {elapsed:.2f}s"
        )
        print("-" * 72)

        final_status = build_status(
            state="✅ 生成完成",
            elapsed=elapsed,
            audio_seconds=audio_seconds,
            frames=total_frames,
            max_tokens=max_tokens,
            peak_memory=float(peak_memory) if peak_memory is not None else None,
            rtf=final_rtf,
        )

        yield (sample_rate, full_audio), final_status

    except gr.Error:
        raise
    except Exception as exc:
        print(f"[Breeze-TTS-2] ERROR: {type(exc).__name__}: {exc}")
        raise gr.Error(f"语音生成失败：{type(exc).__name__}: {exc}") from exc
    finally:
        gc.collect()

        # 只清除 MLX 的临时缓存，不卸载模型参数。
        try:
            mx.clear_cache()
        except Exception:
            pass


def clear_inputs():
    return "", "", False, None, "等待生成。"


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

.info-box {
    border-radius: 10px;
    padding: 10px 14px;
}
"""


with gr.Blocks(title="Breeze TTS 2 · MLX", css=CSS) as demo:
    gr.HTML(
        f"""
        <div class="hero">
            <h1>Breeze TTS 2 · MLX</h1>
            <div>
                Apple Silicon 本地文字转语音 ·
                <code>{MODEL_ID}</code>
            </div>
        </div>
        """
    )

    gr.Markdown(
        """
> **M5 16GB 推荐设置：** 默认关闭 CFG，开启真正的流式生成。
> 如果只是做 Voice Design，声音描述仍然有效；如果觉得描述遵循度不足，再启用 CFG。
> 启用 CFG 后计算量会明显增加。
"""
    )

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="生成语音的文字",
                placeholder="输入中文或英文……",
                lines=9,
                value=(
                    "地球有两个世界，一个是疆界与戒律可以衡量的世界，"
                    "一个则是我们的心与想象力可以感受的世界，知性世界。"
                ),
            )

            instruct_input = gr.Textbox(
                label="声音 / 语气描述",
                placeholder="例如：一位中年男性，嗓音低沉，带有磁性，浑厚",
                lines=3,
                value="一位中年男性，嗓音低沉，带有磁性，浑厚",
            )

            gr.Markdown(
                "中文可使用 `[笑]`、`[咳嗽]`、`[清嗓子]`、`[叹气]` 等事件标记。"
            )

        with gr.Column(scale=2):
            audio_output = gr.Audio(
                label="生成语音（流式刷新）",
                type="numpy",
                autoplay=False,
            )
            stats_output = gr.Markdown("等待生成。")

    with gr.Accordion("高级生成参数", open=False):
        enable_cfg = gr.Checkbox(
            value=False,
            label="启用 CFG 强化声音描述（更慢，M5 16GB 默认不建议）",
        )

        with gr.Row():
            cfg_scale = gr.Slider(
                minimum=1.1,
                maximum=6.0,
                value=4.0,
                step=0.1,
                label="CFG Scale（仅勾选启用 CFG 后生效）",
            )

            max_tokens = gr.Slider(
                minimum=100,
                maximum=750,
                value=400,
                step=25,
                label="Max Tokens / 最大音频帧数",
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
        generate_btn = gr.Button("生成语音", variant="primary")
        clear_btn = gr.Button("清空")

    generate_btn.click(
        fn=generate_speech,
        inputs=[
            text_input,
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
            stats_output,
        ],
        show_progress="full",
    )

    clear_btn.click(
        fn=clear_inputs,
        outputs=[
            text_input,
            instruct_input,
            enable_cfg,
            audio_output,
            stats_output,
        ],
    )


if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
    )
