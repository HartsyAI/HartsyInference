namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>Configs the Dexter tests read.</summary>
internal static class DexterTestConfig
{
    /// <summary>The checkpoint's <c>pretrained_model/config.json</c>, key for key.</summary>
    public const string Shipped = """
        {"chunk_size":4,"resize_imgs_with_padding":null,"tokenizer_max_length":512,"fovea_crop_px":224,"fovea_render_px":672,
         "max_lm_image_tokens":null,"enable_pointer_head":true,"pointer_global_first":true,"pointer_head_hidden_size":256,
         "status_token_count":2,"shared_action_token_count":2,"enable_intent_token":true,"history_stride":1,"action_offset":2,
         "control_hz":30,"click_hold_ms":50,"coordinate_space":"pixels","pixel_mean_xy":[650.0169387569567,382.25309131441554],
         "pixel_scale_px":296.3851072094528,"n_history_cursor_states":60,"action_expert":"step","prefix_layout":2,
         "history_pos_embed":true,"include_instruction_age":false,"input_frame_stride_ms":200,"action_dim":5,
         "vlm_backbone":"qwen3_5","max_image_pixels":518400,"enable_task_status_head":true}
        """;

    /// <summary>Only what a config must carry, with the four head switches the model needs on.</summary>
    public const string Minimal = """
        {"chunk_size":4,"fovea_crop_px":224,"fovea_render_px":672,"action_offset":2,"control_hz":30,"pixel_mean_xy":[650.0,382.0],
         "pixel_scale_px":300.0,"enable_pointer_head":true,"pointer_global_first":true,"enable_intent_token":true,"enable_task_status_head":true}
        """;
}
