//
// nvk_rust.h
// NVK
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

/* SPDX-License-Identifier: MIT */
/* Header matching Mesa NVK's optional video decode Rust FFI (disabled on macOS). */
#ifndef NVK_RUST_H
#define NVK_RUST_H

#include "nvk_video_session.h"

struct nv_push;
struct nvk_cmd_buffer;
struct nvk_queue;

#ifdef __cplusplus
extern "C" {
#endif

void nvk_video_create_video_session(struct nvk_video_session *vid);
void nvk_video_destroy_video_session(struct nvk_video_session *vid);
VkResult nvk_push_video_decode_state_init(struct nvk_queue *queue, struct nv_push *p);
void nvk_cmd_buffer_begin_video_decode(struct nvk_cmd_buffer *cmd, const VkCommandBufferBeginInfo *begin_info);
void nvk_video_cmd_begin_video_coding_khr(struct nvk_cmd_buffer *cmd, const VkVideoBeginCodingInfoKHR *begin_info);
VkResult nvk_video_cmd_decode_video_khr(struct nvk_cmd_buffer *cmd, const VkVideoDecodeInfoKHR *frame_info);

#ifdef __cplusplus
}
#endif

#endif /* NVK_RUST_H */
