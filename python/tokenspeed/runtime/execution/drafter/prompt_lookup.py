# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Draft from repeated prompt and completion spans without a second model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.sampling.prompt_lookup import prompt_lookup

from tokenspeed.runtime.execution.drafter.base import BaseDrafter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput


class PromptLookup(BaseDrafter):
    """Reuse a matching span of this request without a draft model or draft KV."""

    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        return self.draft(base_ctx, output_tokens, accept_lengths)

    def draft(
        self,
        ctx: ForwardContext,
        tokens: torch.Tensor,
        accepted: torch.Tensor,
    ) -> torch.Tensor:
        """Return one target input window per request for the next forward."""
        ib = self.input_buffers
        states = self.runtime_states
        return prompt_lookup(
            states.request_token_history_ids,
            states.valid_cache_lengths,
            ib.req_pool_indices_buf[: ctx.bs],
            ib.active_request_mask_buf[: ctx.bs],
            ib.input_start_offsets_buf,
            ib.input_ids_buf,
            tokens,
            accepted,
            num_extends=ctx.num_extends,
            prefill_outputs=ctx.output_layout.num_prefill_outputs,
            width=self.spec_num_tokens,
        )
